# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-compile portable pipelines and preserve native tensor specializations."""
import hashlib
import json
import pathlib
import platform
import subprocess
import tempfile
import zlib

# A GPU slice can open successfully yet miss every PSO on a different OS.
# Build a fat archive per driver generation, newest first for runtime selection.
M3 = ['g15g', 'g15s', 'g15d']
M4 = ['g16g', 'g16s']
M5 = ['g17g', 'g17s']
TARGETS = {
    27: {'27.0': M3 + M4 + M5 + ['g17d']},
    26: {'26.0': M3 + M4 + M5},
    15: {'15.0': M3 + M4},
    14: {'14.0': ['g15g', 'g15d'], '14.4': ['g15s']},
}


def input_digest(root):
    # The archive is only valid for this exact shader IR and harvesting plan.
    digest = hashlib.sha256()
    files = [pathlib.Path(__file__).with_name('metal_archive.mm')]
    files.extend(root / (key + '.metallib') for key in
                 ('core_safe', 'core_fast', 'ep_fast', 'tensor_safe', 'ep_tensor_safe'))
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def native_slices(root, manifest):
    if not manifest:
        return {}
    inputs = input_digest(root)
    selected = {}
    for entry in json.loads(manifest.read_text()):
        os, arch = entry['os'], entry['arch']
        allowed = {'applegpu_' + a for group in TARGETS.get(os, {}).values() for a in group}
        if arch not in allowed or (os, arch) in selected:
            raise ValueError(f'Invalid or duplicate Metal slice: {os}/{arch}')
        if entry['inputs'] != inputs:
            raise ValueError(f'Stale Metal inputs for {os}/{arch}, expected {inputs}')
        path = manifest.parent / f'{os}-{arch}.bin'
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Metal slice digest mismatch: {path}')
        if subprocess.check_output(['xcrun', 'metal-lipo', '-archs', path], text=True).split() != [arch]:
            raise ValueError(f'Wrong Metal architecture: {path}')
        selected[os, arch] = path
    if not selected:
        raise ValueError('Empty Metal native manifest')
    return selected


def configuration(root):
    paths, functions, pipelines = {}, [], []
    for key, names, tiles in json.loads((root / 'pipelines.json').read_text()):
        paths[key] = str(root / (key + '.metallib'))
        for name in names:
            ref = 'alias:' + key + '#' + name
            # Match the live FTQ4 entry points. Generic MoE kernels need an
            # explicit empty specialization for their optional constants.
            if tiles >= 0 or name.startswith('moe_'):
                values = []
                if tiles >= 0:
                    values = [32, 2, False, 21, 1023, tiles, False]
                    if tiles == 0:
                        values.extend([False, True])
                ids = ('static_nc static_fine_bits variable_rate lut_shift lut_mask tiles_per_row '
                       'lut_is_e2m1_fc ep_e2m1_clut_fc ep_allow_clut_fc').split()
                types = 'UShort UShort Bool UInt UInt UInt Bool Bool Bool'.split()
                constants = [dict(id_type='FunctionConstantName', id=k, value_type='Constant' + t,
                                  value=dict(data=v)) for k, t, v in zip(ids, types, values)]
                label = 'ftq' + str(len(functions))
                functions.append(dict(label=label, function=ref, constant_values=constants))
                ref = 'alias:' + label + '#' + name
            pipelines.append(dict(compute_function=ref))
    if not pipelines:
        raise ValueError('empty Metal pipeline plan')
    return dict(libraries=dict(paths=[dict(label=k, path=v) for k, v in paths.items()],
                               specialized_functions=functions), pipelines=dict(compute_pipelines=pipelines))


def build(tool, root, manifest=None):
    imported = native_slices(root, manifest)
    native = subprocess.check_output([tool, root, '--universal'], text=True).strip()
    host = int(platform.mac_ver()[0].split(".")[0])
    config = root / 'universal.mtlp-json'
    config.write_text(json.dumps(configuration(root)))
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = pathlib.Path(folder)
        with (tmp / 'device.inc').open('w') as stream:
            stream.write('const auto os = NSProcessInfo.processInfo.operatingSystemVersion.majorVersion;\n')
            for os, groups in TARGETS.items():
                paths = {}
                for target, group in groups.items():
                    arches = ['applegpu_' + a for a in group]
                    # A harvest from matching hardware also covers tensor PSOs.
                    local = native if os == host else None
                    offline = [a for a in arches if a != local and (os, a) not in imported]
                    output = tmp / (target + '.metallib')
                    args = [arg for arch in offline for arg in ('-arch', arch)]
                    if offline:
                        subprocess.run(['xcrun', 'metal-tt', config, '-target', 'air64-apple-macos' + target,
                                        *args, '-o', output], check=True)
                    for arch in arches:
                        if (os, arch) in imported:
                            print(f'Using harvested Metal slice: {os}/{arch}')
                            paths[arch] = imported[os, arch]
                            continue
                        source = root / 'device.bin' if arch == local else output
                        path = tmp / arch
                        if arch != local and len(offline) == 1:
                            path.write_bytes(source.read_bytes())
                        else:
                            subprocess.run(['xcrun', 'metal-lipo', source, '-thin', arch, '-output', path], check=True)
                        paths[arch] = path
                archive = root / ('universal.metallib' if os == 27 else f'universal-{os}.metallib')
                subprocess.run(['xcrun', 'metal-lipo', '-create', *paths.values(), '-output', archive], check=True)
                stream.write(f'if (os >= {os}) {{\n')
                for arch, path in paths.items():
                    emit_slice(stream, path, arch)
                stream.write('return nil;\n}\n')
        (tmp / 'device.inc').replace(root / 'device.inc')
        (root / 'device.h').write_text('#define FTQ_DEVICE_ARCH "' + native + '"\n')


def emit_slice(stream, path, arch):
    # Compress separately so startup inflates only the selected OS and GPU.
    raw = path.read_bytes()
    packed = zlib.compress(raw, 9)[2:-4]
    stream.write('if ([gpu isEqualToString:@"' + arch + '"]) {\nstatic const char data[] =\n')
    for pos in range(0, len(packed), 64):
        stream.write('"' + ''.join('\\x%02x' % b for b in packed[pos:pos+64]) + '"\n')
    stream.write(';\nreturn inflate(data, sizeof(data)-1, %d);\n}\n' % len(raw))
