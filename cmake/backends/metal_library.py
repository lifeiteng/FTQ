# SPDX-License-Identifier: AGPL-3.0-only
"""Build one embedded metallib from the same MSL literals as the JIT."""
from pathlib import Path
import re
import subprocess
import sys


def literal(text, name):
    start = text.index('char ' + name + '[] = R"FTQ(')
    # Only the core has a second raw string, guarded by FTQ_VERIFY_I8_OVERFLOW.
    end = text.index('\n#endif\n;', start) if name == 'kShaderCore' else text.index(')FTQ";', start) + 6
    parts = re.findall(r'R"FTQ\((.*?)\)FTQ"', text[start:end], re.S)
    if len(parts) != (2 if name == 'kShaderCore' else 1):
        raise ValueError('unexpected shader layout: ' + name)
    return ''.join(parts) if overflow == '1' else parts[0]


root, output, group, mode, version, overflow = sys.argv[1:7]
root = Path(root)
output = Path(output)
core = (root / 'ftq_metal_shaders_core.mm').read_text()
source = literal(core, 'kShaderCommon') + '\n'
if group.startswith('ep'):
    ep = (root / 'ftq_metal_epilogue.mm').read_text()
    part = {'ep': 'main', 'ep_tensor': 'tensor', 'ep_fp4': 'tensor_fp4'}[group]
    source += literal(ep, 'ep_shader_common') + '\n' + literal(ep, 'ep_shader_' + part)
else:
    gemm = (root / 'ftq_metal_shaders_gemm.mm').read_text()
    if group == 'core':
        source += literal(core, 'kShaderCore') + literal(gemm, 'kShaderGemmMoe')
    else:
        source += literal(gemm, 'kShaderTensor' if group == 'tensor' else 'kShaderTensorFp4')

msl = output.with_suffix('.metal')
lib = output.with_suffix('.metallib')
msl.write_text(source)
functions = 'precise' if mode == 'safe' else 'fast'
deployment = {'3.1': '14.0', '4.0': '26.0', '4.1': '27.0'}
target = ['-mmacosx-version-min=' + deployment[version]] if sys.argv[7:] == ['1'] else []
subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal' + version,
                *target,
                '-Wno-unused-const-variable',
                '-fmetal-math-mode=' + mode, '-fmetal-math-fp32-functions=' + functions,
                str(msl), '-o', str(lib)], check=True)
# Use string literals so Clang need not parse a large initializer list.
data = lib.read_bytes()
with output.with_suffix('.tmp').open('w') as stream:
    for pos in range(0, len(data), 64):
        stream.write('"' + ''.join('\\x%02x' % b for b in data[pos:pos + 64]) + '"\n')
output.with_suffix('.tmp').replace(output)
