# SPDX-License-Identifier: AGPL-3.0-only
"""Verify release slices against the bytes in a linked library or executable."""
import argparse
import pathlib
import subprocess
import tempfile
import zlib

REQUIRED = ['applegpu_' + a for a in 'g15g g15s g15d g16g g16s g17g g17s g17d'.split()]


def verify(archive, product):
    binary = product.read_bytes()
    # Independent of the generator, so dropping a target there fails the gate.
    for version, count in [('14', 3), ('15', 5), ('26', 7), ('27', 8)]:
        required = set(REQUIRED[:count])
        path = archive if version == '27' else archive.with_name('universal-' + version + '.metallib')
        if not path.is_file():
            raise SystemExit('Missing Metal archive for macOS ' + version)
        check(path, binary, required)


def check(archive, binary, required):
    arches = set(subprocess.check_output(['xcrun', 'metal-lipo', '-archs', archive], text=True).split())
    if required != arches:
        raise SystemExit('Incorrect Metal slices: ' + ', '.join(sorted(required ^ arches)))
    with tempfile.TemporaryDirectory() as tmp:
        for arch in sorted(arches):
            path = pathlib.Path(tmp) / arch
            subprocess.run(['xcrun', 'metal-lipo', archive, '-thin', arch, '-output', path], check=True)
            data = path.read_bytes()
            if not data or zlib.compress(data, 9)[2:-4] not in binary:
                raise SystemExit('Missing or stale embedded Metal slice: ' + arch)
            print(archive.name, arch, len(data), 'OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=pathlib.Path)
    parser.add_argument('product', type=pathlib.Path)
    verify(**vars(parser.parse_args()))
