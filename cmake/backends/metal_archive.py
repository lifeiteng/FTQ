# SPDX-License-Identifier: AGPL-3.0-only
"""Embed just the native slice. The portable IR is already in libraries.inc."""
from pathlib import Path
import re
import subprocess
import sys

if sys.argv[3:4] == ['--universal']:
    from metal_universal import build
    build(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
    sys.exit(0)

tool, directory = sys.argv[1:]
root = Path(directory)
data = b''
arch = ''
try:
    device = subprocess.check_output([tool, directory], text=True).strip()
    if re.fullmatch(r'applegpu_[a-zA-Z0-9_]+', device):
        subprocess.run(['xcrun', 'metal-lipo', str(root / 'device.bin'), '-thin', device,
                        '-output', str(root / 'device.thin')], check=True)
        data = (root / 'device.thin').read_bytes()
        arch = device
except (subprocess.CalledProcessError, OSError) as exc:
    print('FTQ: no native Metal archive, using portable libraries:', exc)

with (root / 'device.inc').open('w') as stream:
    stream.write('""\n')
    for pos in range(0, len(data), 64):
        stream.write('"' + ''.join('\\x%02x' % b for b in data[pos:pos + 64]) + '"\n')
(root / 'device.h').write_text('#define FTQ_DEVICE_ARCH "' + arch + '"\n')
