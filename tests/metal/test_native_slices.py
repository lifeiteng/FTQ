# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for importing device-harvested Metal pipeline archives."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cmake/backends'))
import metal_universal as pack


class NativeSlices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'manifest.json'
        self.slice = self.root / '15-applegpu_g16g.bin'
        self.slice.write_bytes(b'native')
        for name in ['core_safe', 'core_fast', 'ep_fast', 'tensor_safe', 'ep_tensor_safe']:
            (self.root / (name + '.metallib')).write_bytes(name.encode())
        self.record = dict(os=15, arch='applegpu_g16g', inputs=pack.input_digest(self.root),
                           sha256=hashlib.sha256(b'native').hexdigest())

    def read(self, *records, arch='applegpu_g16g'):
        self.manifest.write_text(json.dumps(records))
        with patch.object(pack.subprocess, 'check_output', return_value=arch):
            return pack.native_slices(self.root, self.manifest)

    def test_exact_slice_only(self):
        self.assertEqual(self.read(self.record), {(15, 'applegpu_g16g'): self.slice})

    def test_reject_stale_ir(self):
        (self.root / 'core_fast.metallib').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'inputs'):
            self.read(self.record)

    def test_reject_invalid_slices(self):
        for record in [dict(self.record, sha256='bad'), dict(self.record, os=14),
                       dict(self.record, arch='../unexpected')]:
            with self.assertRaises(ValueError):
                self.read(record)
        with self.assertRaises(ValueError):
            self.read(self.record, arch='applegpu_g16s')
        with self.assertRaises(ValueError):
            self.read(self.record, self.record)


if __name__ == '__main__':
    unittest.main()
