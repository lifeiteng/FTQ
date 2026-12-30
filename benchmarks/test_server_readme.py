"""Ensure that every published serving row uses the same workload and measured data."""
from pathlib import Path
import unittest

import bench_server as bench


class ServerReadme(unittest.TestCase):
    def test_current_results(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / 'README.md').read_text()
        section = readme.split('### Tuned `llama-server`', 1)[1].split('\n---\n', 1)[0]
        self.assertIn('<!-- server-results -->', section)
        actual = section.split('<!-- server-results -->', 1)[1].split('<!-- /server-results -->', 1)[0].strip()
        self.assertEqual(actual, bench.table(bench.load_results()))

    def test_mixed_token_caps_rejected(self):
        import json
        import tempfile
        rows = bench.load_results()
        rows[12]['max_tokens'] = 512
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'mixed.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'Mismatched workload'):
                bench.load_results(path)

    def test_unique_configurations(self):
        lines = bench.table(bench.load_results()).splitlines()
        configs = [tuple(line.split('|')[1:7]) for line in lines if line.startswith('| ') and line[2].isdigit()]
        self.assertEqual(len(configs), len(bench.CASES))
        self.assertEqual(len(set(configs)), len(configs))
