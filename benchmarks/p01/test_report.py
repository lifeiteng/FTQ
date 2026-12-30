"""Check provenance and pairing against the committed benchmark records."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import report


class Evidence(unittest.TestCase):
    data = Path(__file__).parent / "results"

    def test_matches_summary(self):
        result = io.StringIO()
        with contextlib.redirect_stdout(result):
            report.accuracy(self.data)
        self.assertEqual(result.getvalue(), (self.data / "accuracy.txt").read_text())

    def test_rejects_changed_weights(self):
        load = report.load

        def change(path):
            rows = load(path)
            if path.name == "history.csv":
                rows[0]["source_sha"] = "different"
            return rows

        with patch.object(report, "load", change), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "unpaired"):
                report.accuracy(self.data)

    def test_rejects_missing_baselines(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("q.csv", "history.csv"):
                (root / name).write_bytes((self.data / name).read_bytes())
            header = (self.data / "pre.csv").read_text().splitlines()[0]
            (root / "pre.csv").write_text(header + "\n")
            with self.assertRaisesRegex(ValueError, "baseline coverage"), contextlib.redirect_stdout(io.StringIO()):
                report.accuracy(root)
