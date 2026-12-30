"""Guard native-only plots and independent FTQ measurements."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import generate_charts as charts


class NativeComparisonTests(unittest.TestCase):
    results = Path(__file__).parent / "results"

    def test_readme_latency(self):
        root = self.results.parents[1]
        readme = (root / "README.md").read_text()
        latency = readme.split("## Inference Performance", 1)[1].split("\n---", 1)[0]
        paths = set()
        devices = ("cuda_4090", "metal_m5ultra", "metal_m5ultra_repeat", "cuda_pro6000")
        for key, suffix in (("qwen4", ""), ("inkling2", "-inkling2")):
            for mode in charts.THEMES:
                path = f"docs/assets/speedup-vs-gguf{suffix}-{mode}.svg"
                paths.add(path)
                self.assertIn(path, latency)
                labels = [el.text for el in ET.parse(root / path).findall(".//{*}text")]
                self.assertIn("PRO 6000 · CUDA", labels)
                self.assertFalse(any("10 iterations" in label for label in labels))
                for i, device in enumerate(devices):
                    log = self.results / f"{device}_{key}.txt"
                    if device == "cuda_pro6000":
                        self.assertIn("NVIDIA RTX PRO 6000", log.read_text())
                        self.assertIn("| Format", log.read_text())
                    data = charts.parse_bench_file(log)
                    for row in data["ftq"] + data["gguf"]:
                        start = labels.index(row["name"]) + 2 + i * 2
                        self.assertEqual(labels[start:start+2], [f"{row['decode']:.2f}", f"{row['prefill']:.1f}"])
        self.assertEqual(latency.count(".svg"), len(paths))
        with TemporaryDirectory() as tmp, patch("sys.argv", [
            "generate_charts.py", "--results-dir", str(self.results.resolve()), "--out-dir", tmp
        ]):
            charts.main()
            for path in paths:
                self.assertEqual((root / path).read_bytes(), (Path(tmp) / Path(path).name).read_bytes())

    def test_coverage(self):
        qwen = charts.parse_bench_file(self.results / "cuda_4090_qwen4.txt")
        rates = charts.parse_ftq_cli_info(self.results / "ftq_cli_info.txt")
        for theme in charts.THEMES.values():
            svg = charts.build_bitrates_svg(rates, qwen["gguf"], theme)
            markers = ET.fromstring(svg).findall(".//{*}circle")
            self.assertEqual(len(markers), 57)
            self.assertTrue(all(m.get("fill") == "#00E7B0" for m in markers))
            for row in qwen["gguf"]:
                self.assertIn(row["name"], svg)
            with self.assertRaises(ValueError):
                charts.build_bitrates_svg(rates[:-1], qwen["gguf"], theme)

    def test_legacy_fallbacks_do_not_affect_metrics(self):
        source = self.results / "cuda_4090_inkling2.txt"
        expected = charts.parse_bench_file(source)
        self.assertEqual(len(expected["ftq"]), 13)
        self.assertEqual({r["name"] for r in expected["gguf"]}, {"Q4_0", "IQ4_NL", "Q5_0", "Q8_0"})
        # Recreate the legacy paired layout without depending on obsolete timing logs.
        lines = ["Benchmark: Inkling-2-Mini"]
        fallbacks = iter(sorted(charts.INKLING_FALLBACKS))
        for line in source.read_text().splitlines():
            if not line.startswith("|") or "Format" in line:
                continue
            name, bpw, sqnr, err, decode, prefill = line.strip("|").split("|")
            if name.strip().startswith("FTQ_"):
                fields = [next(fallbacks), name, "invalid", bpw, "invalid", sqnr, "invalid",
                          "invalid", err, "invalid", decode, "invalid", "invalid", prefill, "invalid"]
                lines.append("|" + "|".join(fields) + "|")
            else:
                lines.append(line)
        self.assertIsNone(next(fallbacks, None))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy.txt"
            p.write_text("\n".join(lines))
            self.assertEqual(charts.parse_bench_file(p), expected)

    def test_rejects_native_label_with_upgraded_storage(self):
        raw = (self.results / "quality32_4090_inkling2.txt").read_text()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "mislabeled.txt"
            p.write_text(raw.replace("Q4_0 | 4.500", "Q4_0 | 5.500"))
            with self.assertRaisesRegex(ValueError, "Q4_0 storage cost"):
                charts.parse_bench_file(p)

    def test_independent_series(self):
        real_qwen = charts.parse_real_quality_file(self.results / "quality32_real_qwen4.txt")
        ink = charts.parse_bench_file(self.results / "quality32_4090_inkling2.txt")
        for theme in charts.THEMES.values():
            quality = charts.build_quality_svg(real_quality=real_qwen, theme=theme)
            speed = charts.build_latency_svg("Inkling-2-Mini", [("CUDA", ink)], theme)
            root = ET.fromstring(quality)
            labels = [el.text for el in root.findall(".//{*}text")]
            self.assertIn("Normalized mean squared error (NMSE)", labels)
            self.assertIn("Effective bits per weight (bpw)", labels)
            self.assertIn("Full model (schedule-weighted · 95.8% MoE experts)", labels)
            self.assertIn("Dense projections (Attention + DeltaNet + Shared)", labels)
            for forbidden in ("Synthetic", "Gaussian", "4090", "PRO 6000", "Inkling", "dB", "N/A"):
                self.assertNotIn(forbidden, quality)
            for row in real_qwen["full"]["gguf"]:
                self.assertEqual(labels.count(row["name"]), 2)
            for scope, x0 in [("full", 84), ("dense", 656)]:
                for series_key, *_ in charts.FTQ_ROT_SERIES:
                    points = [
                        el for el in root.findall(".//{*}circle")
                        if el.get("data-scope") == scope and el.get("data-series") == series_key
                    ]
                    self.assertEqual(len(points), 13)
                    for point, row in zip(points, real_qwen[scope][series_key]):
                        if series_key == "ftq_rot_both":
                            self.assertEqual(point.get("fill"), "#00E7B0")
                        self.assertAlmostEqual((float(point.get("cx")) - x0) / 68 + 1, row["bpw"], places=2)
                        nmse = 10 ** ((132 - float(point.get("cy"))) / 80)
                        self.assertAlmostEqual(nmse, 10 ** (-row["sqnr"] / 10), places=4)
            for name in charts.INKLING_FALLBACKS:
                self.assertNotIn(f">{name}</text>", speed)
            for chart in (quality, speed):
                croot = ET.fromstring(chart)
                width = float(croot.attrib["width"])
                height = float(croot.attrib["height"])
                for label in croot.findall(".//{*}text"):
                    self.assertLess(float(label.attrib["y"]) + 5, height)
                    self.assertGreaterEqual(float(label.attrib["x"]), 0)
                    self.assertLessEqual(float(label.attrib["x"]), width)
                self.assertNotIn("N/A", chart)
                self.assertNotIn("×", chart)


if __name__ == "__main__":
    unittest.main()
