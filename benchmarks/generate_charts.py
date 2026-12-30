#!/usr/bin/env python3
"""Generate light and dark SVG benchmark charts for the FTQ README from raw results."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path
from typing import Dict, List, Tuple


THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f8fafc",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "axis": "#94a3b8",
        "text": "#0f172a",
        "muted": "#475569",
        "subtle": "#64748b",
        "gguf": "#2563eb",
        "ftq": "#00E7B0",
        "ftq_label": "#00785D",
        "ftq_fill": "rgba(37, 99, 235, 0.10)",
        "decode": "#2563eb",
        "prefill": "#0d9488",
        "iq": "#B75B00",
        "k": "#dc2626",
        "legacy": "#64748b",
        "baseline": "#475569",
        "badge_bg": "#eff6ff",
        "badge_border": "#bfdbfe",
        "badge_text": "#1d4ed8",
        "tick_ftq": "#2563eb",
        "ftq_rot_in": "#0284c7",
        "ftq_rot_out": "#7c3aed",
        "ftq_none": "#be185d",
    },
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#161b22",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#6e7681",
        "text": "#f0f6fc",
        "muted": "#c9d1d9",
        "subtle": "#8b949e",
        "gguf": "#58a6ff",
        "ftq": "#00E7B0",
        "ftq_label": "#00E7B0",
        "ftq_fill": "rgba(88, 166, 255, 0.14)",
        "decode": "#58a6ff",
        "prefill": "#2dd4bf",
        "iq": "#f59e0b",
        "k": "#f87171",
        "legacy": "#9ca3af",
        "baseline": "#8b949e",
        "badge_bg": "#13233a",
        "badge_border": "#1f4b82",
        "badge_text": "#79c0ff",
        "tick_ftq": "#58a6ff",
        "ftq_rot_in": "#38bdf8",
        "ftq_rot_out": "#c084fc",
        "ftq_none": "#f472b6",
    },
}

IQ_TYPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"}

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def parse_ftq_cli_info(path: Path) -> List[Tuple[float, int, int, int]]:
    rows: List[Tuple[float, int, int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5 and re.match(r"^\d+\.\d{3}$", parts[0]):
            rows.append((float(parts[0]), int(parts[1]), int(parts[3]), int(parts[4])))
    return rows


# Bytes per 256 weights, including per-block metadata. A mixture of types
# must never be published under the label of a single native format.
NATIVE_BYTES_256 = {
    "IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82,
    "Q2_K": 84, "IQ3_XXS": 98, "IQ3_S": 110, "Q3_K": 110, "IQ4_XS": 136,
    "Q4_0": 144, "IQ4_NL": 144, "Q4_K": 144, "Q5_0": 176, "Q5_K": 176,
    "Q6_K": 210, "Q8_0": 272,
}


def parse_bench_file(path: Path) -> Dict:
    """Split archived paired logs into independent series before plotting."""
    series = {"ftq": {}, "gguf": {}}
    header = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Benchmark:"):
            header = line
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if cols[0] in ("GGUF", "Format"):
            continue
        if len(cols) == 15:
            # Only the GGUF side of legacy Inkling logs could change format.
            samples = [[cols[i] for i in (1, 3, 5, 8, 10, 13)]]
            if not ("Inkling" in header and cols[0] in INKLING_FALLBACKS):
                samples.append([cols[i] for i in (0, 2, 4, 7, 9, 12)])
        elif len(cols) == 6:
            samples = [cols]
        else:
            raise ValueError(f"Unknown row layout in {path}")
        for name, bpw, sqnr, err, decode, prefill in samples:
            family = "ftq" if name.startswith("FTQ_") else "gguf"
            row = dict(name=name, bpw=float(bpw), sqnr=float(sqnr), err=float(err),
                       decode=float(decode.split()[0]), prefill=float(prefill.split()[0]))
            if series[family].setdefault(name, row) != row:
                raise ValueError(f"Conflicting measurements for {name}")
    expected = INKLING_NATIVE if "Inkling" in header else INKLING_NATIVE | set(INKLING_FALLBACKS)
    if not header or set(series["gguf"]) != expected or len(series["ftq"]) != 13:
        raise ValueError(f"Unexpected native format list in {path}")
    for name, row in series["gguf"].items():
        # BPW is printed to three decimal places in the logs.
        if not abs(row["bpw"] - NATIVE_BYTES_256[name] / 32) <= 0.00050001:
            raise ValueError(f"{path}: {name} storage cost does not match the native type")
    return {k: sorted(v.values(), key=lambda r: r["bpw"]) for k, v in series.items()}


def svg_header(width: int, height: int, theme: Dict[str, str], title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'  <rect width="{width}" height="{height}" rx="12" fill="{theme["bg"]}"/>',
    ]


def drawing_tools(out, theme):
    def text(x, y, value, size=13, weight=500, anchor="start", color="text", mono=False):
        font = FONT_MONO if mono else FONT_SANS
        out.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}" fill="{theme[color]}">{esc(value)}</text>')

    def rect(x, y, w, h, color, opacity=1, radius=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                   f'fill="{theme[color]}" opacity="{opacity}"/>')

    return text, rect


def draw_marker(out, theme, x, y, family):
    color = theme[family]
    if family == "ftq":
        out.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
    elif family == "k":
        out.append(f'<rect x="{x-4}" y="{y-4}" width="8" height="8" rx="0" fill="{color}" opacity="1"/>')
    else:
        offsets = [(0, -6), (6, 0), (0, 6), (-6, 0)] if family == "iq" else [(0, -6), (6, 5), (-6, 5)]
        points = " ".join(f"{x+dx},{y+dy}" for dx, dy in offsets)
        out.append(f'<polygon points="{points}" fill="{color}"/>')


def build_bitrates_svg(ftq_rates: List[Tuple[float, int, int, int]], qwen_rows: List[Dict], theme: Dict[str, str]) -> str:
    rates = [rate for rate, _, _, _ in ftq_rates]
    if rates != [q / 8 for q in range(8, 65)]:
        raise ValueError("Expected all 57 FTQ payload rates")
    if {r["name"] for r in qwen_rows} != set(NATIVE_BYTES_256):
        raise ValueError("Unexpected GGUF type list")

    def sx(bpw):
        return round(148 + (bpw - 1) * 738 / 7.75, 1)

    out = svg_header(920, 310, theme, "FTQ 57 Bitrates vs GGUF Types")
    text, rect = drawing_tools(out, theme)
    text(28, 34, "One Format Across 57 Bitrates (0.125 bpw Steps) vs. Discrete GGUF Types", 18, 700)
    text(28, 54, "FTQ supports every 0.125 bpw step from 1.000 to 8.000 bpw plus per-tile-row mixed precision within a tensor.", 12, color="muted")
    for tick in [1, 2, 3, 4, 5, 6, 7, 8, 8.5]:
        x = sx(tick)
        rect(x, 74, 1, 182, "grid")
        text(x, 274, str(tick), 11, 500, "middle", "subtle", True)
    text(517, 296, "Bits per Weight (FTQ nominal payload vs. Qwen4-35B-A3B measured GGUF bpw)", 12, 600, "middle", "muted")
    for label, y, color in [("FTQ (57 rates)", 102, "ftq_label"), ("GGUF IQ-Quants", 162, "iq"),
                            ("GGUF K & Legacy", 220, "k")]:
        out.append(f'<rect x="136" y="{y-24}" width="762" height="48" rx="8" '
                   f'fill="{theme["panel_bg"]}" stroke="{theme["border"]}"/>')
        text(126, y+4, label, 12.5, 700, "end", color)
        rect(148, y, sx(8.5)-148, 1, "axis", 0.45)
    for rate in rates:
        x = sx(rate)
        radius = 4.3 if rate.is_integer() else 2.7
        out.append(f'<circle cx="{x}" cy="102" r="{radius}" fill="{theme["ftq"]}"/>')
        if rate.is_integer():
            text(x, 91, f"{rate:.1f}", 10, 700, "middle", "ftq_label", True)
    text(sx(4.5), 120, "57 rates (1.000, 1.125, 1.250, …, 8.000 bpw) + per-row mixed precision", 10.5, 500, "middle", "muted")

    # Stack labels above and below each track. Group K and legacy types sharing a cost.
    groups = {}
    for row in qwen_rows:
        name, bpw = row["name"], row["bpw"]
        if name in IQ_TYPES:
            x = sx(bpw)
            draw_marker(out, theme, x, 162, "iq")
            below = name in {"IQ1_M", "IQ2_XS", "IQ3_XXS", "IQ4_XS"}
            text(x, 179 if below else 150, name, 9.5, 600, "middle", "iq", True)
        else:
            groups.setdefault(bpw, []).append(name)
    for i, (bpw, names) in enumerate(sorted(groups.items())):
        x = sx(bpw)
        color = "k" if any(name.endswith("_K") for name in names) else "legacy"
        draw_marker(out, theme, x, 220, color)
        text(x, 237 if i % 2 else 208, "/".join(names), 9.5, 600, "middle", color, True)
    out.append("</svg>")
    return "\n".join(out)


# llama.cpp fallback_type_for on the K=1152 expert down projection.
INKLING_FALLBACKS = {
    **{name: ("IQ4_NL", 4.5) for name in sorted(IQ_TYPES - {"IQ4_NL"})},
    "Q2_K": ("Q4_0", 4.5), "Q3_K": ("Q4_0", 4.5), "Q4_K": ("Q5_0", 5.5),
    "Q5_K": ("Q5_1", 6.0), "Q6_K": ("Q8_0", 8.5),
}
INKLING_NATIVE = {"Q4_0", "IQ4_NL", "Q5_0", "Q8_0"}


def irregular_table() -> str:
    lines = [
        "| Requested GGUF type | Native at `K=1152` | llama.cpp fallback | Fallback bpw on this tensor |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for actual, bpw in dict.fromkeys(INKLING_FALLBACKS.values()):
        names = ", ".join(f"`{name}`" for name, (fallback, _) in INKLING_FALLBACKS.items() if fallback == actual)
        lines.append(f"| {names} | Unsupported | `{actual}` | {bpw:.3f} |")
    return "\n".join(lines)


FTQ_ROT_SERIES = [
    ("ftq_none", "FTQ (no rot)", "ftq_none", "2.5 3", 2.0, 3.0),
    ("ftq_rot_out", "FTQ (rot_out)", "ftq_rot_out", "5 2 1.5 2", 2.0, 3.0),
    ("ftq_rot_in", "FTQ (rot_in)", "ftq_rot_in", "7 3", 2.2, 3.2),
    ("ftq_rot_both", "FTQ (rot_in+out)", "ftq", "", 2.8, 4.2),
]

EXPECTED_REAL_SERIES = {name for name, *_ in FTQ_ROT_SERIES} | {"gguf"}


def parse_real_quality_file(path: Path) -> Dict[str, Dict[str, List[Dict]]]:
    """Parse real-weight Qwen4 quality snapshot with full and dense scopes."""
    scopes: Dict[str, Dict[str, Dict[str, Dict]]] = {}
    current_scope: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[scope:") and line.endswith("]"):
            current_scope = line[len("[scope:"):-1].strip()
            scopes.setdefault(current_scope, {s: {} for s in EXPECTED_REAL_SERIES})
            continue
        if not line.startswith("|") or current_scope is None:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if cols[0] == "Series":
            continue
        if len(cols) != 5:
            raise ValueError(f"Unknown row layout in {path}: {line}")
        series_name, fmt_name, bpw, sqnr, nmse = cols
        if series_name not in EXPECTED_REAL_SERIES:
            raise ValueError(f"Unexpected series {series_name!r} in {path}")
        row = dict(name=fmt_name, bpw=float(bpw), sqnr=float(sqnr), nmse=float(nmse))
        if scopes[current_scope][series_name].setdefault(fmt_name, row) != row:
            raise ValueError(f"Conflicting measurements for {current_scope}/{series_name}/{fmt_name}")

    if set(scopes.keys()) != {"full", "dense"}:
        raise ValueError(f"Expected full and dense scopes in {path}, got {sorted(scopes.keys())}")
    out: Dict[str, Dict[str, List[Dict]]] = {}
    for scope_name, series_map in scopes.items():
        if set(series_map["gguf"].keys()) != set(NATIVE_BYTES_256.keys()):
            raise ValueError(f"Unexpected GGUF format list in {path} [{scope_name}]")
        for name, row in series_map["gguf"].items():
            if not abs(row["bpw"] - NATIVE_BYTES_256[name] / 32) <= 0.00050001:
                raise ValueError(f"{path} [{scope_name}]: {name} storage cost does not match the native type")
        for ftq_key, *_ in FTQ_ROT_SERIES:
            if len(series_map[ftq_key]) != 13:
                raise ValueError(f"{path} [{scope_name}]: expected 13 rates for {ftq_key}, got {len(series_map[ftq_key])}")
        out[scope_name] = {k: sorted(v.values(), key=lambda r: r["bpw"]) for k, v in series_map.items()}
    return out


def update_readme(path: Path, real_quality: Dict[str, Dict[str, List[Dict]]]) -> None:
    full = real_quality["full"]
    summary = (
        f"The [Qwen4-35B-A3B real-weight benchmark](benchmarks/README.md#recorded-baseline-snapshot-readme-charts) "
        f"measures **{len(full['ftq_rot_both'])} FTQ rates across 4 FWHT-128 rotation modes** "
        f"(`no rot`, `rot_out`, `rot_in`, `rot_in+out`) and **{len(full['gguf'])} native GGUF types** "
        "on real BF16 checkpoint weights (L19/L20 dense projections and L0/L20/L39 MoE experts) "
        "using 32 refinement passes."
    )
    doc = path.read_text(encoding="utf-8")
    for key, content in [("quality-summary", summary), ("irregular-table", irregular_table())]:
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if doc.count(start) != 1 or doc.count(end) != 1:
            raise ValueError(f"Missing or duplicate README markers for {key}")
        left = doc.index(start) + len(start)
        right = doc.index(end, left)
        doc = doc[:left] + "\n" + content + "\n" + doc[right:]
    path.write_text(doc, encoding="utf-8")


# Explicit panel-relative label offsets (dx, dy, anchor) tuned for zero overlap.
QUALITY_LABEL_OFFSETS = {
    "full": {
        "IQ1_S": (2, -16, "end"),
        "IQ1_M": (15, -1, "start"),
        "IQ2_XXS": (2, -17, "start"),
        "IQ2_XS": (38, -26, "start"),
        "Q2_K": (42, -13, "start"),
        "IQ2_S": (52, -5, "start"),
        "IQ3_XXS": (22, -3, "start"),
        "IQ3_S": (24, -7, "start"),
        "Q3_K": (24, 7, "start"),
        "IQ4_XS": (-22, 32, "end"),
        "Q4_0": (12, -9, "start"),
        "IQ4_NL": (26, 4, "start"),
        "Q4_K": (24, 15, "start"),
        "Q5_0": (14, -6, "start"),
        "Q5_K": (18, 6, "start"),
        "Q6_K": (14, 0, "start"),
        "Q8_0": (-13, 3, "end"),
    },
    "dense": {
        "IQ1_S": (2, -16, "end"),
        "IQ1_M": (15, -2, "start"),
        "IQ2_XXS": (2, -17, "start"),
        "IQ2_XS": (38, -26, "start"),
        "Q2_K": (42, -13, "start"),
        "IQ2_S": (52, -4, "start"),
        "IQ3_XXS": (22, -3, "start"),
        "IQ3_S": (24, -7, "start"),
        "Q3_K": (24, 7, "start"),
        "IQ4_XS": (-22, 34, "end"),
        "Q4_0": (12, -10, "start"),
        "IQ4_NL": (26, 2, "start"),
        "Q4_K": (36, 12, "start"),
        "Q5_0": (14, -8, "start"),
        "Q5_K": (18, -2, "start"),
        "Q6_K": (16, 10, "start"),
        "Q8_0": (-2, -14, "end"),
    },
}


def build_quality_svg(real_quality: Dict[str, Dict[str, List[Dict]]], theme: Dict[str, str]) -> str:
    out = svg_header(1200, 620, theme, "Qwen4-35B-A3B · Real-weight quantization error")
    text, rect = drawing_tools(out, theme)

    def line(x, y, a, b, color, width=1, dash=""):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<path d="M{x:.1f} {y:.1f} L{a:.1f} {b:.1f}" '
            f'stroke="{theme[color]}" stroke-width="{width}" fill="none"{dash_attr}/>'
        )

    def sy(sqnr):
        # log10(NMSE) = -SQNR / 10. Each decade spans 80 pixels.
        if not 2 <= sqnr <= 50:
            raise ValueError(f"Weight NMSE outside the plot range (SQNR {sqnr})")
        return 148 + (sqnr - 2) * 8

    text(30, 36, "Qwen4-35B-A3B   /   Real-weight quantization error", 23, 750)
    text(
        30, 61,
        "13 FTQ rates (4 FWHT-128 rotation modes) vs. 17 native GGUF types at measured effective bpw. "
        "NMSE uses a log scale. Lower is better.",
        13.5, 500, color="muted",
    )

    # Unified legend (4 FTQ modes in legend order from flagship to baseline, plus 3 GGUF families).
    legend_ftq = [
        (48, "ftq_rot_both"),
        (232, "ftq_rot_in"),
        (386, "ftq_rot_out"),
        (548, "ftq_none"),
    ]
    series_meta = {k: (lbl, col, dash, lw, mr) for k, lbl, col, dash, lw, mr in FTQ_ROT_SERIES}
    for lx, key in legend_ftq:
        lbl, col, dash, lw, mr = series_meta[key]
        line(lx - 15, 96, lx + 15, 96, col, lw, dash)
        out.append(f'<circle cx="{lx}" cy="96" r="{mr}" fill="{theme[col]}"/>')
        text(lx + 21, 100.5, lbl, 12.5, 650)

    for lx, lbl, family in [(738, "GGUF IQ", "iq"), (856, "GGUF K", "k"), (970, "GGUF legacy", "legacy")]:
        draw_marker(out, theme, lx, 96, family)
        text(lx + 12, 100.5, lbl, 12.5, 650)

    out.append('<g transform="translate(22 340) rotate(-90)">')
    text(0, 0, "Normalized mean squared error (NMSE)", 13.5, 650, "middle")
    out.append("</g>")

    panels = [
        ("full", "Full model (schedule-weighted · 95.8% MoE experts)", 84),
        ("dense", "Dense projections (Attention + DeltaNet + Shared)", 656),
    ]
    pw = 510  # 68 px per bpw across [1.0, 8.5]
    ph = 384  # 80 px per decade across [1e-1, 1e-5]

    for scope_key, panel_title, x0 in panels:
        def sx(bpw, base=x0):
            return base + 68 * (bpw - 1)

        data = real_quality[scope_key]
        text(x0, 134, panel_title, 13.5, 700)
        rect(x0, 148, pw, ph, "panel_bg", radius=6)
        for exponent in range(1, 6):
            y = sy(10 * exponent)
            rect(x0, y, pw, 1, "border")
            if scope_key == "full":
                text(x0 - 8, y + 4.5, f"{10**(-exponent):.{exponent}f}", 11.5, 500, "end", "muted", True)
        for tick in [1, 2, 3, 4, 5, 6, 7, 8, 8.5]:
            x = sx(tick)
            rect(x, 148, 1, ph, "border")
            tick_lbl = "8.5" if tick == 8.5 else str(int(tick))
            text(x, 551, tick_lbl, 11.5, 500, "middle", "muted", True)
        text(x0 + pw / 2, 574, "Effective bits per weight (bpw)", 12.5, 650, "middle")

        # Draw GGUF markers and labels first so FTQ curves remain legible on top.
        offsets = QUALITY_LABEL_OFFSETS[scope_key]
        for row in data["gguf"]:
            name = row["name"]
            x, y = sx(row["bpw"]), sy(row["sqnr"])
            dx, dy, anchor = offsets[name]
            lx, ly = x + dx, y + dy
            family = "iq" if name in IQ_TYPES else "k" if name.endswith("_K") else "legacy"
            line(x, y, lx - 3 if anchor == "start" else lx + 3, ly - 3.5, "axis", 0.9)
            draw_marker(out, theme, x, y, family)
            text(lx, ly, name, 10.5, 650, anchor, family, True)

        # Draw the 4 FTQ rotation modes from baseline up to flagship rot_in+out.
        for key, _, col, dash, lw, mr in FTQ_ROT_SERIES:
            points = [(sx(r["bpw"]), sy(r["sqnr"])) for r in data[key]]
            d_str = " ".join(
                f"{'M' if i == 0 else 'L'}{px:.2f} {py:.2f}"
                for i, (px, py) in enumerate(points)
            )
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(
                f'<path d="{d_str}" stroke="{theme[col]}" stroke-width="{lw}" '
                f'fill="none" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'
            )
            for px, py in points:
                out.append(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{mr}" fill="{theme[col]}" '
                    f'data-series="{key}" data-scope="{scope_key}"/>'
                )

    text(
        30, 602,
        "Real Qwen4-35B-A3B BF16 weights (L19/L20 dense + L0/L20/L39 MoE experts)   ·   "
        "32 refinement passes   ·   NMSE = Σ(w − ŵ)² / Σw²",
        12, 500, color="muted",
    )
    out.append("</svg>")
    return "\n".join(out)


def build_latency_svg(model: str, panels: List[Tuple[str, Dict]], theme: Dict[str, str]) -> str:
    """Keep timings in milliseconds and separate formats by family."""
    ink = model == "Inkling-2-Mini"
    height = 775 if ink else 1101
    title = f"{model} · Core-layer latency"
    out = svg_header(1080, height, theme, title)
    text, rect = drawing_tools(out, theme)
    text(24, 35, title, 23, 750)
    text(24, 61, "Milliseconds per synthetic forward pass   /   Decode M=1   /   Prefill M=512   /   Lower is faster", 14, color="muted")
    step = 820 / len(panels)
    text(24, 118, "Format", 14, 700)
    text(223, 118, "bpw", 14, 700, "end")
    for n, (label, _) in enumerate(panels):
        center = 242 + step*(n+0.5)
        text(center, 92, label, 14, 700, "middle")
        for k, phase in enumerate(["Decode", "Prefill"]):
            text(center+(k-0.5)*step/2, 118, phase, 13, 600, "middle", "muted")
    y = 132
    for fmt, caption, color in [("ftq", "FTQ", "prefill"), ("gguf", "Native GGUF types", "gguf")]:
        groups = [{(r["name"], r["bpw"]): r for r in data[fmt]} for _, data in panels]
        if any(g.keys() != groups[0].keys() for g in groups):
            raise ValueError("Inconsistent format or storage costs between devices")
        rect(16, y, 1048, 32, "badge_bg", radius=4)
        text(24, y+22, caption, 15, 750, color=color)
        y += 34
        for i, key in enumerate(groups[0]):
            if i % 2 == 0:
                rect(16, y, 1048, 27, "panel_bg")
            text(24, y+18, key[0], 13, 650, mono=True)
            text(223, y+18, f"{key[1]:.3f}", 13, 600, "end", "muted", True)
            for n, group in enumerate(groups):
                for k, phase in enumerate(["decode", "prefill"]):
                    value = f"{group[key][phase]:.{2-k}f}"
                    text(242 + step*(n+0.25+k/2), y+18, value, 13, 600, "middle", mono=True)
            y += 27
    y += 22
    if ink:
        text(24, y, "13 GGUF types require fallback at K=1152 and are excluded.", 14, 700)
        y += 24
    text(24, y, "Each format is timed independently. Effective bpw includes quantization metadata.", 13, color="muted")
    text(24, y+23, "GPU-EXACT · 2 passes · Gaussian weights · 256 MiB cold cache · minimum of 20 runs · Prefill accuracy was not measured.", 13)
    text(24, y+46, "* Historical PRO 6000 measurements use 10 iterations. See benchmarks/README.md for build versions and raw timings.", 13, color="muted")
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--update-readme", type=Path, help="Refresh marked quality summaries and the irregular-shape table")
    args = parser.parse_args()

    rdir = args.results_dir
    odir = args.out_dir
    odir.mkdir(parents=True, exist_ok=True)

    ftq_rates = parse_ftq_cli_info(rdir / "ftq_cli_info.txt")

    real_quality = parse_real_quality_file(rdir / "quality32_real_qwen4.txt")

    for mode, theme in THEMES.items():
        (odir / f"bitrates-coverage-{mode}.svg").write_text(
            build_bitrates_svg(ftq_rates, real_quality["full"]["gguf"], theme), encoding="utf-8"
        )

        (odir / f"quality-mse-bpw-{mode}.svg").write_text(
            build_quality_svg(real_quality, theme), encoding="utf-8"
        )

    devices = [
        ("RTX 4090 · CUDA", "cuda_4090"),
        ("M5 Ultra · Metal run 1", "metal_m5ultra"),
        ("M5 Ultra · Metal run 2", "metal_m5ultra_repeat"),
        ("PRO 6000 · CUDA *", "cuda_pro6000"),
    ]
    for key, model, suffix in [("qwen4", "Qwen4-35B-A3B", ""), ("inkling2", "Inkling-2-Mini", "-inkling2")]:
        panels = [(label, parse_bench_file(rdir / f"{prefix}_{key}.txt")) for label, prefix in devices]
        for mode, theme in THEMES.items():
            (odir / f"speedup-vs-gguf{suffix}-{mode}.svg").write_text(
                build_latency_svg(model, panels, theme), encoding="utf-8"
            )

    if args.update_readme:
        update_readme(args.update_readme, real_quality)


if __name__ == "__main__":
    main()
