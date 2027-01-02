#!/usr/bin/env python3
"""Check FTQ operator coverage, accuracy, and optionally latency regression.

Record a baseline on a quiet runner using --device LABEL --output baseline.json.
Use the same label, device selection, environment, and case arguments with the
candidate binary and --baseline baseline.json. Give each distinct hardware,
driver, build configuration and clock policy a different label. Source
revisions may differ. Without --baseline, only coverage and accuracy are gated.

The benchmark measures synchronous wall time, including GPU submission and
completion waits. Useful GB/s is modeled minimum operand traffic divided by
latency. The copy comparison is a same-run reference measured with the same
wall clock.
Useful TOPS counts two operations per multiply-add. Cache residency and
dispatch costs affect both comparisons. Neither metric is a hardware counter.
"""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

ERROR_LIMIT = {"w8a8": .04, "fp16": .005, "f32": .001}
PREFIX = "FTQ_HW "
CASE_FIELDS = {
    "backend", "kind", "tokens", "q3", "rows", "cols", "topk",
    "active", "path", "scratch", "bytes", "rel_l2", "samples_us",
}
SCHEMA = 1


def parse_rows(log):
    rows = []
    for line in log.splitlines():
        if re.search(r"\[\s*skip(?:ped)?\b", line, re.IGNORECASE):
            raise ValueError(f"benchmark reported a skip: {line}")
        if line.startswith(PREFIX):
            row = json.loads(line[len(PREFIX):])
            if not isinstance(row, dict):
                raise ValueError("FTQ_HW record must be a JSON object")
            rows.append(row)
    return rows


def integer(row, field, minimum):
    value = row.get(field)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def number(value, field):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def case_key(row):
    return (row["kind"], row.get("tokens", 0), row.get("q3", 0))


def validate(config, rows):
    expected = {("copy", 0, 0)}
    for tokens in config["tokens"]:
        kind = "decode" if tokens == 1 else "prefill"
        for rate in config["moe_rates"]:
            expected.update(((kind, tokens, rate), ("moe", tokens, rate)))
    metrics = {}
    for row in rows:
        kind = row.get("kind")
        if kind == "copy":
            key = ("copy", 0, 0)
            if not isinstance(row.get("hardware"), str) or not row["hardware"].strip():
                raise ValueError("missing hardware identification")
            if case_key(row) != key:
                raise ValueError("copy record must omit tokens and q3")
        else:
            if not CASE_FIELDS <= row.keys():
                raise ValueError(f"missing case fields: {sorted(CASE_FIELDS - row.keys())}")
            tokens = integer(row, "tokens", 1)
            rate = integer(row, "q3", 8)
            if not isinstance(kind, str):
                raise ValueError("kind must be a string")
            key = (kind, tokens, rate)
            if row["backend"] != config["backend"]:
                raise ValueError(f"{key}: backend differs from the requested backend")
            for dim in ("rows", "cols"):
                if integer(row, dim, 1) != config[dim]:
                    raise ValueError(f"{key}: {dim} differs from the requested dimension")
            topk = config["topk"] if kind == "moe" else 1
            if integer(row, "topk", 1) != topk:
                raise ValueError(f"{key}: incorrect topk")
            max_active = min(config["experts"], tokens * topk) if kind == "moe" else 1
            if integer(row, "active", topk) > max_active:
                raise ValueError(f"{key}: active expert count exceeds possible routing")
            path = integer(row, "path", 1)
            if config.get("require_w8a8_prefill") and tokens >= 16 and path != 3:
                raise ValueError(f"{key}: expected W8A8 MMA, got path {path}")
            integer(row, "scratch", 0)
            error = number(row["rel_l2"], "rel_l2")
            if not 0 <= error <= ERROR_LIMIT[config["mode"]]:
                raise ValueError(f"{key}: rel_l2 {error:.6g} exceeds accuracy contract")
        if key not in expected:
            raise ValueError(f"unexpected case {key}")
        if key in metrics:
            raise ValueError(f"duplicate case {key}")
        samples = row.get("samples_us")
        if (not isinstance(samples, list) or len(samples) != config["iters"]
                or any(number(us, "samples_us") <= 0 for us in samples)):
            raise ValueError(f"{key}: samples_us must contain exactly {config['iters']} positive times")
        samples = sorted(samples)
        p50 = statistics.median(samples)
        p90 = samples[math.ceil(.90 * len(samples)) - 1]
        bytes_per_us = integer(row, "bytes", 1) / p50
        stat = dict(row, p50_us=p50, p90_us=p90)
        if kind == "copy":
            stat["copy_gb_s"] = bytes_per_us / 1e3
        else:
            stat["useful_gb_s"] = bytes_per_us / 1e3
            stat["useful_tops"] = 2 * tokens * topk * row["rows"] * row["cols"] / p50 / 1e6
        metrics[key] = stat
    if missing := expected - metrics.keys():
        raise ValueError(f"missing cases: {sorted(missing)}")
    copy_gb_s = metrics["copy", 0, 0]["copy_gb_s"]
    for stat in metrics.values():
        if stat["kind"] != "copy":
            stat["useful_bw_to_copy"] = stat["useful_gb_s"] / copy_gb_s
    return {"schema": SCHEMA, "config": config, "cases": [metrics[key] for key in sorted(metrics)]}


def compare(before, after, p50_limit, p90_limit):
    if before.get("schema") != SCHEMA or after.get("schema") != SCHEMA:
        raise ValueError("unsupported report schema")
    before_config = before["config"]
    after_config = after["config"]
    changed = sorted(k for k in before_config.keys() | after_config.keys()
                     if before_config.get(k) != after_config.get(k))
    if changed:
        raise ValueError(f"baseline configuration differs in {', '.join(changed)}")
    old_cases = validate(before_config, before["cases"])["cases"]
    new_cases = validate(after_config, after["cases"])["cases"]
    failures = []
    for old, new in zip(old_cases, new_cases):
        label = str(case_key(new))
        for field in ("bytes", "active", "hardware"):
            if old.get(field) != new.get(field):
                raise ValueError(f"{label}: baseline differs in {field}")
        if new["kind"] == "copy":
            if abs(new["p50_us"] / old["p50_us"] - 1) > .25:
                failures.append("copy p50 drift exceeds 25%, repeat on a quiet device")
            continue
        if old["path"] != new["path"]:
            failures.append(f"{label}: path changed {old['path']} -> {new['path']}")
        if new["scratch"] > old["scratch"]:
            failures.append(f"{label}: scratch increased {old['scratch']} -> {new['scratch']} bytes")
        for stat, limit in (("p50_us", p50_limit), ("p90_us", p90_limit)):
            regression = new[stat] / old[stat] - 1
            if regression > limit:
                failures.append(f"{label}: {stat} increased {regression:.1%} (limit {limit:.1%})")
    return failures


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def integer_list(value):
    values = [positive_int(v) for v in value.split(",")]
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected distinct comma-separated integers")
    return values


def pct(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative percentage")
    return value / 100


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bench", type=Path)
    parser.add_argument("--backend", required=True, choices=("cpu", "cuda", "metal", "vulkan"))
    parser.add_argument("--device", required=True, help="label identifying the hardware and runner settings")
    parser.add_argument("--rows", type=positive_int, default=128)
    parser.add_argument("--cols", type=positive_int, default=256)
    parser.add_argument("--tokens", type=integer_list, default=[1, 16])
    parser.add_argument("--moe-rates", type=integer_list, default=[32], help="code rates in eighths of a bit")
    parser.add_argument("--experts", type=positive_int, default=4)
    parser.add_argument("--topk", type=positive_int, default=2)
    parser.add_argument("--warmup", type=nonnegative_int, default=2)
    parser.add_argument("--iters", type=positive_int, default=10)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--mode", choices=ERROR_LIMIT, default="f32")
    parser.add_argument("--require-w8a8-prefill", action="store_true",
                        help="require W8A8 MMA for dense and routed cases of 16+ tokens")
    parser.add_argument("--gpu", type=nonnegative_int)
    parser.add_argument("--vk-device", type=nonnegative_int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--p50-tolerance-pct", type=pct, default=.1)
    parser.add_argument("--p90-tolerance-pct", type=pct, default=.2)
    args = parser.parse_args()
    if args.require_w8a8_prefill and (args.mode != "w8a8" or max(args.tokens) < 16):
        parser.error("--require-w8a8-prefill needs w8a8 mode and a 16+ token case")
    if args.topk > args.experts:
        parser.error("--topk cannot exceed --experts")
    if any(not 8 <= q3 <= 64 for q3 in args.moe_rates):
        parser.error("--moe-rates values must be in [8, 64]")
    if args.output and args.baseline and args.output.resolve() == args.baseline.resolve():
        parser.error("--output and --baseline must be distinct")
    config = dict(vars(args))
    for field in ("bench", "output", "baseline", "p50_tolerance_pct", "p90_tolerance_pct"):
        del config[field]
    cmd = [str(args.bench.resolve()), "--suite", "efficiency", "--cold-mb", "0"]
    for key, value in config.items():
        if key in ("device", "require_w8a8_prefill") or value is None:
            continue
        if isinstance(value, list):
            value = ",".join(map(str, value))
        cmd.extend(("--" + key.replace("_", "-"), str(value)))
    try:
        run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if run.returncode:
            print(run.stdout, file=sys.stderr, end="")
            raise ValueError(f"benchmark exited with status {run.returncode}")
        report = validate(config, parse_rows(run.stdout))
        report["command"] = cmd
        failures = []
        if args.baseline:
            before = json.loads(args.baseline.read_text())
            failures = compare(before, report, args.p50_tolerance_pct, args.p90_tolerance_pct)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for case in report["cases"]:
            label = str(case_key(case))
            detail = (f"copy={case['copy_gb_s']:.1f} GB/s" if case["kind"] == "copy"
                      else f"useful={case['useful_gb_s']:.1f} GB/s "
                           f"({case['useful_bw_to_copy']:.1%} of copy), "
                           f"{case['useful_tops']:.3f} TOPS, path={case['path']}, "
                           f"scratch={case['scratch']} B, rel_l2={case['rel_l2']:.4g}")
            print(f"{label} p50={case['p50_us']:.2f} us p90={case['p90_us']:.2f} us {detail}")
        for failure in failures:
            print(f"efficiency regression: {failure}", file=sys.stderr)
        return int(bool(failures))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as err:
        print(f"efficiency check failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
