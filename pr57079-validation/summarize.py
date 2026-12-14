"""Summarize pr57079 validation arms: python3 summarize.py <results_dir>."""

import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def acc(d):
    g = load(d / "gsm8k.json")
    if not g:
        return "-"
    for k in ("accuracy", "acc", "score"):
        if k in g:
            return f"{g[k]:.4f}"
    return "?"


def bench(d, c):
    b = load(d / f"bench_c{c}.json")
    if not b:
        return "-"
    return f"{b['output_throughput']:.1f} ({b['mean_tpot_ms']:.2f})"


print("| Arm | Backend | GSM8K | c=1 tok/s (TPOT ms) | c=16 tok/s (TPOT ms) |")
print("|---|---|---|---|---|")
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    bt = (d / "backend.txt").read_text().split() if (d / "backend.txt").exists() else []
    backend = ",".join(w for w in bt if w.isupper() and "_" in w) or "-"
    print(f"| {d.name} | {backend} | {acc(d)} | {bench(d, 1)} | {bench(d, 16)} |")
