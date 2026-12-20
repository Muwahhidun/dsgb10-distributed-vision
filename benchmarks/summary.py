#!/usr/bin/env python3
"""Check both published samples and recompute the reported medians and tails."""
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import median


def load(name, offset, expected):
    with Path(__file__).with_name(name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["pair"]) for r in rows] != list(range(1, 61)):
        raise ValueError(f"{name}: expected pairs 1..60 once and in order")
    groups = {k: [r for r in rows if float(r[offset]) == k] for k in expected}
    if any(len(g) != 20 for g in groups.values()):
        raise ValueError(f"{name}: expected 20 pairs per delay")
    return rows, groups


def report(rows, field):
    values = sorted(float(r[field]) for r in rows)
    if not all(isfinite(v) and v > 0 for v in values):
        raise ValueError(field)
    print(f"{field:14s} {median(values):10.4f} {values[ceil(.95 * len(values)) - 1]:10.4f} {max(values):10.4f}")


if __name__ == "__main__":
    print(f"{'Metric':14s} {'Median':>10s} {'p95':>10s} {'Max':>10s}")
    single, _ = load("single.csv", "offset_ms", [0, 450, 1800])
    for key in ("gap_ms", "image_ttft_ms", "wall_ms"):
        report(single, key)
    batch, grouped = load("batch.csv", "offset_s", [.12, 3, -7])
    report(batch, "wall_s")
    for offset, trials in grouped.items():
        print(f"Offset {offset:+g}s, {sum(int(t['overlapped']) for t in trials)}/20 overlapped")
        report(trials, "wall_s")
        report(trials, "image_ttft_s")
