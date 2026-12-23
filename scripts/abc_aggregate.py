# -*- coding: utf-8 -*-
"""Aggregate the 5 raw per-round JSON files into median-across-rounds stats."""
import json
import os
import statistics
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "outputs/abc_experiment"
rounds = []
for i in range(1, 6):
    with open(os.path.join(out, "rounds", f"round_{i:02d}.json"), encoding="utf-8") as f:
        rounds.append(json.load(f))

metrics = ["stage1_event_ms", "kernel_event_ms", "full_event_ms", "full_wall_ms"]
agg = {}
for res in rounds[0]["results"]:
    agg[res] = {}
    for v in ("A", "B", "C"):
        agg[res][v] = {}
        for m in metrics:
            vals = [r["results"][res][v][m] for r in rounds]
            agg[res][v][m] = {
                "median_across_rounds": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
                "all_rounds": vals,
            }

with open(os.path.join(out, "aggregate.json"), "w", encoding="utf-8") as f:
    json.dump(agg, f, indent=2, ensure_ascii=False)

for res in agg:
    print(f"\n{res}  (median across 5 rounds)")
    print(f"{'var':<4} {'stage1':>10} {'kernel':>10} {'full_event':>11} {'full_wall':>11}")
    for v in ("A", "B", "C"):
        a = agg[res][v]
        print(f"{v:<4} {a['stage1_event_ms']['median_across_rounds']:>10.4f} "
              f"{a['kernel_event_ms']['median_across_rounds']:>10.4f} "
              f"{a['full_event_ms']['median_across_rounds']:>11.4f} "
              f"{a['full_wall_ms']['median_across_rounds']:>11.4f}")
    print("  B/A, C/A (stage1 / kernel / full_wall):")
    for m in ["stage1_event_ms", "kernel_event_ms", "full_wall_ms"]:
        a = agg[res]["A"][m]["median_across_rounds"]
        b = agg[res]["B"][m]["median_across_rounds"]
        c = agg[res]["C"][m]["median_across_rounds"]
        print(f"    {m:<18} B/A={b/a:6.3f}  C/A={c/a:6.3f}")
