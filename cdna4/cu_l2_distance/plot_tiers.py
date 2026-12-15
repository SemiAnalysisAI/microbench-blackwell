#!/usr/bin/env python3
"""Plot results/tiers.csv: latency of each tier by XCD and by CU number, and
print the headline numbers. The timer overhead is subtracted everywhere."""

import os

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TIERS = ["L1", "L2", "Infinity Cache", "HBM"]
MODES = {0: "one CU at a time", 1: "all CUs at once"}

df = pd.read_csv(os.path.join(RESULTS, "tiers.csv"))
timer = df[df.tier == "timer"]
overhead = timer["median"].median()
mhz = df.core_mhz.median()
stats = ["p10", "p25", "median", "p75", "p90", "mean"]
df[stats] -= overhead


def size(nbytes):
    return next(f"{nbytes >> e} {unit}" for e, unit in ((30, "GB"), (20, "MB"), (10, "KB")) if nbytes >> e)


def ns_axis(ax):
    ax.secondary_yaxis("right", functions=(lambda c: c * 1000 / mhz, lambda n: n * mhz / 1000)).set_ylabel("ns")


print(f"timer overhead {overhead:.0f} ticks (p10 {timer.p10.min():.0f}, p90 {timer.p90.max():.0f}), "
      f"core clock {mhz:.1f} MHz ({df.core_mhz.min():.1f} to {df.core_mhz.max():.1f})")
for tier in TIERS:
    for at_once, mode in MODES.items():
        d = df[(df.tier == tier) & (df.at_once == at_once)]
        # Across CUs: the median CU. Across repeats: how far the mean of all CUs moves.
        per_repeat = d.groupby("repeat")["mean"].mean()
        print(f"{tier:15s} {mode:17s} " + "  ".join(f"{s} {d[s].median():6.1f}" for s in stats)
              + f"  = median {d['median'].median() * 1000 / mhz:5.1f} ns, p90 {d.p90.median() * 1000 / mhz:5.1f} ns"
              + f"  mean per repeat {per_repeat.min():.1f} to {per_repeat.max():.1f}")

# By XCD. Half of the lines of a large list are in the memory of each I/O die, so
# p25 is the latency to the nearer half and p75 to the farther half.
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
for ax, tier in zip(axes.ravel(), TIERS):
    for at_once, mode in MODES.items():
        d = df[(df.tier == tier) & (df.at_once == at_once)]
        for k, (stat, marker) in enumerate([("p25", "v"), ("mean", "o"), ("p75", "^")]):
            g = d.groupby("xcd")[stat]
            ax.errorbar(g.median().index + (at_once - 0.5) * 0.4 + (k - 1) * 0.1, g.median(),
                        yerr=[g.median() - g.min(), g.max() - g.median()], fmt=marker, markersize=4,
                        color=f"C{at_once}", capsize=2, label=f"{stat} of the hops, {mode}")
    ax.set_title(f"{tier} ({size(d.bytes.iloc[0])} list)")
    ax.set_xlabel("XCD")
    ax.set_ylabel("latency (core clock cycles)")
    ax.grid(True, alpha=0.3)
    ns_axis(ax)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=9,
           title="marker: median CU of the XCD, bar: all its CUs and repeats")
fig.suptitle("Load latency by XCD")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(RESULTS, "tiers_by_xcd.png"), dpi=150)

# By CU number. The bar is the spread of the five repeats.
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
for ax, tier in zip(axes.ravel(), TIERS):
    for at_once, mode in MODES.items():
        d = df[(df.tier == tier) & (df.at_once == at_once)]
        for se in sorted(d.se.unique()):
            r = d[d.se == se].groupby(["cu", "repeat"])["mean"].mean().unstack()
            ax.errorbar(r.index, r.mean(1), yerr=[r.mean(1) - r.min(1), r.max(1) - r.mean(1)], capsize=2, color=f"C{se}",
                        linestyle="--" if at_once else "-", marker="o", markersize=3, label=f"shader engine {se}, {mode}")
    ax.set_title(f"{tier} ({size(d.bytes.iloc[0])} list)")
    ax.set_xlabel("CU number inside the shader engine")
    ax.set_ylabel("mean latency (core clock cycles)")
    ax.grid(True, alpha=0.3)
    ns_axis(ax)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9,
           title="mean of the 8 XCDs, bar: spread of the repeats")
fig.suptitle("Load latency by CU number")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(RESULTS, "tiers_by_cu.png"), dpi=150)
