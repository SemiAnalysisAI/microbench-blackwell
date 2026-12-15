#!/usr/bin/env python3
"""Plot results/sweep.csv: latency against list size, with a step where each cache
ends. The timer overhead measured in results/tiers.csv is subtracted."""

import os

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Capacities from the KFD topology in sysfs: the L1 of a CU, the L2 of an XCD, the Infinity Cache.
CACHES = {"L1, 32 KB": 32 << 10, "L2, 4 MB": 4 << 20, "Infinity Cache, 256 MB": 256 << 20}

tiers = pd.read_csv(os.path.join(RESULTS, "tiers.csv"))
overhead = tiers[tiers.tier == "timer"]["median"].median()
mhz = tiers.core_mhz.median()
df = pd.read_csv(os.path.join(RESULTS, "sweep.csv"))

fig, ax = plt.subplots(figsize=(12, 6))
size = df.groupby("bytes")
ax.fill_between(size.p25.median().index, size.p25.median() - overhead, size.p75.median() - overhead,
                color="0.85", label="p25 to p75 of the hops")
for xcd, d in df.groupby("xcd"):
    ax.plot(d.groupby("bytes")["mean"].mean() - overhead, linewidth=1, label=f"mean, a CU of XCD {xcd}")
for label, nbytes in CACHES.items():
    ax.axvline(nbytes, color="black", linestyle=":", linewidth=1)
    ax.text(nbytes, 1.01, label, transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
ax.set_xscale("log", base=2)
ticks = [1 << e for e in range(12, 35, 2)]
ax.set_xticks(ticks, [f"{t >> 10} KB" if t < 1 << 20 else f"{t >> 20} MB" if t < 1 << 30 else f"{t >> 30} GB" for t in ticks])
ax.set_xlabel("list size")
ax.set_ylabel("latency (core clock cycles)")
ax.secondary_yaxis("right", functions=(lambda c: c * 1000 / mhz, lambda n: n * mhz / 1000)).set_ylabel("ns")
ax.set_ylim(0)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
ax.set_title("Pointer chase latency against list size, one CU at a time", pad=18)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "sweep.png"), dpi=150)

steps = size["mean"].mean() - overhead
print("bytes, mean latency (core clock cycles)")
print(steps.round(1).to_string())
