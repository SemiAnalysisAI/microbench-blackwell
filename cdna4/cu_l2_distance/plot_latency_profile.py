#!/usr/bin/env python3
"""Plot results/profile_*_solo.csv: the latency of one CU to every line of a list.

Top: lines sorted by latency, as in the Blackwell profile. Bottom: the first
64 KB in address order, from a CU of XCD 0 and a CU of XCD 4, which shows how
addresses are spread over the two halves of the L2 and over the two I/O dies."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LINE = 128
TIERS = {"L2": "l2", "Infinity Cache": "infinity_cache"}

tiers = pd.read_csv(os.path.join(RESULTS, "tiers.csv"))
overhead = tiers[tiers.tier == "timer"]["median"].median()

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for col, (tier, name) in enumerate(TIERS.items()):
    prof = pd.read_csv(os.path.join(RESULTS, f"profile_{name}_solo.csv")) - overhead
    mb = (np.arange(len(prof)) + 1) * LINE / 2**20

    ax = axes[0, col]
    ax.plot(mb, np.sort(prof.xcd0))
    ax.set_xlabel("cumulative data size (MB), lines sorted by latency")
    ax.set_ylabel("latency (core clock cycles)")
    # The few lines that miss the cache would flatten everything else.
    ax.set_ylim(0, 1.25 * np.percentile(prof.xcd0, 99))
    ax.set_title(f"{tier}: {mb[-1]:g} MB list, first CU of XCD 0")
    ax.grid(True, alpha=0.3)

    ax = axes[1, col]
    kb = np.arange(512) * LINE / 1024
    # XCD 0 is drawn thicker: in the L2 the two lines lie on top of each other.
    for xcd, width in (("xcd0", 2.5), ("xcd4", 1)):
        ax.step(kb, prof[xcd][:512], where="post", linewidth=width, label=f"first CU of XCD {xcd[3:]}")
    ax.set_xlabel("address in the list (KB)")
    ax.set_ylabel("latency (core clock cycles)")
    ax.set_xticks(np.arange(0, 65, 8))
    ax.set_title(f"{tier}: first 64 KB in address order")
    ax.grid(True, alpha=0.3)

    # A line belongs to the I/O die whose XCDs reach it faster.
    if tier == "Infinity Cache":
        first = prof[[f"xcd{x}" for x in range(4)]].mean(1) < prof[[f"xcd{x}" for x in range(4, 8)]].mean(1)
        print(f"{first.mean() * 100:.1f}% of the lines are nearer to XCDs 0-3")
        for x in range(8):
            own = first if x < 4 else ~first
            print(f"  first CU of XCD {x}: {prof[f'xcd{x}'][own].median():.0f} cycles to a line of its own I/O die, "
                  f"{prof[f'xcd{x}'][~own].median():.0f} to a line of the other")
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=9, title="bottom row")
fig.suptitle("Latency of one CU to every line, one CU at a time")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(RESULTS, "latency_profile.png"), dpi=150)
