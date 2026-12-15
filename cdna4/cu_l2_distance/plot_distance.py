#!/usr/bin/env python3
"""Draw every results/distance_*.csv as a CU x CU heatmap and print how far apart
CUs are inside an XCD, between XCDs on one I/O die and across the two I/O dies."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CUS, XCDS = 256, 8
PER_XCD = CUS // XCDS
TIERS = {
    "l2": "4 MB list in the L2 of each XCD\n(blocks off the diagonal compare two caches, not a path between two XCDs)",
    "infinity_cache": "8 MB list in the Infinity Cache, which all XCDs share",
}
MODES = {"solo": "one CU at a time", "at_once": "all CUs at once"}

for tier, title in TIERS.items():
    for mode, how in MODES.items():
        path = os.path.join(RESULTS, f"distance_{tier}_{mode}.csv")
        df = pd.read_csv(path)
        repeats = df.filter(like="repeat").to_numpy().reshape(CUS, CUS, -1)
        dist = np.median(repeats, axis=2)

        fig, ax = plt.subplots(figsize=(11, 9.5))
        im = ax.imshow(dist, interpolation="nearest")
        for x in range(1, XCDS):
            # The thick line separates XCDs 0-3 from 4-7, the two I/O dies.
            width = 3 if x == XCDS // 2 else 0.7
            ax.axhline(x * PER_XCD - 0.5, color="white", linewidth=width)
            ax.axvline(x * PER_XCD - 0.5, color="white", linewidth=width)
        centers = np.arange(XCDS) * PER_XCD + PER_XCD / 2 - 0.5
        ax.set_xticks(centers, [f"XCD {x}" for x in range(XCDS)])
        ax.set_yticks(centers, [f"XCD {x}" for x in range(XCDS)])
        ax.set_xlabel("CU, ordered by XCD, then shader engine, then CU number")
        ax.set_ylabel("CU")
        ax.set_title(f"CU to CU distance, {how}: {title}", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="mean |latency difference| per line (core clock cycles)")
        fig.tight_layout()
        fig.savefig(path.replace(".csv", ".png"), dpi=150)
        plt.close(fig)

        a, b = df.iloc[:, 0:3].to_numpy(), df.iloc[:, 3:6].to_numpy()
        same_xcd = a[:, 0] == b[:, 0]
        same_pair = same_xcd & (a[:, 1] // 2 == b[:, 1] // 2)  # shader engines 0-1 and 2-3 each sit at one half of the L2
        same_se = same_xcd & (a[:, 1] == b[:, 1])
        same_iod = a[:, 0] // (XCDS // 2) == b[:, 0] // (XCDS // 2)
        print(f"{tier} {mode}")
        for label, pairs in [("same shader engine", same_se & (a[:, 2] != b[:, 2])),
                             ("same XCD, shader engines 0-1 or 2-3", same_pair & ~same_se),
                             ("same XCD, other shader engine pair", same_xcd & ~same_pair),
                             ("same I/O die, other XCD", same_iod & ~same_xcd), ("other I/O die", ~same_iod)]:
            d = dist.ravel()[pairs]
            means = repeats.reshape(CUS * CUS, -1)[pairs].mean(0)
            print(f"  {label:36s} median {np.median(d):6.1f}  p90 {np.percentile(d, 90):6.1f}  "
                  f"mean of each repeat {means.min():.1f} to {means.max():.1f}")
        blocks = dist.reshape(XCDS, PER_XCD, XCDS, PER_XCD).mean((1, 3))
        print("  mean distance between XCDs:\n" + "\n".join("   " + " ".join(f"{v:6.1f}" for v in row) for row in blocks))
