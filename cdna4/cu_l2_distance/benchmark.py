#!/usr/bin/env python3
"""Run l2_pointer_chase over the memory tiers and reduce its raw latencies to
small CSVs in results/.

  sweep     latency against list size, to show where each cache ends
  tiers     latency of every CU to every tier
  distance  latency of every CU to every line of one list, as a CU x CU distance

All latencies are core clock ticks and still contain the timer overhead, which
is the tier called "timer". Every measurement is done with one CU chasing at a
time and with all of them chasing at once.
"""

import io
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
LINE, KB, MB, GB = 128, 1 << 10, 1 << 20, 1 << 30
CUS, XCDS, REPEATS = 256, 8, 5
SUMMARY = "tier,bytes,at_once,repeat,xcd,se,cu,p10,p25,median,p75,p90,mean,core_mhz\n"


def chase(bits, nbytes, warm, hops, at_once, workgroups, passes):
    """Returns rows[pass][workgroup], the visiting order and latency[pass][workgroup][hop]."""
    # The raw latencies are too big for a shared home and only needed until they are reduced.
    with tempfile.NamedTemporaryFile(dir="/tmp") as raw:
        args = [bits, nbytes, warm, hops, 1 - at_once, workgroups, passes, raw.name]
        out = subprocess.run([os.path.join(HERE, "l2_pointer_chase"), *map(str, args)],
                             check=True, stdout=subprocess.PIPE, text=True).stdout
        links = nbytes // LINE
        order = np.fromfile(raw.name, np.uint32, links)
        lat = np.fromfile(raw.name, np.uint16, offset=4 * links).reshape(passes, workgroups, hops)
    rows = np.genfromtxt(io.StringIO(out), delimiter=",", names=True, dtype=np.int64)
    return rows.reshape(passes, workgroups), order, lat


def summarize(f, tier, nbytes, at_once, rows, lat):
    """One row per repeat and CU."""
    for repeat, (r, l) in enumerate(zip(rows, lat)):
        q = np.percentile(l, [10, 25, 50, 75, 90], axis=1)
        mhz = 100 * r["core_ticks"] / r["real_ticks"]  # s_memrealtime counts at 100 MHz
        for i in range(len(r)):
            f.write(f"{tier},{nbytes},{at_once},{repeat},{r['xcd'][i]},{r['se'][i]},{r['cu'][i]},"
                    + ",".join(f"{v:.0f}" for v in q[:, i]) + f",{l[i].mean():.1f},{mhz[i]:.1f}\n")


def sweep():
    """One CU per XCD walks a ring of each size, one CU at a time. A ring larger
    than a cache never finds a line still in it, so the latency steps exactly
    where a cache ends. The untimed lap fills the caches. A ring larger than
    the Infinity Cache has nothing to fill, but the eight CUs must together
    read more than 256 MB per pass, or the next pass finds the timed lines of
    this one still in the Infinity Cache."""
    with open(os.path.join(RESULTS, "sweep.csv"), "w") as f:
        f.write(SUMMARY)
        for nbytes in sorted(s * (1 << e) // 4 for e in range(12, 35) for s in (4, 5, 6, 7))[:-3]:
            links = nbytes // LINE
            hops = min(links, 8192)
            warm = links if nbytes <= 256 * MB else min(links // XCDS - hops, 1 << 19)
            rows, _, lat = chase(0, nbytes, warm, hops, 0, XCDS, REPEATS)
            summarize(f, "sweep", nbytes, 0, rows, lat)


# tier: (cache-control bits, list bytes, untimed hops, timed hops, passes thrown away)
TIERS = {
    # No load: what the two clock reads cost.
    "timer": (8, 16 * KB, 0, 4096, 0),
    # Half the L1 of a CU, walked again and again.
    "L1": (0, 16 * KB, 128, 4096, 0),
    # Half the L2 of an XCD, one untimed lap and one timed.
    "L2": (0, 2 * MB, 16384, 16384, 0),
    # Half the Infinity Cache. A CU reads its own 1/256 of the list in a pass and
    # another one in the next, so the lines it reads are in no L2. The first
    # pass only fills the Infinity Cache.
    "Infinity Cache": (0, 128 * MB, 0, 4096, 1),
    # Eight times the Infinity Cache, read once per pass in the same way.
    "HBM": (0, 2 * GB, 0, 65536, 0),
}


def tiers():
    with open(os.path.join(RESULTS, "tiers.csv"), "w") as f:
        f.write(SUMMARY)
        for tier, (bits, nbytes, warm, hops, skip) in TIERS.items():
            for at_once in (0, 1):
                rows, _, lat = chase(bits, nbytes, warm, hops, at_once, CUS, skip + REPEATS)
                summarize(f, tier, nbytes, at_once, rows[skip:], lat[skip:])


def profile(rows, order, lat):
    """Mean latency[cu][line], with the CUs ordered by XCD, shader engine and CU number."""
    links, hops = len(order), lat.shape[2]
    cu = np.argsort(np.argsort(rows["xcd"] << 8 | rows["se"] << 4 | rows["cu"], axis=1), axis=1)
    line = order[(rows["start"][:, :, None] + np.arange(hops)) % links]
    cell = (cu[:, :, None] * links + line).ravel()
    return (np.bincount(cell, lat.ravel(), CUS * links) / np.bincount(cell, minlength=CUS * links)).reshape(CUS, links)


# tier: (list bytes, {at_once: (untimed hops, timed hops, passes, passes thrown away)})
DISTANCES = {
    # The whole L2. Every CU walks the ring twice and is timed on the second lap.
    "L2": (4 * MB, {0: (32768, 32768, 4, 0), 1: (32768, 32768, 4, 0)}),
    # Twice the L2, so a line has left the L2 before the same XCD reads it again.
    # One at a time, every CU walks the ring twice. All at once, CUs of one XCD
    # would follow each other through the ring and find each other's lines in
    # their L2, so instead each CU reads 1/256 of the ring per pass and all of
    # it in 256 passes. The first pass only fills the Infinity Cache.
    "Infinity Cache": (8 * MB, {0: (65536, 65536, 4, 0), 1: (0, 256, 4 * CUS + 1, 1)}),
}


def distance():
    for tier, (nbytes, modes) in DISTANCES.items():
        for at_once, (warm, hops, passes, skip) in modes.items():
            name = f"{tier.replace(' ', '_').lower()}_{'at_once' if at_once else 'solo'}"
            dist, prof = [], []
            for _ in range(REPEATS):
                rows, order, lat = chase(0, nbytes, warm, hops, at_once, CUS, passes)
                p = profile(rows[skip:], order, lat[skip:]).astype(np.float32)
                dist.append(np.stack([np.abs(p - a).mean(1) for a in p]))
                prof.append(p[::CUS // XCDS])
            ids = np.sort(rows[0], order=["xcd", "se", "cu"])[["xcd", "se", "cu"]]
            with open(os.path.join(RESULTS, f"distance_{name}.csv"), "w") as f:
                f.write("xcd_a,se_a,cu_a,xcd_b,se_b,cu_b," + ",".join(f"repeat{r}" for r in range(REPEATS)) + "\n")
                for a in range(CUS):
                    for b in range(CUS):
                        f.write(",".join(map(str, [*ids[a], *ids[b]] + [f"{d[a, b]:.2f}" for d in dist])) + "\n")
            # Latency to every line from the first CU of each XCD, averaged over the repeats.
            np.savetxt(os.path.join(RESULTS, f"profile_{name}.csv"), np.mean(prof, 0).T, fmt="%.1f", delimiter=",",
                       header=",".join(f"xcd{x}" for x in range(XCDS)), comments="")


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    for part in sys.argv[1:] or ["sweep", "tiers", "distance"]:
        {"sweep": sweep, "tiers": tiers, "distance": distance}[part]()
