#!/usr/bin/env python3
"""Reduce results/latency.csv to clock ticks per MFMA for each instruction and chain count.

Ticks grow linearly with the number of MFMAs between the two counter reads. The
slope of a least-squares line through the nonzero lengths is the ticks per
MFMA. Its intercept is the cost of reading the counter, which the zero-MFMA rows
measure directly. Each repeat is fitted on its own, and the median, minimum and
maximum slope are reported. Anything else that happens on the GPU can only add
ticks, so the slope through the fewest ticks seen at each length is reported
too, as the floor.
"""

import csv
import os
import statistics
from collections import defaultdict

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def line(xs, ys):
    """Least-squares slope, intercept and R^2."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_res = sum((y - slope * x - intercept) ** 2 for x, y in zip(xs, ys))
    return slope, intercept, 1 - ss_res / sum((y - my) ** 2 for y in ys)


points = defaultdict(lambda: defaultdict(dict))  # configuration -> repeat -> {mfmas: ticks}
with open(os.path.join(RESULTS, 'latency.csv')) as f:
    for row in csv.DictReader(f):
        key = (row['instr'], row['fmt'], row['data'], int(row['chains']))
        points[key][row['repeat']][int(row['mfmas'])] = int(row['ticks'])

with open(os.path.join(RESULTS, 'latency_fit.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['instr', 'fmt', 'data', 'chains', 'repeats',
                     'ticks_per_mfma_median', 'ticks_per_mfma_min', 'ticks_per_mfma_max', 'ticks_per_mfma_floor',
                     'intercept_ticks_median', 'empty_interval_ticks_median', 'r2_min'])
    for key, repeats in points.items():
        fits = [line(*zip(*((m, t) for m, t in p.items() if m))) for p in repeats.values()]
        slopes = [s for s, _, _ in fits]
        lengths = sorted(m for m in next(iter(repeats.values())) if m)
        floor = line(lengths, [min(p[m] for p in repeats.values()) for m in lengths])[0]
        writer.writerow([*key, len(fits),
                         f'{statistics.median(slopes):.3f}', f'{min(slopes):.3f}', f'{max(slopes):.3f}', f'{floor:.3f}',
                         f'{statistics.median(i for _, i, _ in fits):.0f}',
                         f'{statistics.median(p[0] for p in repeats.values()):.0f}',
                         f'{min(r for _, _, r in fits):.6f}'])
