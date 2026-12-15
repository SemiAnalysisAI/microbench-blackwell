#!/usr/bin/env python3
"""Plot clock ticks per MFMA against the number of interleaved independent chains.

Reads results/latency_fit.csv (written by fit.py). Instructions whose curves
coincide are drawn as one line. Wide accumulators have fewer chain counts.
"""

import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

curves = defaultdict(dict)  # (instr, fmt) -> chains -> (median, min, max)
with open(os.path.join(RESULTS, 'latency_fit.csv')) as f:
    for r in csv.DictReader(f):
        if r['data'] == 'const':
            curves[(r['instr'], r['fmt'])][int(r['chains'])] = tuple(
                float(r[f'ticks_per_mfma_{s}']) for s in ('median', 'min', 'max'))

# Instructions with the same ticks per MFMA at one and at two chains share a line.
groups = defaultdict(list)
for key, curve in curves.items():
    groups[(round(curve[1][0]), round(curve[2][0]))].append(key)

fig, ax = plt.subplots(figsize=(9, 8))
for shape, keys in sorted(groups.items(), reverse=True):
    chains = sorted({c for k in keys for c in curves[k]})
    having = {c: [curves[k][c] for k in keys if c in curves[k]] for c in chains}
    median = [statistics.median(m for m, _, _ in having[c]) for c in chains]
    low = [m - min(lo for _, lo, _ in having[c]) for m, c in zip(median, chains)]
    high = [max(hi for _, _, hi in having[c]) - m for m, c in zip(median, chains)]
    names = ', '.join(dict.fromkeys(i[7:] for i, _ in keys[:3]))
    more = f' and {len(keys) - 3} more' if len(keys) > 3 else ''
    ax.errorbar(chains, median, yerr=[low, high], marker='o', capsize=3, label=f'{names}{more}')
ax.set_yscale('log', base=2)
ticks = [8, 12, 16, 20, 32, 64]
ax.set_yticks(ticks, [str(t) for t in ticks])
ax.set_ylim(6, 90)
ax.set_xlabel('Independent accumulator chains interleaved in one wavefront')
ax.set_ylabel('Clock ticks (s_memtime) per MFMA')
ax.set_title('MI355X MFMA: ticks per instruction against interleaved chains,\n'
             'one wavefront on an idle GPU', fontsize=11)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1),
          title='Median; whiskers min to max over repeats and over the instructions sharing a line')
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'chains.png'), dpi=150)
