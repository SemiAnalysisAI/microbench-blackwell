#!/usr/bin/env python3
"""Plot the dependent-chain latency of each instruction.

Reads results/latency_fit.csv (written by fit.py) and draws the one-chain rows.
"""

import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

with open(os.path.join(RESULTS, 'latency_fit.csv')) as f:
    rows = [r for r in csv.DictReader(f) if r['chains'] == '1' and r['data'] == 'const'][::-1]

labels = [r['instr'][2:] + (f" {r['fmt']}" if 'f8f6f4' in r['instr'] else '') for r in rows]
median = [float(r['ticks_per_mfma_median']) for r in rows]
low = [float(r['ticks_per_mfma_median']) - float(r['ticks_per_mfma_min']) for r in rows]
high = [float(r['ticks_per_mfma_max']) - float(r['ticks_per_mfma_median']) for r in rows]

fig, ax = plt.subplots(figsize=(9, 0.26 * len(rows) + 1.5))
bars = ax.barh(labels, median, xerr=[low, high], capsize=2)
ax.bar_label(bars, fmt='%.1f', padding=4, fontsize=8)
ax.set_xlim(0, max(median) * 1.12)
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xticks(range(0, int(max(median) * 1.12) + 1, 16))
ax.grid(axis='x', alpha=0.3)
ax.set_xlabel('Clock ticks (s_memtime) per MFMA in a dependent chain\n'
              '(slope over 120 to 960 MFMAs; bars are medians, whiskers min to max of repeats)')
ax.set_title('MI355X MFMA latency, one wavefront on an idle GPU')
ax.tick_params(axis='y', labelsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'latency.png'), dpi=150)
