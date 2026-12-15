#!/usr/bin/env python3
"""Plot each instruction's saturated throughput, clock and power.

Reads results/throughput_summary.csv and takes, for each instruction, the
all-CU run with different operands in every lane at the wavefront and chain
count where it did best.
"""

import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

with open(os.path.join(RESULTS, 'throughput_summary.csv')) as f:
    rows = [r for r in csv.DictReader(f) if r['load'] == 'all' and r['data'] == 'rand']
shortest = min(float(r['seconds']) for r in rows)
best = {}  # (instr, fmt) -> row, in file order
for row in rows:
    key = (row['instr'], row['fmt'])
    if float(row['seconds']) == shortest and (
            key not in best or float(row['pct_of_peak_median']) > float(best[key]['pct_of_peak_median'])):
        best[key] = row
rows = list(best.values())[::-1]
labels = [r['instr'][2:] + (f" {r['fmt']}" if 'f8f6f4' in r['instr'] else '') + f"  ({r['peak_flops_per_clock_per_cu']})"
          for r in rows]

fig, axes = plt.subplots(1, 4, figsize=(19, 0.26 * len(rows) + 1.8), sharey=True)
panels = [('pct_of_peak', 1, '%.1f', 'FLOPs per clock per CU, % of theoretical peak for the format\n'
           '(peak FLOPs per clock per CU in parentheses)'),
          ('flops_per_s', 1e-15, '%.2f', 'Throughput, PFLOP/s\n(2 x M x N x K FLOPs per MFMA)'),
          ('clock_median_hz', 1e-9, '%.2f', 'Clock under load, GHz\n(median wavefront; dashed line is the 2.4 GHz peak clock)'),
          ('power_w', 1, '%.0f', 'Board power, W\n(amd-smi socket_power)')]
for ax, (name, scale, fmt, xlabel) in zip(axes, panels):
    median = [float(r[f'{name}_median']) * scale for r in rows]
    low = [m - float(r[f'{name}_min']) * scale for m, r in zip(median, rows)]
    high = [float(r[f'{name}_max']) * scale - m for m, r in zip(median, rows)]
    bars = ax.barh(labels, median, xerr=[low, high], capsize=2)
    ax.bar_label(bars, fmt=fmt, padding=4, fontsize=8, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    ax.set_xlim(0, max(median) * 1.18)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', alpha=0.3)
axes[0].axvline(100, color='black', linestyle='--', linewidth=1)
axes[2].axvline(2.4, color='black', linestyle='--', linewidth=1)
axes[0].set_ylim(-0.7, len(rows) - 0.3)
axes[0].tick_params(axis='y', labelsize=8)
fig.suptitle(f'MI355X MFMA at saturation, all 256 CUs loaded for {shortest:.0f} s, different operands in every lane '
             '(bars are medians, whiskers min to max of repeats)')
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(os.path.join(RESULTS, 'peak.png'), dpi=150)
