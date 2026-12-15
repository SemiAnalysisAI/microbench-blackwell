#!/usr/bin/env python3
"""Plot the measured clock and board power against how the GPU is loaded.

Reads results/throughput_summary.csv and draws, for the instructions that were
run on part of the GPU or with other operand data, every load and every kind
of operand data at the wavefront and chain count of those runs.
"""

import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
LOAD = {'1cu': '1 CU', '1xcd': '1 XCD (32 CUs)', 'all': '8 XCDs (256 CUs)'}
DATA = {'zero': 'all operands zero', 'const': 'all operands 1.0', 'alt': 'operands change per instruction',
        'rand': 'operands differ in every lane'}

with open(os.path.join(RESULTS, 'throughput_summary.csv')) as f:
    rows = list(csv.DictReader(f))
partial = [r for r in rows if r['load'] != 'all' or r['data'] != 'rand']
same = ['waves', 'chains', 'seconds']
rows = [r for r in rows if any(r['instr'] == p['instr'] and r['fmt'] == p['fmt'] for p in partial)
        and [r[k] for k in same] == [partial[0][k] for k in same]]
order = list(dict.fromkeys(r['instr'] for r in rows))
rows.sort(key=lambda r: (order.index(r['instr']), list(LOAD).index(r['load']), list(DATA).index(r['data'])))
rows = rows[::-1]
labels = [r['instr'][2:] + (f" {r['fmt']}" if 'f8f6f4' in r['instr'] else '') + f", {LOAD[r['load']]}, {DATA[r['data']]}"
          for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * len(rows) + 1.8), sharey=True)
panels = [('clock_median_hz', 1e-9, '%.2f', 'Clock under load, GHz (s_memtime ticks per s_memrealtime second,\n'
           'median wavefront; dashed line is the 2.4 GHz peak clock)'),
          ('power_w', 1, '%.0f', 'Board power, W (amd-smi socket_power)')]
for ax, (name, scale, fmt, xlabel) in zip(axes, panels):
    median = [float(r[f'{name}_median']) * scale for r in rows]
    low = [m - float(r[f'{name}_min']) * scale for m, r in zip(median, rows)]
    high = [float(r[f'{name}_max']) * scale - m for m, r in zip(median, rows)]
    bars = ax.barh(labels, median, xerr=[low, high], capsize=2)
    ax.bar_label(bars, fmt=fmt, padding=4, fontsize=8, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    ax.set_xlim(0, max(median) * 1.18)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', alpha=0.3)
axes[0].axvline(2.4, color='black', linestyle='--', linewidth=1)
axes[0].set_ylim(-0.7, len(rows) - 0.3)
axes[0].tick_params(axis='y', labelsize=8)
fig.suptitle(f"MI355X clock and power under sustained MFMA load, {partial[0]['waves']} wavefronts per CU "
             '(median, min to max of repeats)')
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'clock_power.png'), dpi=150)
