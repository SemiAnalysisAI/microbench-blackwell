#!/usr/bin/env python3
"""Plot throughput, clock and power against wavefronts per CU.

Reads results/throughput_summary.csv (all CUs loaded, different operands in
every lane) and draws one column of panels for each instruction that was swept
over wavefront counts, with one line per accumulator chain count.
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

sweeps = defaultdict(lambda: defaultdict(list))  # (instr, fmt) -> chains -> rows
with open(os.path.join(RESULTS, 'throughput_summary.csv')) as f:
    rows = [r for r in csv.DictReader(f) if r['load'] == 'all' and r['data'] == 'rand']
shortest = min(float(r['seconds']) for r in rows)
for row in rows:
    if float(row['seconds']) == shortest:
        sweeps[(row['instr'], row['fmt'])][int(row['chains'])].append(row)
sweeps = {k: v for k, v in sweeps.items() if max(len(rows) for rows in v.values()) > 2}

panels = [('flops_per_clock_per_cu', 1, 'FLOPs per clock per CU'),
          ('clock_median_hz', 1e-9, 'Clock under load, GHz'),
          ('power_w', 1, 'Board power, W')]
fig, axes = plt.subplots(len(panels), len(sweeps), figsize=(4.2 * len(sweeps), 10), squeeze=False, sharex=True)
for i, ((instr, fmt), by_chains) in enumerate(sweeps.items()):
    column = axes[:, i]
    for ax, (name, scale, ylabel) in zip(column, panels):
        for chains, rows in sorted(by_chains.items()):
            rows.sort(key=lambda r: int(r['waves']))
            waves = [int(r['waves']) for r in rows]
            median = [float(r[f'{name}_median']) * scale for r in rows]
            low = [m - float(r[f'{name}_min']) * scale for m, r in zip(median, rows)]
            high = [float(r[f'{name}_max']) * scale - m for m, r in zip(median, rows)]
            ax.errorbar(waves, median, yerr=[low, high], marker='o', capsize=3,
                        label=f"{chains} chain{'s' if chains > 1 else ''} per wavefront")
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8], ['1', '2', '4', '8'])
        ax.set_ylim(0, None)
        ax.grid(alpha=0.3)
        if ax is column[0]:
            peak = float(rows[0]['peak_flops_per_clock_per_cu'])
            ax.axhline(peak, color='black', linestyle='--', linewidth=1, label=f'theoretical peak ({peak:.0f})')
            ax.set_ylim(0, peak * 1.1)
            ax.set_title(instr[2:] + (f' {fmt}' if 'f8f6f4' in instr else ''), fontsize=10)
            ax.legend(fontsize=8, loc='center right')
        if i == 0:
            ax.set_ylabel(ylabel)
    column[1].axhline(2.4, color='black', linestyle='--', linewidth=1)
    column[1].set_ylim(0, 2.6)
    column[-1].set_xlabel('Wavefronts per CU (4 SIMDs)')
fig.suptitle(f'MI355X MFMA against wavefronts per CU, all 256 CUs loaded for {shortest:.0f} s, '
             'different operands in every lane (median, min to max of repeats)')
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'scaling.png'), dpi=150)
