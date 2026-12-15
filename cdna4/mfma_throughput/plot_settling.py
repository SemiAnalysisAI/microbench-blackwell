#!/usr/bin/env python3
"""Plot clock and board power against time within the longest runs.

Reads results/throughput.csv and draws every sample of the runs with the
largest --seconds, to show how long the clock and power take to settle.
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

with open(os.path.join(RESULTS, 'throughput.csv')) as f:
    rows = list(csv.DictReader(f))
longest = max(float(r['seconds']) for r in rows)
runs = defaultdict(list)  # (instruction, repeat) -> samples
for r in rows:
    if float(r['seconds']) == longest:
        runs[(r['instr'][2:] + (f" {r['fmt']}" if 'f8f6f4' in r['instr'] else ''), r['repeat'])].append(r)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
colors = {}
for (name, repeat), samples in runs.items():
    color = colors.setdefault(name, f'C{len(colors)}')
    t = [float(s['end_s']) for s in samples]
    top.plot(t, [float(s['clock_median_hz']) / 1e9 for s in samples], marker='.', color=color,
             label=name if repeat == '0' else None)
    bottom.plot(t, [float(s['power_w']) if s['power_w'] else float('nan') for s in samples], marker='.', color=color)
top.set_ylabel('Clock, GHz (median wavefront)')
bottom.set_ylabel('Board power, W (amd-smi)')
bottom.set_xlabel('Time since kernel start, s')
top.set_title(f'MI355X clock and power during {longest:.0f} s of MFMA load on all 256 CUs, one line per run')
top.grid(alpha=0.3)
bottom.grid(alpha=0.3)
top.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, 'settling.png'), dpi=150)
