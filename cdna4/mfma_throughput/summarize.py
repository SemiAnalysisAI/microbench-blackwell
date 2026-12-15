#!/usr/bin/env python3
"""Reduce results/throughput.csv to one row per configuration.

A run's value is the median of the samples in its second half, after the clock
and power have settled. Each configuration then gets the median, minimum and
maximum of that value over its repeated runs.
"""

import csv
import os
import statistics
from collections import defaultdict

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
KEY = ['instr', 'fmt', 'data', 'load', 'waves', 'chains', 'seconds']
CONSTANT = ['flops_per_mfma', 'peak_flops_per_clock_per_cu', 'cus', 'simds',
            'waves_per_simd_min', 'waves_per_simd_max']
VALUES = ['flops_per_s', 'flops_per_clock_per_cu', 'pct_of_peak',
          'clock_min_hz', 'clock_median_hz', 'clock_max_hz', 'power_w', 'smi_clock_min_mhz', 'smi_clock_max_mhz']

runs = defaultdict(lambda: defaultdict(list))  # configuration -> repeat -> rows
with open(os.path.join(RESULTS, 'throughput.csv')) as f:
    for row in csv.DictReader(f):
        runs[tuple(row[k] for k in KEY)][row['repeat']].append(row)

with open(os.path.join(RESULTS, 'throughput_summary.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(KEY + CONSTANT + ['repeats'] + [f'{v}_{s}' for v in VALUES for s in ('median', 'min', 'max')])
    for key, repeats in runs.items():
        first = next(iter(repeats.values()))[0]
        out = list(key) + [first[c] for c in CONSTANT] + [len(repeats)]
        for v in VALUES:
            settled = [statistics.median(float(r[v]) for r in rows[len(rows) // 2:] if r[v] != '')
                       for rows in repeats.values()]
            out += [f'{x:.6g}' for x in (statistics.median(settled), min(settled), max(settled))]
        writer.writerow(out)
