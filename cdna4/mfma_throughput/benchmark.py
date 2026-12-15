#!/usr/bin/env python3
"""Sweep MFMA throughput over instructions, wavefronts per CU and accumulator chains.

Each configuration is built once and run --repeats times. Every run appends one
CSV row per sample interval, so the clock and power can be seen settling.
amd-smi is polled while the kernel runs for board power and its own reading of
the clock.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

import mfma

# name: (workgroups, XCD mask). Workgroups are dealt to the 8 XCDs in turn, so
# one XCD is loaded by launching all 256 and letting the other 7 XCDs' exit.
LOADS = {'1cu': (1, 0xff), '1xcd': (256, 0x01), 'all': (256, 0xff)}

FIELDS = ['instr', 'fmt', 'data', 'load', 'waves', 'chains', 'seconds', 'repeat',
          'sample', 'end_s', 'mfma_per_s', 'mfma_per_tick',
          'clock_min_hz', 'clock_median_hz', 'clock_max_hz',
          'cus', 'simds', 'waves_per_simd_min', 'waves_per_simd_max', 'host_s', 'launch_unix_s',
          'wave0_mfmas', 'wave0_result',
          'flops_per_mfma', 'peak_flops_per_clock_per_cu',
          'flops_per_s', 'flops_per_clock_per_cu', 'pct_of_peak',
          'power_w', 'smi_clock_min_mhz', 'smi_clock_max_mhz']


def poll_smi(stop, readings):
    """Append (unix time, board watts, slowest XCD MHz, fastest XCD MHz) until stopped."""
    while not stop.wait(0.1):
        out = subprocess.run(['amd-smi', 'metric', '--power', '--clock', '--json'],
                             capture_output=True, text=True).stdout
        gpu = json.loads(out)['gpu_data'][0]
        clocks = [v['clk']['value'] for k, v in gpu['clock'].items() if k.startswith('gfx_')]
        readings.append((time.time(), gpu['power']['socket_power']['value'], min(clocks), max(clocks)))


def run(args, o, waves, chains, repeat, writer):
    groups, xcd_mask = LOADS[args.load]
    readings, stop = [], threading.Event()
    poller = threading.Thread(target=poll_smi, args=(stop, readings))
    poller.start()
    try:
        # The timeout frees the GPU if a launch never completes.
        out = subprocess.run(['./mfma_tput', str(groups), str(waves), hex(xcd_mask), str(args.seconds)],
                             capture_output=True, text=True, check=True, timeout=args.seconds + 60).stdout
    finally:
        stop.set()
        poller.join()

    start_s = 0.0
    for row in csv.DictReader(out.splitlines()):
        # With every operand element 1.0 each MFMA adds K to every accumulator
        # element, and the sum is exact while it is below 2^24. A run that
        # short (--seconds 0.0005) proves that the MFMAs counted are the MFMAs
        # that ran.
        mfmas = float(row['wave0_mfmas'])
        if args.data == 'const' and o['k'] * mfmas < 2 ** 24 and float(row['wave0_result']) != o['k'] * mfmas:
            sys.exit(f"{o['instr']} {o['fmt']}: result {row['wave0_result']} after {mfmas:.0f} MFMAs")
        # amd-smi readings taken during this sample interval
        t0, t1 = (float(row['launch_unix_s']) + s for s in (start_s, float(row['end_s'])))
        during = [r for r in readings if t0 <= r[0] < t1]
        start_s = float(row['end_s'])

        flops_per_clock_per_cu = float(row['mfma_per_tick']) * o['flops'] / int(row['cus'])
        row.update(
            instr=o['instr'], fmt=o['fmt'], data=args.data, load=args.load, waves=waves, chains=chains,
            seconds=args.seconds, repeat=repeat,
            flops_per_mfma=o['flops'], peak_flops_per_clock_per_cu=o['peak'],
            flops_per_s=f"{float(row['mfma_per_s']) * o['flops']:.6e}",
            flops_per_clock_per_cu=f'{flops_per_clock_per_cu:.2f}',
            pct_of_peak=f"{100 * flops_per_clock_per_cu / o['peak']:.3f}",
            power_w=f'{sum(r[1] for r in during) / len(during):.1f}' if during else '',
            smi_clock_min_mhz=min(r[2] for r in during) if during else '',
            smi_clock_max_mhz=max(r[3] for r in during) if during else '')
        writer.writerow(row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ops', default=r'_(16x16x32|32x32x16)_b?f16',
                   help="regular expression over 'instruction format' (default: the CDNA 4 FP16 and BF16 pair)")
    p.add_argument('--waves', type=int, nargs='+', default=[8], help='wavefronts per CU')
    p.add_argument('--chains', type=int, nargs='+', default=[2], help='independent accumulators per wavefront')
    p.add_argument('--load', choices=LOADS, default='all')
    p.add_argument('--data', choices=['zero', 'const', 'alt', 'rand'], default='rand', help='operand values, see mfma.py')
    p.add_argument('--seconds', type=float, default=10, help='length of each run')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('-o', '--output', default='results/throughput.csv')
    args = p.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    new = not os.path.exists(args.output)
    with open(args.output, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for o in mfma.select(args.ops):
            for chains in args.chains:
                # More than 64 accumulator registers and the compiler spills some
                # to memory inside the loop.
                if chains * o['c_len'] > 64:
                    continue
                subprocess.run(['make', '-B', 'mfma_tput', f'CHAINS={chains}', *mfma.make_vars(o, args.data)],
                               check=True, capture_output=True)
                for waves in args.waves:
                    for repeat in range(args.repeats):
                        last = run(args, o, waves, chains, repeat, writer)
                        f.flush()
                        print(f"{o['instr']} {o['fmt']} {args.data} {args.load} waves={waves} chains={chains}: "
                              f"{last['pct_of_peak']}% of peak, {float(last['clock_median_hz']) / 1e9:.3f} GHz, "
                              f"{last['power_w']} W", flush=True)


if __name__ == '__main__':
    main()
