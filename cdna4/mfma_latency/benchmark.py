#!/usr/bin/env python3
"""Measure MFMA latency for each instruction.

Each instruction is built once; the binary times every chain count and chain
length and prints one row per kernel launch, which is appended to the CSV.
"""

import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'mfma_throughput'))
import mfma  # noqa: E402

FIELDS = ['instr', 'fmt', 'data', 'chains', 'mfmas', 'repeat', 'ticks', 'result']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ops', default='.', help="regular expression over 'instruction format' (default: all)")
    p.add_argument('--data', choices=['zero', 'const', 'alt', 'rand'], default='const', help='operand values, see mfma.py')
    p.add_argument('-o', '--output', default='results/latency.csv')
    args = p.parse_args()

    os.chdir(HERE)
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    new = not os.path.exists(args.output)
    with open(args.output, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for o in mfma.select(args.ops):
            subprocess.run(['make', '-B', 'mfma_lat', *mfma.make_vars(o, args.data)], check=True, capture_output=True)
            out = subprocess.run(['./mfma_lat'], capture_output=True, text=True, check=True).stdout
            for row in csv.DictReader(out.splitlines(), fieldnames=FIELDS[3:]):
                # With every input element 1.0 each MFMA adds K to every accumulator
                # element, so the result proves that all of them ran.
                if args.data == 'const' and float(row['result']) != o['k'] * int(row['mfmas']):
                    sys.exit(f"{o['instr']} {o['fmt']}: result {row['result']} after {row['mfmas']} MFMAs")
                writer.writerow(dict(row, instr=o['instr'], fmt=o['fmt'], data=args.data))
            f.flush()
            print(f"{o['instr']} {o['fmt']} {args.data}", flush=True)


if __name__ == '__main__':
    main()
