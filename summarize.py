"""Pool squared errors across independently simulated seed runs."""
import argparse
import csv
import collections
import math
from pathlib import Path


def summarize(folder, source='scores.csv', destination='summary.csv'):
    keys = ['feedback', 'noise', 'split', 'horizon_s', 'model', 'features']
    grouped = collections.defaultdict(list)
    with (folder / source).open() as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return
        for key in ('target_mode', 'dynamics'):
            if key in reader.fieldnames:
                keys.insert(-1, key)
        has_reference = 'reference_mse' in reader.fieldnames
        for row in reader:
            grouped[tuple(row[k] for k in keys)].append(row)

    with (folder / destination).open('w', newline='') as f:
        writer = csv.writer(f)
        extra_columns = ['pooled_skill', 'n'] if has_reference else []
        writer.writerow(keys + ['pooled_rmse'] + extra_columns)
        for key, rows in sorted(grouped.items()):
            n = sum(int(r['n']) for r in rows)
            mse = sum(float(r['mse']) * int(r['n']) for r in rows) / n
            extra_values = []
            if has_reference:
                reference = sum(float(r['reference_mse']) * int(r['n']) for r in rows) / n
                extra_values = [1 - mse / reference if reference > 0 else None, n]
            writer.writerow([*key, math.sqrt(mse), *extra_values])
    print(folder / destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    summarize(args.folder)
    if (args.folder / 'strata.csv').exists():
        summarize(args.folder, 'strata.csv', 'strata_summary.csv')


if __name__ == '__main__':
    main()
