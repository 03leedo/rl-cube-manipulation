"""Check pair identities and summarize only comparable successful carries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from experiments.carry_smooth.rollout import BASE_HASH, PARENT, cases


def read_run(directory):
    meta = json.loads((directory / 'model.json').read_text())
    split, count = meta['split'], meta['seeds']
    rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
    expected = list(cases(split, count))
    if len(rows) != len(expected) or any(
            any(row[k] != v for k, v in case.items()) for row, case in zip(rows, expected)):
        raise ValueError(f'Unmatched or incomplete cases in {directory}')
    return meta, rows


def summarize(pairs):
    common = [(a, b) for a, b in pairs if a['success'] and b['success'] and a['window'] and b['window']]
    def metric(key):
        if not common:
            return None
        x, y = zip(*[(a[key], b[key]) for a, b in common])
        return dict(parent=round(median(x), 4), candidate=round(median(y), 4),
                    median_change=round(median(b - a for a, b in zip(x, y)), 4),
                    lower=sum(b < a for a, b in zip(x, y)))
    def scores(rows):
        return dict(success=sum(r['success'] for r in rows), grasp=sum(r['grasp'] for r in rows),
                    single_close_success=sum(r['success'] and r['closes']==1 for r in rows),
                    measurable_success=sum(bool(r['window']) and r['success'] for r in rows))
    parent, candidate = zip(*pairs)
    return dict(n=len(pairs), parent=scores(parent), candidate=scores(candidate),
                lost=sum(a['success'] and not b['success'] for a,b in pairs),
                gained=sum(not a['success'] and b['success'] for a,b in pairs), paired=len(common),
                **{k:metric(k) for k in ('z_mm','command_z_mm','duration_s','height_min_mm','roll_deg')})


def compare(folder):
    meta, parent = read_run(folder / PARENT.parent.name)
    if meta['sha256'] != BASE_HASH:
        raise ValueError('Unexpected baseline')
    results = {}
    for candidate in sorted(folder.iterdir()):
        if not candidate.is_dir() or candidate.name == PARENT.parent.name:
            continue
        other, rows = read_run(candidate)
        if any(meta[k] != other[k] for k in ('split', 'seeds')):
            raise ValueError('Different evaluation splits')
        pairs = list(zip(parent, rows, strict=True))
        results[candidate.name] = dict(sha256=other['sha256'],
            **{p:summarize([(a,b) for a,b in pairs if a['profile']==p]) for p in ('delay','normal')})
    if not results:
        raise ValueError('No paired candidates')
    return dict(split=meta['split'], parent=BASE_HASH, results=results)


def rank(entry):
    """On dev prefer preserving successes in both profiles, then fewer vertical reversals."""
    groups = [entry[p] for p in ('delay', 'normal')]
    losses = [g['parent']['success'] - g['candidate']['success'] for g in groups]
    return (sum(max(0, v) for v in losses), sum(losses),
            groups[0]['z_mm']['median_change'] if groups[0]['z_mm'] else float('inf'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = compare(args.folder)
    for name, entry in data['results'].items():
        for profile in ['delay', 'normal']:
            row=entry[profile]
            print(name, profile, 'success', row['parent']['success'], row['candidate']['success'],
                  '/', row['n'], 'paired', row['paired'], 'z_mm', row['z_mm'])
    if data['split']=='dev':
        data['selected'] = min(data['results'], key=lambda key: rank(data['results'][key]))
        print('Selected for held-out evaluation', data['selected'])
    if args.out:
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(data, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
