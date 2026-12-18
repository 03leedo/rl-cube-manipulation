"""Audit paired test measurements and plot representative simulated heights."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.carry_smooth.compare import compare, read_run
from experiments.carry_smooth.rollout import PARENT, excess


def signal(folder, row):
    path = folder / f"{row['profile']}_{row['seed']}.npz"
    with np.load(path) as data:
        window = slice(*row['window'])
        z = data['xyz'][window, 2] * 1000.
        held = data['held'][window]
    if not np.isclose(excess(z), row['z_mm'], atol=1e-7, rtol=0):
        raise ValueError(f'Trace and reported Z disagree: {path}')
    return z, np.flatnonzero(~held).tolist()


def audit(folder):
    report = compare(folder)
    if report['split'] != 'test' or len(report['results']) != 1:
        raise ValueError('Expected paired held-out validation with one candidate')
    candidate, = report['results']
    paths = [folder / name for name in (PARENT.parent.name, candidate)]
    rows = [read_run(p)[1] for p in paths]
    records = []
    for a, b in zip(*rows, strict=True):
        if not (a['success'] and b['success'] and a['window'] and b['window']):
            continue
        old, old_missing = signal(paths[0], a)
        new, new_missing = signal(paths[1], b)
        records.append(dict(profile=a['profile'], seed=a['seed'], calibration=a['calibration'],
                            parent_mm=old.tolist(), candidate_mm=new.tolist(),
                            parent_missing=old_missing, candidate_missing=new_missing))
    return records


def change(row):
    return excess(row['candidate_mm']) - excess(row['parent_mm'])


def draw(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'carry',
                                'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    for ax, name, title in zip(axes, ('delay', 'normal'), ('Delayed + occluded', 'Nominal')):
        group = [r for r in records if r['profile'] == name]
        strict = [r for r in group if not (r['parent_missing'] or r['candidate_missing'])]
        print(name, 'continuous grasp signal', len(strict), '/', len(group),
              'lower', sum(change(r) < 0 for r in strict),
              'median change (mm)', round(median(map(change, strict)), 4))
        center = median(map(change, group))
        row = min(group, key=lambda r: abs(change(r) - center))
        for key, label, color in [('parent_mm', 'Final', '#63647f'),
                                  ('candidate_mm', 'Candidate', '#007b70')]:
            z = row[key]
            ax.plot(np.arange(len(z)) * .05, z, lw=2.2, color=color,
                    label=f'{label}  /  {excess(z):.1f} mm excess')
        ax.set_title(f"{title}   ·   {row['calibration']}   ·   {row['seed']}", loc='left', fontsize=11)
        ax.set(xlabel='Time since 20% progress (s)', ylabel='Grasp center height (mm)')
        ax.grid(axis='y', color='#e5e9ec')
        ax.legend(loc='upper left', fontsize=9, frameon=False)
        ax.set_ylim(top=ax.get_ylim()[1] + np.ptp(ax.get_ylim()) * .4)
    fig.suptitle('Simulated carries  /  closest to the median paired change in each profile',
                 fontsize=13, weight='bold')
    fig.savefig(output, metadata={'Date': None})
    plt.close(fig)
    if output.suffix == '.svg':
        lines = output.read_text(encoding='utf-8').splitlines()
        output.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    records = audit(args.folder)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'windows.jsonl').open('x') as stream:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=stream)
    draw(records, args.out / 'transport.svg')
