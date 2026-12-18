"""Verify five SAC artifacts and their paired evaluations, then export 15/150 rows."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


CASES = (('official', 'normal', 0), ('aligned', 'aligned', 200), ('occlusion', 'obstruction', 200))
FIELDS = ('ever_grasped', 'lifted', 'carried', 'placed', 'success')
POLICIES = ('P1', 'P2', 'P3', 'P4', 'P5')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify(root):
    summaries, trials, initial, hashes = [], [], {}, {}
    for name in POLICIES:
        folder = root / name
        digest = sha256((folder / 'policy.zip').read_bytes()).hexdigest()
        manifest = read(folder / 'policy.single.json')
        train = manifest['training']
        selection = read(folder / 'selection.json')
        chosen = selection['scores'][selection['winner']]
        contract = manifest['contract']
        require(train['kind'] == 'sac' and train['candidate'] == name and train['gradient_updates'] > 0
                and (contract['observation_size'], contract['action_size']) == (27, 5)
                and chosen['sha256'] == manifest['sha256'] == digest and digest not in hashes.values(),
                f'{name} model or selection mismatch')
        hashes[name] = digest
        for label, scenario, start in CASES:
            path = folder / label
            summary = read(path / 'summary.json')
            seeds = list(range(start, start + 10))
            with (path / 'trials.csv').open(encoding='utf-8-sig', newline='') as f:
                data = list(csv.DictReader(f))
            require(summary['sha256'] == digest and summary['scenario'] == scenario
                    and summary['seeds'] == seeds == [int(row['seed']) for row in data]
                    and summary['trials'] == len(data), f'{path}: unmatched evaluation')
            for row in data:
                key = int(row['seed'])
                pose = tuple(float(row[k]) for k in ('initial_x_m', 'initial_y_m', 'initial_yaw_rad'))
                require(initial.setdefault(key, pose) == pose and row['near_start'] == 'False',
                        f'{path}: placements differ for seed {key}')
                require(all(row[k] in ('True', 'False') for k in FIELDS), f'{path}: invalid result')
                trials.append(dict(candidate=name, scenario=scenario, sha256=digest, **row))
            counts = {k: sum(r[k] == 'True' for r in data) for k in FIELDS}
            require(all(counts[k] == summary[k] for k in FIELDS), f'{path}: inconsistent trial counts')
            times = [float(r['elapsed_s']) for r in data if r['success'] == 'True']
            summaries.append(dict(candidate=name, scenario=scenario, trials=len(data), **counts,
                                  success_seconds=round(sum(times)/len(times), 3) if times else '',
                                  ik_rejected=sum(int(r['ik_reject_count']) for r in data),
                                  selected=selection['winner'], sac_updates=train['gradient_updates'],
                                  sha256=digest))
    return summaries, trials


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lab_diagnostics(root):
    """Keep the placement search separate from the held-out results."""
    rows = []
    for name in POLICIES:
        manifest = read(root/name/'policy.single.json')
        for prefix, keys in [('', 'ABC'), ('scan_', 'DEFGHIJK')]:
            for scenario in ('lab_reference', 'lab_pitch'):
                folder = root/name/(prefix+scenario)
                summary = read(folder/'summary.json')
                require(summary['sha256'] == manifest['sha256'] and summary['scenario'] == scenario,
                        f'{folder}: wrong model or scenario')
                with (folder/'trials.csv').open(encoding='utf-8-sig', newline='') as f:
                    data = list(csv.DictReader(f))
                require([r['placement'] for r in data] == list(keys)
                        and [int(r['seed']) for r in data] == summary['seeds']
                        and all(sum(r[k]=='True' for r in data) == summary[k] for k in FIELDS),
                        f'{folder}: check the lab diagnostics')
                for r in data:
                    rows.append(dict(candidate=name, scenario=scenario,
                                     pitch_rad=summary['simulation_pitch_rad'], placement=r['placement'],
                                     **{k:v for k,v in r.items() if k != 'placement'}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/five'))
    root = parser.parse_args().root
    summaries, trials = verify(root)
    write(root/'results.csv', summaries)
    write(root/'all_trials.csv', trials)
    if (root/'P1'/'lab_reference').is_dir():
        write(root/'lab_diagnostics.csv', lab_diagnostics(root))
    for name in POLICIES:
        scores = [r['success'] for r in summaries if r['candidate'] == name]
        print(name, 'normal, aligned, obstruction:', *scores, 'total', sum(scores), '/ 30')


if __name__ == '__main__':
    main()
