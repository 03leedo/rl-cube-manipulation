"""Pair v1/v2 MuJoCo trials by policy, scenario, case and physical placement."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

POLICIES = ('P1', 'P2', 'P3', 'P4', 'P5')
EXPECTED = dict(normal=10, aligned=10, obstruction=10, lab=11, pitch=20, pitch_block=20, near_d=4)
METRICS = ('ever_grasped','lifted','carried','placed','success')
POSE = ('initial_x_m','initial_y_m','initial_yaw_rad','pitch_rad')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def model(folder):
    meta = read(folder/'policy.single.json')
    digest = sha256((folder/'policy.zip').read_bytes()).hexdigest()
    train = meta['training']
    require(digest == meta['sha256'] and train['candidate'] == folder.name and
            train['kind']=='sac' and train['gradient_updates']>0, f'{folder} model mismatch')
    return meta


def previous(src, meta):
    # The three reference conditions and the A-K cases were saved in v1.
    result = []
    for scenario,label in [('normal','official'), ('aligned','aligned'), ('obstruction','occlusion'),
                           ('lab','lab_pitch'), ('lab','scan_lab_pitch')]:
        summary = read(src/label/'summary.json')
        require(summary['sha256']==meta['sha256'], f'{src}/{label} wrong source')
        for row in rows(src/label/'trials.csv'):
            result.append(dict(**row, scenario=scenario, case=row.get('placement',row['seed']),
                               sha256=meta['sha256'],pitch_rad=summary.get('simulation_pitch_rad',
                               meta['contract']['sim_pitch_rad'])))
    return result


def index(trials, digest):
    data = {}
    for row in trials:
        key = row['scenario'], row['case']
        require(key not in data and key[0] in EXPECTED and row['sha256']==digest and
                row['near_start']=='False' and row['termination_reason']!='development_cutoff'
                and all(row[k] in ('True','False') for k in METRICS), f'bad row {key}')
        data[key] = row
    require(all(sum(k[0]==scenario for k in data)==n for scenario,n in EXPECTED.items()),
            'missing evaluation cases')
    return data


def compare(src, folder):
    old, new = model(src), model(folder)
    chosen = read(folder/'selection.json')
    winner = chosen['results'][chosen['winner']]
    require(new['training']['parent_sha256']==old['sha256'] and old['sha256']!=new['sha256']
            and new['contract']==old['contract'] and winner['sha256']==new['sha256'],
            f'{folder} wrong parent, contract or checkpoint')
    before = index(previous(src,old)+rows(folder/'before'/'trials.csv'),old['sha256'])
    after = index(rows(folder/'recheck'/'trials.csv')+rows(folder/'after'/'trials.csv'),new['sha256'])
    require(before.keys()==after.keys(), 'scenario/case mismatch')
    pairs, scores = [], []
    for key,b in before.items():
        a = after[key]
        require(b['seed']==a['seed'] and all(abs(float(b[k])-float(a[k]))<1e-12 for k in POSE),
                f'{key} placement or pitch mismatch')
        record = dict(candidate=folder.name, scenario=key[0], case=key[1],seed=a['seed'],
                      **{k:a[k] for k in POSE})
        for version, r in [('v1',b),('v2',a)]:
            for k in (*METRICS,'termination_reason','elapsed_s','ik_reject_count','sha256'):
                record[version+'_'+k] = r[k]
        pairs.append(record)
    for scenario, n in EXPECTED.items():
        group = [p for p in pairs if p['scenario']==scenario]
        score = dict(candidate=folder.name,scenario=scenario,total=n)
        for version in ('v1','v2'):
            for k in METRICS:
                col = version+'_'+k
                score[col] = sum(p[col]=='True' for p in group)
        score['gained'] = sum(p['v1_success']=='False' and p['v2_success']=='True' for p in group)
        score['lost'] = sum(p['v1_success']=='True' and p['v2_success']=='False' for p in group)
        scores.append(score)
    return pairs, scores


def report(src, root):
    pairs, summary = [], []
    for name in POLICIES:
        paired,scores = compare(src/name,root/name)
        pairs.extend(paired)
        summary.extend(scores)
        print(name,' '.join(f"{r['scenario']} {r['v1_success']}->{r['v2_success']}/{r['total']}"
                            for r in scores))
    write(root/'comparison.csv',summary)
    write(root/'paired_trials.csv',pairs)
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/five'))
    p.add_argument('--root',type=Path,default=Path('runs/five_v2'))
    args=p.parse_args()
    report(args.source,args.root)
