"""G15 단일 정책 5개 비교. 명령을 표시하고 오프라인 로그를 읽으며 ROS를 호출하지 않는다."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
from statistics import mean
import tempfile
import zipfile


POLICIES = ('P1', 'P2', 'P3', 'P4', 'P5')
SKILLS = ('approach', 'grasp', 'lift', 'carry', 'place', 'retreat', 'hold', 'full')
LABELS = ('pick', 'lift', 'carry', 'place', 'hold')
PLAN = ('trial_id', 'policy', 'placement', 'x_mm', 'y_mm', 'yaw_deg', 'repeat', 'model_sha256')
RUN = ('trial_id', 'run_index', 'run_id')
REVIEWS = (*RUN, *LABELS, 'note')
SEGMENTS = ('policy', 'trial_id', 'skill', 'start_step', 'end_step', 'control_jsonl',
            'run_index', 'run_id', 'model_sha256', 'note')
DEFAULTS = {'A': (300, 0, 0), 'B': (285, -30, 20), 'C': (315, 30, -20)}
PRESETS = {**DEFAULTS, 'D': (280, 40, 0)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.DictWriter(f, columns, extrasaction='ignore')
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def model_path(args, policy):
    path = args.models / policy / 'policy.zip'
    manifest = json.loads(path.with_suffix('.single.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not isinstance(manifest, dict) or digest != manifest.get('sha256'):
        raise ValueError(f'{policy} 모델과 policy.single.json 해시가 다릅니다.')
    return path, digest


def placement(value):
    parts = value.split(':')
    name = parts[0]
    if not re.fullmatch('[A-Za-z0-9_]{1,16}', name):
        raise ValueError('배치 이름은 영문·숫자·밑줄 1~16자입니다.')
    if len(parts) == 1 and name in PRESETS:
        return name, PRESETS[name]
    if len(parts) != 4:
        raise ValueError('A B C D 또는 이름:X_mm:Y_mm:yaw_deg 형식이 필요합니다.')
    x, y, yaw = map(float, parts[1:])
    if not (270 <= x <= 330 and -60 <= y <= 60 and -180 <= yaw <= 180):
        raise ValueError('시작 배치 범위 밖입니다.')
    return name, (x, y, yaw)


def plan(args):
    points = dict(placement(p) for p in args.placements)
    if len({p.lower() for p in points}) != len(args.placements) or args.repeats < 1:
        raise ValueError('서로 다른 배치 이름과 1 이상의 반복 수를 지정하세요.')
    policies = getattr(args, 'policies', POLICIES)
    if len(set(policies)) != len(policies):
        raise ValueError('같은 정책은 한 번만 지정하세요. 반복 횟수는 --repeats로 지정합니다.')
    hashes = {p: model_path(args, p)[1] for p in policies}
    if len(set(hashes.values())) != len(hashes):
        print('주의: 같은 파일 해시를 가진 후보가 있습니다.')
    entries = []
    for rep in range(1, args.repeats + 1):
        for j, (name, (x, y, yaw)) in enumerate(points.items()):
            k = (rep - 1 + j) % len(policies)
            for p in policies[k:] + policies[:k]:
                entries.append(dict(trial_id=f'{name}-{p}-r{rep:02d}', policy=p, placement=name,
                                    x_mm=x, y_mm=y, yaw_deg=yaw, repeat=rep, model_sha256=hashes[p]))
    args.lab.mkdir(parents=True, exist_ok=False)
    write_csv(args.lab / 'plan.csv', PLAN, entries)
    write_csv(args.lab / 'reviews.csv', REVIEWS, [])
    write_csv(args.lab / 'segments.csv', SEGMENTS, [])
    print(f'{len(entries)}회 계획 저장 → {args.lab / "plan.csv"}')


def load_plan(lab):
    entries = read_csv(lab / 'plan.csv')
    seen = set()
    for entry in entries:
        name = entry['trial_id']
        if (not re.fullmatch(r'[A-Za-z0-9_]+-P[1-5]-r[0-9]+', name) or name in seen
                or entry['policy'] not in POLICIES or name.split('-')[1] != entry['policy']
                or not re.fullmatch('[0-9a-f]{64}', entry['model_sha256'])):
            raise ValueError('plan.csv의 회차 ID, 정책 또는 모델 해시를 확인하세요.')
        seen.add(name)
    return entries


def next_command(args):
    root = args.lab if args.real else args.lab / 'dry'
    entries = load_plan(args.lab)
    if args.trial:
        entries = [e for e in entries if e['trial_id'] == args.trial]
        if not entries:
            raise ValueError('plan.csv에 없는 회차입니다.')
    for entry in entries:
        folder = root / entry['trial_id']
        if not (folder / 'control.jsonl').exists():
            break
    else:
        print('해당 회차에 모두 기록 파일이 있습니다. report로 미시작·중단 여부를 확인하세요.')
        return
    path, digest = model_path(args, entry['policy'])
    if digest != entry['model_sha256']:
        raise ValueError('계획 생성 후 모델이 바뀌었습니다. 다른 세션을 만드세요.')
    cmd = ['python3', '-m', 'robot.control', '--mode', 'policy', '--single-policy',
           '--config', str(args.config), '--ready-pose', str(args.ready_pose), '--model', str(path)]
    print('{trial_id}  X {x_mm} mm  Y {y_mm} mm  yaw {yaw_deg}°'.format(**entry))
    print('아래 명령은 표시만 합니다. 다른 실행기를 종료하고 한 회차씩 진행하세요.')
    print('① 사전 점검 (동작 없음)')
    print(shlex.join(cmd + ['--check-start']))
    print('② 실물 기록 대기 (시작 요청 시 팔이 움직임)' if args.real else '② 무구동 기록 대기')
    print(shlex.join(cmd + ['--real' if args.real else '--dry-run', '--record', str(folder)]))
    print('③ 별도 터미널에서 관측 확인 후에만 /g15/start, 종료 시 /g15/stop. docs/lab_five.md 참조.')


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def vector(x, n):
    return isinstance(x, list) and len(x) == n and all(map(number, x))


def events(path):
    with path.open('rb') as f:
        for line in f:
            try:
                event = json.loads(line)
                if isinstance(event, dict) and isinstance(event.get('event'), str):
                    yield event
                    continue
            except (ValueError, UnicodeError):
                pass
            yield {'event': 'corrupt'}


def runs(path):
    """A control process can be started multiple times. Never merge trials."""
    group = []
    for event in events(path):
        if event['event'] == 'started':
            if group:
                yield group
            group = [event]
        elif group:
            if event['event'] == 'corrupt' or event.get('run_id') == group[0].get('run_id'):
                group.append(event)
                if event['event'] == 'finished':
                    yield group
                    group = []
    if group:
        yield group


def key(row):
    return row['trial_id'], int(row['run_index']), row.get('run_id')


def status(entry, group, real):
    if not group:
        return 'not_started'
    start = group[0]
    if (start.get('mode') != 'policy' or start.get('real') is not real or start.get('single_policy') is not True
            or start.get('model_sha256') != entry['model_sha256']
            or not re.fullmatch('[a-f0-9]{32}', str(start.get('run_id', '')))):
        return 'mismatch'
    if any(r['event'] == 'corrupt' for r in group):
        return 'corrupt'
    if group[-1]['event'] != 'finished':
        return 'interrupted'
    return 'finished'


def ticks(group):
    """Join policy ticks with publications and later feedback, never equating them with success."""
    samples, steps, pubs, acks = {}, {}, {}, {}
    for r in group:
        i, kind = r.get('step_index'), r['event']
        if kind == 'ik_feedback' and r.get('ok') is True and type(r.get('stamp_ns')) is int:
            acks[r['stamp_ns']] = r.get('fk_stamp_ns')
        if type(i) is not int or i < 0:
            continue
        if kind == 'policy_sample':
            samples[i] = r
        elif kind == 'step':
            steps[i] = r
        elif kind == 'published' and type(r.get('stamp_ns')) is int:
            pubs.setdefault(i, []).append(r['stamp_ns'])
    later = -1
    rows = []
    for i in sorted(steps.keys() | samples.keys(), reverse=True):
        sample = samples.get(i, {})
        step = steps.get(i, sample)
        centre, cube, q = sample.get('centre'), sample.get('cube_xy'), sample.get('q')
        visible, age = step.get('cube_visible'), step.get('cube_age_s')
        elapsed = step.get('elapsed_s')
        action = step.get('action')
        hand = [round(v * 1000, 2) for v in centre] if vector(centre, 3) else [''] * 3
        xy = [round(v * 1000, 2) for v in cube] if visible is True and vector(cube, 2) else ['', '']
        stamps = pubs.get(i, [])
        ack = [acks[s] for s in stamps if s in acks]
        observed = any(type(s) is int and later > s for s in ack)
        rows.append(dict(step_index=i, elapsed_s=round(elapsed, 4) if number(elapsed) else '',
                         cube_visible=int(visible) if isinstance(visible, bool) else '',
                         cube_age_s=round(age, 4) if number(age) else '',
                         cube_x_mm=xy[0], cube_y_mm=xy[1], hand_x_mm=hand[0], hand_y_mm=hand[1],
                         hand_z_mm=hand[2], gripper_rad=round(q[5], 4) if vector(q, 6) else '',
                         action_grip=round(action[4], 4) if vector(action, 5) else '',
                         published=len(stamps), ack_count=len(ack), later_fk=int(observed),
                         has_sample=int(bool(sample) and i in steps)))
        if type(sample.get('fk_stamp_ns')) is int:
            later = max(later, sample['fk_stamp_ns'])
    return rows[::-1]


def select_run(args):
    entry = next((e for e in load_plan(args.lab) if e['trial_id'] == args.trial), None)
    if not entry:
        raise ValueError('plan.csv에 없는 회차입니다.')
    rel = args.trial + '/control.jsonl'
    groups = list(runs(args.lab / rel))
    if args.run is None and len(groups) > 1:
        raise ValueError(f'한 파일에 {len(groups)}회가 있습니다. --run 1 등으로 선택하세요.')
    index = args.run if args.run is not None else 1
    if not 1 <= index <= len(groups):
        raise ValueError('시작 기록이나 해당 회차가 없습니다.')
    group = groups[index - 1]
    state = status(entry, group, True)
    if state == 'mismatch' or (args.cmd == 'mark' and state != 'finished'):
        raise ValueError(f'회차 확인 필요 ({state})')
    return dict(**entry, run_index=index, run_id=group[0]['run_id'], control_jsonl=rel), group


def review(args):
    row, _ = select_run(args)
    path = args.lab / 'reviews.csv'
    reviews = {key(r): r for r in read_csv(path)}
    old = reviews.get(key(row), {})
    for name in (*LABELS, 'note'):
        new = getattr(args, name)
        row[name] = old.get(name, '') if new is None else ('' if new == '?' else new)
    reviews[key(row)] = row
    write_csv(path, REVIEWS, reviews.values())
    print(args.trial, ' '.join(f'{k}={row[k] or "?"}' for k in LABELS))


def trace(args):
    row, group = select_run(args)
    print(row['trial_id'], 'run', row['run_index'], 'step  초   집게중심XYZ(mm)  집게각(rad)  열림명령  큐브관측  후속FK')
    for d in ticks(group):
        if args.start <= d['step_index'] <= args.end and (d['step_index'] - args.start) % args.every == 0:
            print('  '.join(str(d[k]) if d[k] != '' else '-' for k in
                            ('step_index', 'elapsed_s', 'hand_x_mm', 'hand_y_mm', 'hand_z_mm',
                             'gripper_rad', 'action_grip', 'cube_visible', 'later_fk')))


def mark(args):
    row, group = select_run(args)
    row.update(skill=args.skill, start_step=args.start, end_step=args.end, note=args.note)
    path = args.lab / 'segments.csv'
    segments = read_csv(path)
    remaining = [r for r in segments if not (key(r) == key(row) and r['skill'] == args.skill
                 and (int(r['start_step']), int(r['end_step'])) == (args.start, args.end))]
    if args.remove:
        if len(remaining) == len(segments):
            raise ValueError('지울 구간이 없습니다.')
    else:
        review_row = next((r for r in read_csv(args.lab / 'reviews.csv') if key(r) == key(row)), {})
        if args.skill == 'full' and not all(review_row.get(k) == 'yes' for k in LABELS):
            raise ValueError('full은 pick, lift, carry, place, hold를 모두 yes로 검토한 회차만 가능합니다.')
        if any(key(s) == key(row) and s['skill'] not in ('full', args.skill) and args.skill != 'full'
               and int(s['start_step']) <= args.end and args.start <= int(s['end_step']) for s in remaining):
            raise ValueError('다른 동작 구간과 겹칩니다. 경계를 확인하세요.')
        span = [r for r in ticks(group) if args.start <= r['step_index'] <= args.end]
        if not span or len(span) != args.end - args.start + 1:
            raise ValueError('기록에 없는 step 번호가 포함되었습니다. trace로 확인하세요.')
        valid = sum(r['has_sample'] and r['later_fk'] for r in span)
        if not valid:
            raise ValueError('이 구간에 발행·IK 응답·후속 FK가 확인된 샘플이 없습니다.')
        print(f'{len(span)}개 중 후속 FK까지 확인된 후보 {valid}개. 학습 전에 다시 검증합니다.')
        remaining.append(row)
    write_csv(path, SEGMENTS, remaining)
    print(f'선택 구간 {len(remaining)}개 → {path}')


def average(values):
    valid = [v for v in values if number(v)]
    return round(mean(valid), 4) if valid else ''


def report(args):
    lab = args.lab
    entries = load_plan(lab)
    reviews = {key(r): r for r in read_csv(lab / 'reviews.csv')}
    trials = []
    tick_fields = ('step_index', 'elapsed_s', 'hand_x_mm', 'hand_y_mm', 'hand_z_mm', 'gripper_rad',
                   'action_grip', 'cube_x_mm', 'cube_y_mm', 'cube_visible', 'cube_age_s',
                   'published', 'ack_count', 'later_fk', 'has_sample')
    with (lab / 'steps.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, ('policy', 'mode', *RUN, *tick_fields))
        writer.writeheader()
        for e in entries:
            for real, base in ((True, lab), (False, lab / 'dry')):
                path = base / e['trial_id'] / 'control.jsonl'
                if not real and not path.exists():
                    continue
                groups = list(runs(path)) if path.exists() else []
                for index, group in enumerate(groups or [[]], 1):
                    state = status(e, group, real) if path.exists() else 'missing'
                    tag = dict(policy=e['policy'], mode='real' if real else 'dry', trial_id=e['trial_id'],
                               run_index=index if group else 0, run_id=group[0].get('run_id', '') if group else '')
                    finish = group[-1] if group and group[-1]['event'] == 'finished' else {}
                    steps = ticks(group)
                    for tick in steps:
                        writer.writerow({**tag, **tick})
                    visible = [s['cube_visible'] for s in steps]
                    first = next((s for s in steps if s['cube_x_mm'] != ''), {})
                    labels = reviews.get(key(tag), {}) if real else {}
                    elapsed = finish.get('elapsed_s')
                    trials.append({**e, **tag, 'status': state, 'reason': finish.get('reason', ''),
                                   'elapsed_s': round(elapsed, 3) if number(elapsed) else '',
                                   'steps': len(steps), 'samples': sum(s['has_sample'] for s in steps),
                                   'later_fk': sum(s['later_fk'] for s in steps),
                                   'visibility': average(visible), 'visible_n': visible.count(1),
                                   'first_x_mm': first.get('cube_x_mm', ''), 'first_y_mm': first.get('cube_y_mm', ''),
                                   **{k: labels.get(k, '') for k in (*LABELS, 'note')}})
    write_csv(lab / 'trials.csv', (*PLAN, 'mode', 'run_index', 'run_id', 'status', 'reason',
                                  'elapsed_s', 'steps', 'samples', 'later_fk', 'visible_n', 'visibility',
                                  'first_x_mm', 'first_y_mm', *LABELS, 'note'), trials)
    groups = []
    for p in POLICIES:
        if not any(e['policy'] == p for e in entries):
            continue
        rows = [r for r in trials if r['policy'] == p and r['mode'] == 'real']
        included = [r for r in rows if r['status'] in ('finished', 'interrupted')]
        finished = [r for r in included if r['status'] == 'finished']
        stats = dict(policy=p, planned=sum(e['policy'] == p for e in entries),
                     logged=len(included), finished=len(finished), interrupted=len(included)-len(finished),
                     missing=sum(r['status'] == 'missing' for r in rows),
                     not_started=sum(r['status'] == 'not_started' for r in rows),
                     rejected=sum(r['status'] in ('mismatch', 'corrupt') for r in rows),
                     mean_finished_s=average(r['elapsed_s'] for r in finished),
                     mean_visibility=average(r['visibility'] for r in included))
        for label in LABELS:
            stats[label + '_yes'] = sum(r[label] == 'yes' for r in included)
            stats[label + '_known'] = sum(r[label] in ('yes', 'no') for r in included)
        stats['all_yes'] = sum(all(r[k] == 'yes' for k in LABELS) for r in included)
        stats['all_known'] = sum(all(r[k] in ('yes', 'no') for k in LABELS) for r in included)
        groups.append(stats)
        print(f"{p}  기록 {len(included)}회  종료 {len(finished)}회  누락 {stats['missing']}회  "
              f"제외 {stats['rejected']}회  5항목 모두 yes / 모두 확인 {stats['all_yes']}/{stats['all_known']}")
    write_csv(lab / 'by_policy.csv', tuple(groups[0]), groups)
    print(f'실물 비교표 → {lab / "by_policy.csv"}  회차와 단계별 기록 → trials.csv, steps.csv')


# Transfer only robot measurements, action evidence and explicit categorical reviews.
# Strip free text, original machine paths, monitor dumps and arbitrary JSON fields.
NUMERIC = ('stamp_ns', 'step_index', 'monotonic_s', 'elapsed_s', 'fk_stamp_ns', 'cube_age_s',
           'frame_seq', 'frame_capture_stamp_sec', 'sample_monotonic_s', 'pitch_sag_rad', 'step_fraction',
           'cube_yaw_rad', 'cube_capture_stamp_sec', 'cube_seq', 'pitch', 'roll', 'gripper_rad')
VECTORS = {'observation': 27, 'action': 5, 'q': 6, 'fk': 3, 'centre': 3, 'desired_centre': 3,
           'cube_xy': 2, 'ik_solution': 5, 'frame_xyz': 3}


def clean_event(r, p):
    kind = r['event']
    if kind not in ('started', 'step', 'policy_sample', 'published', 'ik_feedback', 'finished', 'corrupt'):
        return None
    out = {'event': kind}
    for name in NUMERIC:
        if number(r.get(name)):
            out[name] = r[name]
    for name, n in VECTORS.items():
        if vector(r.get(name), n):
            out[name] = r[name]
    for name in ('real', 'single_policy', 'success', 'opened', 'cube_visible', 'ok'):
        if isinstance(r.get(name), bool):
            out[name] = r[name]
    for k, n in (('run_id', 32), ('model_sha256', 64)):
        if re.fullmatch('[0-9a-f]{' + str(n) + '}', str(r.get(k, ''))):
            out[k] = r[k]
    if r.get('mode') == 'policy':
        out['mode'] = 'policy'
    if kind in ('started', 'policy_sample'):
        # Preserve the release, never a machine-specific prefix from the original log.
        model = r.get('model')
        suffix = model.replace('\\', '/').split('/')[-3:] if isinstance(model, str) else []
        release = next((name for name in ('five_v2', 'field_1218')
                        if suffix == [name, p, 'policy.zip']), 'five')
        out['model'] = f'runs/{release}/{p}/policy.zip'
    if kind == 'finished':
        reason = r.get('reason')
        out['reason'] = reason if reason in ('operator_stop', 'shutdown', 'time_limit',
            'IK feedback timeout', 'cube_stream_timeout', 'expired control command',
            'placement_observed_needs_review', 'missing or stale cube') else 'other'
    for field in ('target', 'policy_target'):
        if isinstance(r.get(field), dict):
            out[field] = {k: v for k, v in r[field].items()
                          if (k in ('pitch', 'roll', 'gripper_rad') and number(v))
                          or (k == 'frame_xyz' and vector(v, 3))
                          or (k == 'opened' and isinstance(v, bool))}
    return out


def bundle(args):
    entries = load_plan(args.lab)
    ids = {e['trial_id']: e for e in entries}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for e in entries:
            # Only the plan's numeric coordinates and short placement code are carried over.
            if (e['placement'] != e['trial_id'].split('-')[0] or not e['repeat'].isdecimal()
                    or not all(math.isfinite(float(e[k])) for k in ('x_mm', 'y_mm', 'yaw_deg'))):
                raise ValueError('plan.csv 형식 확인 필요')
            path = args.lab / e['trial_id'] / 'control.jsonl'
            if not path.is_file():
                continue
            out = root / e['trial_id']
            out.mkdir()
            with (out / 'control.jsonl').open('w', encoding='utf-8') as f:
                for event in events(path):
                    line = clean_event(event, e['policy'])
                    if line is not None:
                        f.write(json.dumps(line, allow_nan=False) + '\n')
        write_csv(root / 'plan.csv', PLAN, entries)
        for name, columns in [('reviews.csv', REVIEWS), ('segments.csv', SEGMENTS)]:
            rows = read_csv(args.lab / name)
            for r in rows:
                t = r['trial_id']
                if (t not in ids or not re.fullmatch('[a-f0-9]{32}', r['run_id'])
                        or not r['run_index'].isdecimal()):
                    raise ValueError(f'{name} 회차 확인 필요')
                r['note'] = ''
                if name == 'segments.csv':
                    if (r['skill'] not in SKILLS or not r['start_step'].isdecimal()
                            or not r['end_step'].isdecimal() or r['policy'] != ids[t]['policy']
                            or r['model_sha256'] != ids[t]['model_sha256']):
                        raise ValueError(f'{name} 구간 확인 필요')
                    r['control_jsonl'] = t + '/control.jsonl'
                elif any(r[k] not in ('yes', 'no', '') for k in LABELS):
                    raise ValueError('reviews.csv는 yes, no 또는 빈칸만 가능합니다.')
            write_csv(root / name, columns, rows)
        report(argparse.Namespace(lab=root))
        with zipfile.ZipFile(args.out, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
    print(f'실물 로그와 표만 저장 → {args.out} (메모·영상·모델·dry 제외)')


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='cmd', required=True)
    for command, fn, help_text in [
        ('plan', plan, '동일 배치로 정책별 회차 계획 생성'),
        ('next', next_command, '한 회차 명령 표시만 (기본 무구동)'),
        ('report', report, '로그를 읽어 3개 비교표 만들기'),
        ('review', review, '직접 관찰한 결과 입력'),
        ('trace', trace, '한 회차의 step 경계 찾기'),
        ('mark', mark, '검토한 실물 구간을 학습 후보로 추가 또는 삭제'),
        ('bundle', bundle, '사진·동영상·메모 없이 실물 로그와 표 압축')]:
        p = commands.add_parser(command, help=help_text)
        p.set_defaults(fn=fn)
        p.add_argument('lab', type=Path)
        if command in ('plan', 'next'):
            p.add_argument('--models', type=Path, default=Path('runs/five'))
        if command == 'plan':
            p.add_argument('--policies', nargs='+', choices=POLICIES, default=POLICIES)
            p.add_argument('--placements', nargs='+', default=list(DEFAULTS))
            p.add_argument('--repeats', type=int, default=1)
        if command == 'next':
            p.add_argument('--trial')
            p.add_argument('--real', action='store_true', help='실물용 한 회차 명령 표시만')
            p.add_argument('--ready-pose', type=Path, required=True)
            p.add_argument('--config', type=Path, default=Path('config.yaml'))
        if command in ('review', 'mark', 'trace'):
            p.add_argument('trial')
            p.add_argument('--run', type=int, help='한 로그의 여러 시작 중 번호 (1부터)')
        if command == 'trace':
            p.add_argument('--start', type=int, default=0)
            p.add_argument('--end', type=int, default=10**9)
            p.add_argument('--every', type=int, default=1)
        if command in ('review', 'mark'):
            p.add_argument('--note', default=None if command == 'review' else '')
        if command == 'review':
            for label in LABELS:
                p.add_argument('--' + label, choices=('yes', 'no', '?'))
        if command == 'mark':
            p.add_argument('skill', choices=SKILLS)
            p.add_argument('start', type=int)
            p.add_argument('end', type=int)
            p.add_argument('--remove', action='store_true')
        if command == 'bundle':
            p.add_argument('--out', type=Path, required=True)
    args = cli.parse_args(argv)
    if getattr(args, 'every', 1) < 1:
        cli.error('--every는 1 이상입니다.')
    try:
        args.fn(args)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
