"""Offline lab tests. No ROS or model deserialization needed."""
import hashlib
import json
import zipfile

import pytest

from scripts import lab_five as lab


def go(*args):
    lab.main([str(a) for a in args])


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for p in lab.POLICIES:
        path = tmp_path / 'runs' / 'five' / p
        path.mkdir(parents=True)
        (path / 'policy.zip').write_bytes(p.encode())
        (path / 'policy.single.json').write_text(json.dumps({'sha256': hashlib.sha256(p.encode()).hexdigest()}))
    root = tmp_path / 'room'
    go('plan', root, '--placements', 'A', 'D:315:-30:15')
    return root


def log(root, policy='P1', run='a', *, real=True, end=True, sha=None):
    digest = sha or hashlib.sha256(policy.encode()).hexdigest()
    path = (root if real else root / 'dry') / f'A-{policy}-r01' / 'control.jsonl'
    path.parent.mkdir(exist_ok=True, parents=True)
    data = [dict(event='started', mode='policy', real=real, single_policy=True,
                 model_sha256=digest, model='/private_name/model', run_id=run * 32)]
    for i in range(3):
        fields = dict(step_index=i, cube_visible=i != 1, cube_age_s=.05,
                      elapsed_s=.05 * i, action=[0., .5, .0, .0, -.5], run_id=run*32)
        target = dict(frame_xyz=[.30, 0, .05], pitch=.56, roll=1., gripper_rad=.2, opened=False)
        data.extend([
            dict(event='policy_sample', **fields, real=real, observation=[.0]*27, model_sha256=digest,
                 q=[0.]*6, fk_stamp_ns=1000+i*10, centre=[.30, .01, .04], desired_centre=[.3, .01, .04],
                 cube_xy=[.31, .01], target=target, extra='private_name'),
            dict(event='step', **fields),
            dict(event='published', **target, step_index=i, stamp_ns=i+1, fk_stamp_ns=1000+i*10, run_id=run*32),
            dict(event='ik_feedback', stamp_ns=i+1, ok=True, fk_stamp_ns=1000+i*10+1, run_id=run*32),
        ])
    if end:
        data.append(dict(event='finished', elapsed_s=.18, success=False, reason='operator_stop', run_id=run*32))
    with path.open('a', encoding='utf-8') as f:
        for r in data:
            f.write(json.dumps(r) + '\n')
    return path


def test_rotated_plan_prints_one_command_without_recording(session, capsys):
    rows = lab.load_plan(session)
    assert len(rows) == 10
    assert [r['policy'] for r in rows[5:]] == ['P2', 'P3', 'P4', 'P5', 'P1']
    assert len({r['x_mm'] for r in rows[5:]}) == 1
    next_cmd = ('next', session, '--ready-pose', 'ready pose.yaml')
    go(*next_cmd)
    text = capsys.readouterr().out
    assert '--dry-run' in text and '--real' not in text and '--check-start' in text
    assert "'ready pose.yaml'" in text and 'P1/policy.zip' in text
    assert not (session / 'dry').exists()
    log(session, real=False)
    go(*next_cmd)
    assert 'P2/policy.zip' in capsys.readouterr().out
    go(*next_cmd, '--real')
    assert 'P1/policy.zip --real' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        go('plan', session)
    with pytest.raises(SystemExit):
        go('plan', session / 'bad', '--placements', 'A:500:0:0')


def test_mixed_sessions_labels_and_trace(session, capsys):
    log(session)
    log(session, run='b', end=False)
    log(session, 'P2', real=False)
    log(session, 'P3', sha='0'*64)
    bad = log(session, 'P4', end=False)
    with bad.open('a') as f:
        f.write('{')
    with pytest.raises(SystemExit):
        go('review', session, 'A-P1-r01', '--pick', 'yes')
    go('review', session, 'A-P1-r01', '--run', 1, '--pick', 'yes', '--lift', 'no')
    go('review', session, 'A-P1-r01', '--run', 1, '--lift', '?')
    go('trace', session, 'A-P1-r01', '--run', 1, '--start', 1, '--end', 1)
    assert '1  0.05' in capsys.readouterr().out
    go('report', session)
    rows = lab.read_csv(session / 'by_policy.csv')
    assert rows[0]['logged'] == '2' and rows[0]['interrupted'] == '1'
    assert rows[0]['pick_yes'] == '1' and rows[0]['lift_known'] == '0' and rows[0]['hold_known'] == '0'
    assert rows[0]['mean_visibility'] == '0.6667'
    assert rows[1]['logged'] == '0' and rows[1]['mean_visibility'] == ''
    assert rows[2]['rejected'] == rows[3]['rejected'] == '1'
    assert rows[4]['missing'] == '2'
    trials = lab.read_csv(session / 'trials.csv')
    assert trials[0]['reason'] == 'operator_stop'
    assert trials[1]['status'] == 'interrupted'
    assert trials[0]['first_x_mm'] == '310.0'
    ticks = lab.read_csv(session / 'steps.csv')
    assert ticks[1]['cube_x_mm'] == '' and ticks[0]['later_fk'] == '1' and ticks[2]['later_fk'] == '0'


def test_mark_explicit_ranges_and_portable_bundle(session):
    log(session)
    log(session, real=False)
    (session / 'face.jpg').write_text('private_name')
    go('review', session, 'A-P1-r01', '--pick', 'yes', '--note', 'private_name')
    mark = ('mark', session, 'A-P1-r01')
    for skill, lo, hi in [('full', 0, 1), ('grasp', 2, 2), ('grasp', 0, 4), ('grasp', -1, 0)]:
        with pytest.raises(SystemExit):
            go(*mark, skill, lo, hi)
    go(*mark, 'grasp', 0, 1)
    with pytest.raises(SystemExit):
        go(*mark, 'approach', 0, 1)
    go(*mark, 'grasp', 0, 1, '--remove')
    assert not lab.read_csv(session / 'segments.csv')
    go(*mark, 'approach', 0, 1, '--note', 'private_name')
    go(*mark, 'approach', 0, 1, '--note', 'private_name')
    rows = lab.read_csv(session / 'segments.csv')
    assert len(rows) == 1
    assert rows[0]['start_step'] == '0' and rows[0]['end_step'] == '1'
    assert rows[0]['run_index'] == '1' and rows[0]['run_id'] == 'a'*32
    assert rows[0]['control_jsonl'] == 'A-P1-r01/control.jsonl'
    go('bundle', session, '--out', 'result.zip')
    with zipfile.ZipFile('result.zip') as archive:
        assert len(archive.namelist()) == 7
        assert not any('dry' in n or '.jpg' in n for n in archive.namelist())
        for name in archive.namelist():
            assert b'private_name' not in archive.read(name)
        records = [json.loads(line) for line in archive.read(rows[0]['control_jsonl']).splitlines()]
        assert records[1]['observation'] == [0.]*27
        assert records[1]['target']['gripper_rad'] == .2
        assert records[4]['ok'] is True and records[4]['fk_stamp_ns'] == 1001
        assert records[0]['model_sha256'] == rows[0]['model_sha256']
        assert records[-1]['reason'] == 'operator_stop'
    with pytest.raises(SystemExit):
        go('bundle', session, '--out', 'result.zip')


def test_one_policy_retest_without_sibling_models(session, capsys):
    from pathlib import Path
    folder = Path('runs/field_1218')
    folder.mkdir()
    (Path('runs/five') / 'P5').rename(folder / 'P5')
    go('plan', 'retry', '--models', folder, '--policies', 'P5', '--placements', 'D')
    assert [r['trial_id'] for r in lab.load_plan(Path('retry'))] == ['D-P5-r01']
    go('next', 'retry', '--models', folder, '--ready-pose', 'today.yaml')
    text = capsys.readouterr().out
    assert 'runs/field_1218/P5/policy.zip' in text.replace(chr(92), '/')
    assert '--check-start' in text and '--dry-run' in text and '--real' not in text
    with pytest.raises(SystemExit):
        go('plan', 'again', '--models', folder, '--policies', 'P5', 'P5')


@pytest.mark.parametrize('release', ['five', 'five_v2', 'field_1218'])
def test_bundle_keeps_release_without_local_model_paths(session, release):
    path = log(session)
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    for event in records:
        if event['event'] == 'started':
            event['model'] = f'/home/private_name/g15/runs/{release}/P1/policy.zip'
        elif event['event'] == 'policy_sample':
            event['model'] = rf'C:\private_name\g15\runs\{release}\P1\policy.zip'
    path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    go('bundle', session, '--out', 'session.zip')
    with zipfile.ZipFile('session.zip') as archive:
        lines = archive.read('A-P1-r01/control.jsonl')
    assert b'private_name' not in lines
    models = [e['model'] for e in map(json.loads, lines.splitlines())
              if e['event'] in ('started', 'policy_sample')]
    assert models == [f'runs/{release}/P1/policy.zip'] * 4
