"""Offline selection, reload, paired results and lab check regressions."""
from types import SimpleNamespace
from dataclasses import asdict
from pathlib import Path
import json
import zipfile

import numpy as np
import pytest
import torch
import yaml

from learning import five_rank, single, single_merge
from learning.env import load_config
from robot import runner
from robot.adapter import JOINTS, forward_matrix
from scripts import five_first_step, five_report, lab_five


ROOT = Path(__file__).resolve().parents[1] / 'runs' / 'five'


def test_select_two_finalists_without_test_data(monkeypatch, tmp_path):
    seen = []

    def compare(folder, names, seeds, label, scenario='normal'):
        seen.append((scenario, names, seeds))
        rows = []
        for name in names:
            n = len(seeds)
            if name == 'rl_200' or (name == 'rl' and scenario == 'obstruction'):
                n -= 1
            info = {key: n for key in five_report.FIELDS}
            rows.append((name, dict(**info, action_change=0.2, mean_ik_rejects=0.0)))
        return rows

    monkeypatch.setattr(five_rank, 'compare', compare)
    names = ['rl_200', 'rl', 'pose_rl']
    five_rank.choose(tmp_path, names, list(range(100,108)), 'dev', False, True)
    assert seen[0] == ('normal', names, list(range(100,108)))
    assert seen[1:] == [(test, ['rl', 'pose_rl'], list(range(150,156)))
                        for test in ('aligned', 'obstruction')]


@pytest.fixture
def release():
    if not (ROOT/'P1'/'policy.zip').exists():
        pytest.skip("requires G15_five_policies.zip")
    torch.set_num_threads(1)
    return ROOT


def test_packaged_selection_matches_trials_and_ik_reports(release):
    rows, trials = five_report.verify(release)
    assert len(rows) == 15 and len(trials) == 150
    checks = five_report.lab_diagnostics(release)
    assert len(checks) == 110
    for name in ('ik_measured.json', 'ik_target.json', 'ik_D.json', 'ik_D_target.json'):
        result = json.loads((release/name).read_text(encoding='utf8'))
        assert {r['candidate']: r['sha256'] for r in rows} == result['model_sha256']
        assert result['checked'] == (5 if '_D' in name else 15)
        assert result['passed'] == sum(row['ok'] for row in result['rows'])


def test_lab_pose_file_predictions_preserve_historical_rejections(tmp_path, release):
    path = tmp_path/'record.yaml'
    path.write_text(yaml.safe_dump(dict(joint_names=JOINTS,
                    ready_joint_positions_rad=list(five_first_step.POSES['measured']))))
    args = SimpleNamespace(config='config.yaml', models=release, checkpoint='policy.zip',
                           ready_pose=path, placements=['A', 'B', 'C'])
    field = five_first_step.check(args)
    assert field['gripper_frame_to_grasp_center'] == [-.0296, .0019, -.0095]
    assert field['max_joint_limit_rad'] == .22
    assert field['passed'] == field['checked'] == 15
    for row in field['rows']:
        assert row['max_joint_delta_rad'] <= field['max_joint_limit_rad']
        assert (row['step_fraction'] < 1) == (row['raw_max_joint_delta_rad'] > field['max_joint_limit_rad'])
        np.testing.assert_allclose(row['delta_xyz_mm'], np.array(row['raw_delta_xyz_mm']) * row['step_fraction'])

    # The archived decisions used the 12/16 calibration, no pitch correction
    # and the full XYZ request. Compare those decisions before step shortening.
    cfg = five_first_step.read_yaml(args.config)
    cfg['real'].update(gripper_frame_to_grasp_center=[-.0384, -.0045, -.0226], single_pitch_sag_gain=0)
    args.config = tmp_path / 'archived.yaml'
    args.config.write_text(yaml.safe_dump(cfg))
    result = five_first_step.check(args)
    reference = json.loads((release/'ik_measured.json').read_text(encoding='utf8'))
    assert result['model_sha256'] == reference['model_sha256']
    assert reference['passed'] == 9
    for row, old in zip(result['rows'], reference['rows'], strict=True):
        assert (row['policy'], row['placement']) == (old['policy'], old['placement'])
        np.testing.assert_allclose(row['action'], old['action'], atol=1e-5)
        assert row['raw_max_joint_delta_rad'] == pytest.approx(old['max_joint_delta_rad'], abs=1e-5)
        assert (row['raw_max_joint_delta_rad'] <= reference['max_joint_limit_rad']) == old['ok']
        assert (row['step_fraction'] == 1) == old['ok']
        assert row['ok'] and row['max_joint_delta_rad'] <= result['max_joint_limit_rad']


def test_continue_from_packaged_sac(tmp_path, release):
    out = tmp_path/'continued'
    single.main(['train', '--init', str(release/'P1'/'policy.zip'), '--steps', '2',
                 '--batch-size', '4', '--out', str(out)])
    model = single._load(out/'policy.zip', load_config(), 'cpu')
    assert model._n_updates == 2
    assert model.policy_kwargs['net_arch']['pi'] == [256, 256, 128]


@pytest.mark.parametrize('version', ['five','five_v2'])
def test_five_in_memory_trials_to_portable_dataset(tmp_path, release, monkeypatch, version):
    """No ROS calls. Use actual inference, synthetic sensor packets and simulated acknowledgements."""
    release = release.parent / version
    if not (release/'P1'/'policy.zip').is_file():
        pytest.skip('requires released models')
    cfg = load_config()
    q = np.array(five_first_step.POSES['aligned'])
    cfg['real']['ready_joint_positions_rad'] = q.tolist()
    fk = forward_matrix(q[:5])[:3, 3]
    lab = tmp_path / 'synthetic'
    lab_five.main(['plan', str(lab), '--placements', 'D', '--models', str(release)])
    clock = SimpleNamespace(now=100.)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(runner, 'time', clock)
    for name in five_report.POLICIES:
        trial_id = f'D-{name}-r01'
        folder = lab / trial_id
        folder.mkdir()
        args = SimpleNamespace(real=True, mode='policy', single_policy=True, record=folder,
                               model=release / name / 'policy.zip')
        events = []
        def capture(event, **fields):
            events.append(json.dumps(dict(event=event, **fields)))
        trial = runner.Trial(args, cfg, capture, clock.monotonic)
        for tick in range(3):
            clock.now += .05
            trial.receive('joints', lambda: q.copy())
            trial.receive('fk', lambda: fk.copy())
            stamp = round(clock.now * 1e9)
            trial.stamps['fk'] = stamp
            trial.receive_cube(json.dumps(dict(frame_id='base_link', valid=True, x_m=.280, y_m=.040,
                yaw_rad=0., confidence=.95, bottom_z_m=cfg['real']['surface_z_m'],
                capture_stamp_sec=clock.now-.05, seq=tick+1)))
            if not tick:
                trial.start()
            trial.step()
            target = trial.output()
            trial.sent(stamp)
            capture('published', **asdict(target), stamp_ns=stamp, **trial.command_keys())
            trial.feedback(dict(stamp_ns=stamp, ok=True))
        trial.stop('operator_stop')
        (folder/'control.jsonl').write_text('\n'.join(events), encoding='utf8')
        lab_five.main(['mark', str(lab), trial_id, 'approach', '0', '1'])
    archive = tmp_path/'portable.zip'
    lab_five.main(['bundle', str(lab), '--out', str(archive)])
    received = tmp_path/'received'
    with zipfile.ZipFile(archive) as z:
        z.extractall(received)
    x, y, weights, info = single_merge._dataset(received/'segments.csv', release, cfg)
    assert x.shape == (10, 27) and y.shape == (10, 5)
    assert set(info['sources']) == set(five_report.POLICIES)
    np.testing.assert_allclose(weights, .1)
