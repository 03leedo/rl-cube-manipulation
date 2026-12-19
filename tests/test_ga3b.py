"""Offline checks for the submission. No node, serial port or actuator is opened."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from robot import ready
from robot.adapter import load_policy, policy_config, read_yaml
from robot.control import ControllerState
from robot.runner import Trial

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / 'policies/ga3b'
RESULTS = ROOT / 'results'


def test_jetson_settings_and_inference():
    path = POLICY / 'config.yaml'
    pose = POLICY / 'join_low.yaml'
    model = POLICY / 'policy_final.zip'
    args = SimpleNamespace(real=True, standby=True, configured_ready=True, prepare_first=True,
                           ready_pose=pose, mode='policy', config=path, model=model)
    config = policy_config(ready.with_recorded_pose(read_yaml(path), pose), path, model)
    trial = Trial(args, config, lambda *a, **kw: None)
    assert trial.joined_low() and trial.sync_ready and trial.free()
    assert not trial.arm.ready_half and trial.arm.ready_tick_s == .035
    assert config['real']['ready_speed_fraction'] == .30
    assert config['control']['place_offset_xy_m'] == [-.012, .004]
    assert config['real']['smooth_pose_50hz'] and config['real']['interpolate_policy_targets']
    assert trial.period == .05 and config['control']['real_publish_hz'] == 50
    assert trial.arm.controller.z_gain == .85
    state = ControllerState((.26, 0., .055), (.30, .03, .008), .3, 1.5, True)
    action = trial.predict(trial.arm.controller, state)
    assert len(action) == 5 and np.all(np.isfinite(action)) and np.max(np.abs(action)) <= 1
    config['control']['real_publish_hz'] = 25
    with pytest.raises(ValueError, match='policy config mismatch'):
        load_policy(model, path, config)


def test_replay_uses_deployed_weights():
    model = (POLICY / 'policy_final.zip').read_bytes()
    assert hashlib.sha256(model).hexdigest() == '0b60d2044c1dd6eabddc085ceffa31072119f08dc65d1610df34e61584287713'
    with ZipFile(ROOT / 'simulation/G15_GA3B_Replay.zip') as replay:
        assert replay.read('GA3B.zip') == model
        assert replay.testzip() is None
    with (RESULTS / 'GA3B.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert [int(row['seed']) for row in rows] == list(range(10))
    assert all(row['success'] == '1' and float(row['hold_s']) >= 2 for row in rows)


def test_real_results_include_interrupted_trial():
    with (RESULTS / 'GA3B_real.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and all(r['model'] == 'ga3b' for r in rows)
    with ZipFile(RESULTS / 'GA3B_logs.zip') as archive:
        assert set(archive.namelist()) == {r['file'] for r in rows}
        assert len(archive.namelist()) == len(rows)
        for r in rows:
            events = [json.loads(line) for line in archive.read(r['file']).splitlines()]
            end, = [event for event in events if event['event'] == 'finished']
            assert end['reason'] == r['reason']
            assert end['success'] == (r['reason'] == 'success')
            assert end['elapsed_s'] == pytest.approx(float(r['runtime_s']))
    assert sum(r['reason'] == 'success' for r in rows) == 23
    assert sum(r['reason'] == 'success' and r['close_commands'] == '1' for r in rows) == 20


def test_camera_assets():
    config = read_yaml(ROOT / 'config.yaml')
    vision = config['vision']
    for key in ('model_path', 'pose_model_path', 'detector_config', 'calibration_path'):
        assert (ROOT / vision[key]).is_file()
    assert config['task'] == read_yaml(POLICY / 'config.yaml')['task']
    assert vision['target_class'] == 'purple_cube'
    assert vision['observation_topic'] == read_yaml(POLICY / 'config.yaml')['vision']['observation_topic']


def test_replay_uses_same_controller_source():
    with ZipFile(ROOT / 'simulation/G15_GA3B_Replay.zip') as replay:
        for name in ('robot/free_control.py', 'robot/full_control.py', 'robot/control.py'):
            expected = (ROOT / name).read_text(encoding='utf-8').split('def main():')[0]
            assert replay.read(name).decode('utf-8') == expected


def test_policy_step_without_ros(monkeypatch):
    from robot.adapter import forward_matrix
    from robot import runner

    path, pose, model = (POLICY / name for name in ('config.yaml', 'join_low.yaml', 'policy_final.zip'))
    args = SimpleNamespace(real=True, standby=True, configured_ready=True, prepare_first=True,
                           ready_pose=pose, mode='policy', config=path, model=model)
    cfg = policy_config(ready.with_recorded_pose(read_yaml(path), pose), path, model)
    trial = Trial(args, cfg, lambda *a, **kw: None)
    q = trial.arm.ready_goal()
    fk = forward_matrix(q[:5])[:3, 3]
    cube = dict(valid=True, x_m=.30, y_m=.0, yaw_rad=.0)
    monkeypatch.setattr(trial, 'check', lambda now: (q, fk, cube))
    trial.check_policy_start(fk, q, cube)
    trial.started = trial.last_update = 1.
    trial.grasp_sample = trial.target = None
    for i in range(1, 6):
        stamp = 1. + trial.period * i
        monkeypatch.setattr(runner.time, 'monotonic', lambda: stamp)
        trial.samples['fk'] = fk, stamp
        trial.step()
        assert trial.target is not None
        assert len(trial.arm.controller.previous_action) == 5
        assert trial.arm.controller.phase.name == 'POLICY'
