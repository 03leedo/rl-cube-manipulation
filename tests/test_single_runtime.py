"""Exercise single-policy ROS logic offline with real FK/IK and synthetic feedback."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robot import control, preflight, runner, single_runtime
from robot.adapter import forward_matrix, read_yaml, solve
from robot.single import OBS_SIZE, decode_action


CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'


@pytest.fixture
def rig(monkeypatch):
    cfg = read_yaml(CONFIG)
    # Test posture only. Its joint sum matches the measured pitch in config.yaml.
    q = np.array([0., -.85, 1.35, .06, 1.51, .63])
    cfg['real']['ready_joint_positions_rad'] = q.tolist()
    frame = forward_matrix(q[:5])
    fk = frame[:3, 3]
    cube = dict(frame_id='base_link', valid=True, x_m=.30, y_m=-.04, yaw_rad=.73,
                confidence=.93, bottom_z_m=cfg['real']['surface_z_m'])
    args = SimpleNamespace(mode='policy', model='test.zip', config=str(CONFIG), single_policy=True,
                           real=False, check_start=False, prepare_first=False)
    events = []
    clock = SimpleNamespace(now=100.)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(runner, 'time', clock)
    model = Mock()
    model.predict.return_value = (np.array([.25, -.25, .5, .5, 0.]), None)

    def load(path, config, metadata):
        metadata.update(model=str(path), model_sha256='d' * 64)
        return model

    monkeypatch.setattr(single_runtime, 'load_single_model', load)
    trial = runner.Trial(args, cfg, lambda event, **kw: events.append((event, kw)), clock.monotonic)

    def tick(dt=0., visible=True):
        clock.now += dt
        trial.receive('joints', lambda: q.copy())
        trial.receive('fk', lambda: fk.copy())
        packet = cube if visible else dict(frame_id='base_link', valid=False, reason='no_target')
        trial.receive_cube(json.dumps(dict(packet, capture_stamp_sec=clock.now,
                                           seq=trial.frame_seq + 1)))

    tick()
    return SimpleNamespace(trial=trial, model=model, q=q, fk=fk, events=events, tick=tick,
                           cube=cube, clock=clock)


def test_policy_controls_every_tick_using_actual_measurements(rig):
    t = rig.trial
    t.args.real = True  # In-memory Trial. No ROS publishers, devices or services.
    assert not hasattr(t.arm, 'controller')
    assert t.output() is None
    t.start()
    observer = t.single.observer
    observer.observe = Mock(wraps=observer.observe)
    t.step()
    result = t.output()
    assert rig.events[0][1]['single_policy'] is True
    assert rig.model.predict.call_count == 1
    assert rig.model.predict.call_args.kwargs == {'deterministic': True}
    assert rig.model.predict.call_args.args[0].shape == (OBS_SIZE,)
    _, centre, xy, yaw, visible, age, prev = observer.observe.call_args.args
    assert tuple(xy) == (.30, -.04) and yaw == .73 and visible and age == 0 and prev is None
    action = rig.model.predict.return_value[0]
    target = decode_action(action, centre, rig.q[4], t.single.spec)
    assert result.roll == pytest.approx(rig.q[4] + .05)
    assert result.gripper_rad == pytest.approx(.415)
    assert not result.opened
    solution = solve(rig.q[:5], result.frame_xyz, result.pitch, roll=result.roll)
    wrist = forward_matrix(solution)
    np.testing.assert_allclose(wrist[:3, 3] + wrist[:3, :3] @ t.arm.offset, target.xyz, atol=.002)
    # The calibrated contact-angle range must not trigger any policy substitution.
    rig.q[5] = .30
    rig.tick(.05, visible=False)
    rig.model.predict.return_value = (np.array([0., 0., 0., 0., 1.]), None)
    t.step()
    assert rig.model.predict.call_count == 2
    _, _, xy, yaw, visible, age, prev = observer.observe.call_args.args
    assert tuple(xy) == (.30, -.04) and yaw == .73 and not visible and age == pytest.approx(.05)
    np.testing.assert_allclose(prev, action)
    assert t.output().opened and t.output().gripper_rad == pytest.approx(.63)
    t.stop('operator_stop')
    assert rig.events[-1][1]['success'] is False
    assert t.output() is None


def test_stale_stream_rejected_during_occlusion_and_history_reset(rig):
    t = rig.trial
    t.start()
    t.step()
    rig.tick(.05, visible=False)
    t.step()
    rig.tick(t.stream_timeout + .01)
    assert t.started is None and t.output() is None
    assert rig.events[-1][1]['success'] is False
    t.start()
    assert t.single.previous_action is None
    t.step()
    assert rig.model.predict.call_count == 3
    t.sent(1)
    t.feedback({'stamp_ns': 1, 'ok': False, 'reason': 'unreachable'})
    assert t.output() is None and 'unreachable' in rig.events[-1][1]['reason']


def test_rejects_unaligned_start_and_unsupported_cube(rig):
    t = rig.trial
    rig.cube['bottom_z_m'] += .03
    rig.tick(.05)
    with pytest.raises(ValueError, match='support unconfirmed'):
        t.start()
    rig.cube['bottom_z_m'] -= .03
    rig.q[3] += .2
    rig.fk[:] = forward_matrix(rig.q[:5])[:3, 3]
    t.arm.real['ready_joint_positions_rad'] = rig.q.tolist()
    rig.tick(.05)
    with pytest.raises(ValueError, match='aligned --ready-pose'):
        t.start()
    assert t.output() is None
    rig.model.predict.assert_not_called()


@pytest.mark.parametrize('action', [[0., 0.], [0.] * 4 + [np.nan], [0.] * 4 + [1.1]])
def test_bad_actions_cannot_generate_targets(rig, action):
    rig.model.predict.return_value = (np.asarray(action), None)
    rig.trial.start()
    with pytest.raises(ValueError, match='action'):
        rig.trial.step()
    assert rig.trial.target is None


def test_preflight_runs_one_prediction_with_no_motion(rig, monkeypatch):
    t = rig.trial
    t.args.check_start = True
    monkeypatch.setattr(preflight, 'time', rig.clock)
    inputs = {'/joint_states', '/ee_pose', '/g15/cube_observation', '/joint_targets', '/g15/ik_status'}
    node = SimpleNamespace(count_publishers=lambda name: int(name in inputs),
                           count_subscribers=lambda name: 1)
    ros = SimpleNamespace(ok=lambda: True, spin_once=lambda node, timeout_sec: rig.tick(timeout_sec))
    result = preflight.check_start(node, t, ros)
    assert result['single_policy'] and 'policy_phases' not in result
    assert len(result['first_action']) == 5 and result['first_roll_rad'] == pytest.approx(1.56)
    assert t.started is None and t.target is None and not rig.events
    assert rig.model.predict.call_count == 1


def test_ready_handoff_needs_new_vision_before_inference(rig):
    t = rig.trial
    t.prepare_first = t.args.real = True
    t.start()
    for stamp in range(len(t.path)):
        t.sent(stamp)
        t.feedback({'stamp_ns': stamp, 'ok': True})
        rig.tick(.05)
        t.step()
    assert t.arrival_time is not None and t.target is None
    t.step()
    assert t.preparing
    rig.tick(.05)
    t.step()
    assert not t.preparing
    rig.model.predict.assert_not_called()
    t.step()
    assert t.output() is not None and rig.model.predict.call_count == 1


def test_inference_cannot_bypass_watchdog(rig):
    t = rig.trial
    t.start()

    def slow_model(*args, **kwargs):
        rig.clock.now += t.feedback_timeout + .01
        return np.zeros(5), None

    rig.model.predict.side_effect = slow_model
    with pytest.raises(ValueError, match='stale joints'):
        t.step()
    assert t.target is None


@pytest.mark.parametrize('real', [False, True])
def test_continuous_placement_stops_for_review_without_claiming_success(rig, real):
    t = rig.trial
    t.args.real = real
    t.start()
    rig.model.predict.return_value = (np.array([0., 0., 0., 0., 1.]), None)
    rig.cube.update(x_m=.39, y_m=0.)
    for stamp in range(41):
        t.step()
        if real:
            t.sent(stamp)
            t.feedback(dict(stamp_ns=stamp, ok=True))
        assert t.output().opened
        rig.tick(.05)
    assert t.started is None and t.output() is None
    event, fields = rig.events[-1]
    assert event == 'finished' and fields['reason'] == 'placement_observed_needs_review'
    assert fields['success'] is False


@pytest.mark.parametrize('interruption', ['occluded', 'corner_out', 'jaw', 'command', 'gap'])
def test_placement_needs_uninterrupted_fresh_measurements(rig, interruption):
    t = rig.trial
    t.start()
    opened = np.array([0., 0., 0., 0., 1.])
    rig.model.predict.return_value = (opened, None)
    rig.cube.update(x_m=.39, y_m=0.)
    t.step()
    for _ in range(20):
        rig.tick(.05)
    if interruption == 'occluded':
        rig.tick(.01, visible=False)
    elif interruption == 'corner_out':
        rig.cube.update(x_m=.4, yaw_rad=np.pi / 4)
        rig.tick(.01)
        rig.cube.update(x_m=.39)
    elif interruption == 'jaw':
        rig.q[5] = .31
        t.receive('joints', lambda: rig.q.copy())
        rig.q[5] = .63
    elif interruption == 'command':
        rig.model.predict.return_value = (np.zeros(5), None)
        t.step()
        rig.model.predict.return_value = (opened, None)
        t.step()
    else:
        t.timeout = .1
        rig.tick(.15)
        assert t.started is None and 'stale' in rig.events[-1][1]['reason']
        return
    for _ in range(24):
        rig.tick(.05)
        t.step()
        t.step()  # repeated control ticks on the same frame must not extend the timer
    assert t.started is not None
    for _ in range(17):
        rig.tick(.05)
    assert rig.events[-1][1]['reason'] == 'placement_observed_needs_review'


def test_single_policy_watchdog_time_limit_still_applies(rig):
    t = rig.trial
    t.start()
    t.started -= t.limit + .01
    with pytest.raises(ValueError, match='time_limit'):
        t.watchdog()


def test_recording_disabled_by_default(rig):
    t = rig.trial
    t.start()
    t.step()
    t.sent(7)
    t.feedback(dict(stamp_ns=7, ok=True))
    t.stop('operator_stop')
    assert t.command_keys() == {}
    assert [event for event, _ in rig.events] == ['started', 'step', 'finished']
    assert all('run_id' not in row and 'observation' not in row for _, row in rig.events)


@pytest.mark.parametrize('real', [False, True])
def test_recorded_multiple_trials_join_samples_to_publishes_not_status(rig, monkeypatch, tmp_path, real):
    """Only an in-process ROS-shaped bus. Exercise the actual JSONL and publisher code."""
    t = rig.trial
    t.args.record = str(tmp_path)
    t.args.real = real
    node = Mock()
    status = Mock()
    node.create_publisher.side_effect = lambda _, topic, depth: status if topic == '/g15/status' else Mock()
    node.count_publishers.return_value = 1
    ticks = {}
    node.create_timer.side_effect = lambda period, fn, **kw: ticks.update({period: fn})
    stamps = iter(range(20, 40))
    node.get_clock.return_value.now.side_effect = lambda: SimpleNamespace(
        nanoseconds=next(stamps), to_msg=lambda: None)

    def setup(args, config, report):
        t.report = report
        return t

    def pose():
        return SimpleNamespace(header=SimpleNamespace(), pose=SimpleNamespace(
            position=SimpleNamespace(), orientation=SimpleNamespace()))

    def spin(_):
        for attempt in range(2):
            rig.tick(.05)
            t.start()
            for i in range(2):
                rig.tick(.05, visible=(i == 0))
                t.stamps['fk'] = round(rig.clock.now * 1e9)
                ticks[t.period]()
                if real:
                    assert len(t.pending) == 1
                    t.feedback(dict(stamp_ns=next(iter(t.pending)), ok=True))
                for _ in range(2):
                    ticks[1 / t.cfg['control']['real_publish_hz']]()
                    assert not t.pending
            t.stop('operator_stop')

    ns = SimpleNamespace
    modules = {
        'rclpy': ns(init=lambda: None, ok=lambda: True, spin=spin, shutdown=lambda: None),
        'rclpy.node': ns(Node=lambda name: node), 'rclpy.clock': ns(Clock=ns, ClockType=ns(STEADY_TIME=1)),
        'geometry_msgs.msg': ns(PoseStamped=pose), 'sensor_msgs.msg': ns(JointState=ns),
        'std_msgs.msg': ns(Bool=ns, Float32=ns, String=ns), 'std_srvs.srv': ns(Trigger=ns),
    }
    for key, mod in modules.items():
        monkeypatch.setitem(sys.modules, key, mod)
    monkeypatch.setattr(runner, 'Trial', setup)
    runner.run(t.args)
    rows = [json.loads(line) for line in (tmp_path / 'control.jsonl').read_text().splitlines()]
    starts = [r for r in rows if r['event'] == 'started']
    assert len(starts) == 2 and starts[0]['run_id'] != starts[1]['run_id']
    for i, start in enumerate(starts):
        assert start['model_sha256'] == 'd' * 64
        run = [r for r in rows if r.get('run_id') == start['run_id']]
        samples = [r for r in run if r['event'] == 'policy_sample']
        assert [r['step_index'] for r in samples] == [0, 1]
        assert run[-1]['event'] == 'finished'
        assert samples[0]['cube_visible'] and not samples[1]['cube_visible']
        assert samples[1]['cube_age_s'] == pytest.approx(.05)
        assert samples[1]['cube_seq'] != samples[1]['frame_seq']
        for k, sample in enumerate(samples):
            assert sample['real'] is real and sample['model_sha256'] == start['model_sha256']
            assert sample['model'] == start['model'] and sample['fk_stamp_ns'] > 0
            assert sample['cube_xy'] == [.30, -.04] and sample['cube_yaw_rad'] == .73
            np.testing.assert_array_equal(sample['observation'], rig.model.predict.call_args_list[i * 2 + k].args[0])
            np.testing.assert_array_equal(sample['action'], rig.model.predict.return_value[0])
            np.testing.assert_array_equal(sample['q'], rig.q)
            np.testing.assert_array_equal(sample['fk'], rig.fk)
            assert len(sample['centre']) == 3 and len(sample['ik_solution']) == 5
            commands = [r for r in run if r['event'] in ('published', 'planned') and r['step_index'] == k]
            assert len(commands) == 1
            assert (sample['policy_target'] != sample['target']) == (real and k == 1)
            for sent in commands:
                assert sent['event'] == ('published' if real else 'planned')
                assert all(sent[key] == value for key, value in sample['target'].items())
                if real:
                    assert any(r['event'] == 'ik_feedback' and r['ok'] and r['stamp_ns'] == sent['stamp_ns']
                               for r in run)
    public = [json.loads(call.args[0].data) for call in status.publish.call_args_list]
    assert any(r['event'] == 'step' for r in public)
    assert all(r['event'] not in ('policy_sample', 'ik_feedback') and 'observation' not in r for r in public)


def test_compensated_target_rechecks_joint_step_and_falls_back(rig, monkeypatch):
    from robot import adapter
    t = rig.trial
    t.start()
    t.step()
    initial = t.output()
    solved = []

    def overshoot(seed, xyz, pitch, roll):
        solved.append(xyz.copy())
        result = solve(seed, initial.frame_xyz, pitch, roll=roll)
        if not np.array_equal(xyz, initial.frame_xyz):
            result[0] = seed[0] + t.single.max_joint_step + .01
        return result

    monkeypatch.setattr(adapter, 'solve', overshoot)
    command, lag = runner.single_lag_target(t.arm, initial, rig.fk, rig.q, rig.fk, np.ones(3)*.005)
    assert len(solved) == 3 and command == initial
    np.testing.assert_array_equal(lag, np.zeros(3))
    monkeypatch.setattr(adapter, 'solve', lambda *args, **kwargs: rig.q[:5] + .25)
    with pytest.raises(ValueError, match='wrist command'):
        runner.single_lag_target(t.arm, initial, rig.fk, rig.q, None, np.zeros(3))


def test_runtime_cannot_load_legacy_checkpoint():
    with pytest.raises(ValueError, match='single policy'):
        single_runtime.load_single_model(CONFIG.parent / 'policies/policy_final.zip', read_yaml(CONFIG))


def test_rejects_incompatible_model_before_motion(monkeypatch):
    cfg = read_yaml(CONFIG)
    path = CONFIG.parent / 'policies/policy_final.zip'
    manifest = Mock()
    monkeypatch.setattr(single_runtime, 'validate_manifest', manifest)
    model = SimpleNamespace(action_space=SimpleNamespace(shape=(2,)),
                            observation_space=SimpleNamespace(shape=(12,)))
    loader = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, 'stable_baselines3', SimpleNamespace(SAC=SimpleNamespace(load=loader)))
    with pytest.raises(ValueError, match='requires observation'):
        single_runtime.load_single_model(path, cfg)
    manifest.assert_called_once_with(path, cfg)


@pytest.mark.parametrize('options', [['--mode', 'manual'], ['--mode', 'policy'],
                                      ['--mode', 'policy', '--model', 'test.zip', '--hover'],
                                      ['--mode', 'policy', '--model', 'test.zip', '--from-current',
                                       '--ready-pose', 'r.yaml']])
def test_cli_rejects_incompatible_modes_before_ros(monkeypatch, options):
    run = Mock()
    monkeypatch.setattr(runner, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['robot.control', '--single-policy', *options])
    with pytest.raises(SystemExit):
        control.main()
    run.assert_not_called()
