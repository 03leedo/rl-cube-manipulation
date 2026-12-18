"""Run the user-facing startup check on a PC clock behind the Jetson, with no motors."""
import json
import sys
from types import SimpleNamespace as Msg
from unittest.mock import patch

import numpy as np
import pytest

from robot import control, preflight, ready, runner
from robot.adapter import JOINTS, Arm, forward_matrix
from tests.fake_arm import ROOT
from tests.test_ros_transport import Joints, Pose, VirtualCube


@pytest.mark.parametrize('start_option', ['--configured-ready', '--start-here', None])
def test_preflight_reads_only_and_solves_first_policy_goal(monkeypatch, capsys, start_option):
    listeners, published = {}, []
    now = [0.]
    q = (np.array([2059, 997, 3092, 2493, 2954, 2451]) - 2048) * np.pi / 2048
    if start_option is None:
        q[5] = .31  # Preview opening from the grasp band without publishing a command.
    if start_option == '--start-here':
        # 12/18 --start-here: 손으로 정책 자세(기울기 0.56, 접근 높이)에 맞춰 둔 팔
        arm = Arm(runner.read_yaml(ROOT / 'config.yaml'))
        arm.configure_policy()
        posture, _ = ready.policy_goal(arm, q, None)
        q = np.r_[posture[:5], q[5]]
    xyz = forward_matrix(q[:5])[:3, 3]
    cube = VirtualCube(runner.read_yaml(ROOT / 'config.yaml'), None)

    class Node:
        def __init__(self, name):
            self.i = 0

        def create_publisher(self, kind, topic, depth):
            assert topic == '/g15/status'
            return Msg(publish=lambda m: published.append(json.loads(m.data)))

        def create_subscription(self, kind, topic, callback, depth):
            listeners[topic] = callback

        def count_publishers(self, topic):
            return int(topic in listeners or topic == '/joint_targets')

        def count_subscribers(self, topic):
            return 1

        def spin(self, timeout_sec):
            self.i += 1
            now[0] = self.i / 50.
            ns = 5_000_000_000 + self.i * 20_000_000
            stamp = Msg(sec=ns // 10**9, nanosec=ns % 10**9)
            pose = Pose()
            pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = xyz
            msg = Joints()
            msg.name, msg.position, msg.header.stamp = JOINTS, q, stamp
            listeners['/joint_states'](msg)
            listeners['/ee_pose'](pose)
            if self.i % 3 == 0:
                listeners['/g15/cube_observation'](Msg(data=cube.capture(self.i, ns / 1e9 - .09)))

        def destroy_node(self):
            pass

    modules = {
        'rclpy': Msg(init=lambda: None, ok=lambda: True, spin_once=Node.spin, shutdown=lambda: None),
        'rclpy.node': Msg(Node=Node), 'rclpy.clock': Msg(Clock=Msg, ClockType=Msg),
        'geometry_msgs.msg': Msg(PoseStamped=Pose), 'sensor_msgs.msg': Msg(JointState=Joints),
        'std_msgs.msg': Msg(Bool=Msg, Float32=Msg, String=Msg), 'std_srvs.srv': Msg(Trigger=Msg),
    }
    for key, mod in modules.items():
        monkeypatch.setitem(sys.modules, key, mod)
    clock = Msg(monotonic=lambda: now[0])
    monkeypatch.setattr(runner, 'time', clock)
    monkeypatch.setattr(preflight, 'time', clock)
    options = [start_option] if start_option else []
    monkeypatch.setattr(sys, 'argv', ['robot.control', '--mode', 'policy', '--check-start', *options,
                                     '--model', 'policies/grasp_place_sac/policy_final.zip'])
    control.main()
    output = capsys.readouterr().out
    assert '점검 통과' in output
    assert ('시작 시 집게가 열립니다' in output) == (start_option is None)
    if start_option is None:
        goal, result = published
        assert goal['event'] == 'from_current_goal'
        assert result['event'] == 'preflight' and result['gripper_rad'] == .31
        assert result['ready_gripper_rad'] == .63
        assert result['ready_points'] > 1 and 'LOWER_RELEASE' in result['policy_phases']
        return
    if start_option == '--start-here':
        here, result = published
        assert here['event'] == 'start_here' and result['ready_points'] == 0
        assert np.isfinite(result['first_wrist_xyz_m']).all()
        return
    # The folded 12/16 ready pose cannot start the policy at tool pitch 0.56:
    # the check re-solves it at that pitch (as the real start does) before the first target.
    realigned, result = published
    assert realigned['event'] == 'ready_goal_realigned'
    assert now[0] >= 2 and result['event'] == 'preflight'
    assert result['ready_points'] > 1
    assert result['max_cube_age_ms'] >= 90 and result['max_cube_rx_ms'] < 90
    assert 'ALIGN_DESCEND' in result['policy_phases']
    assert np.isfinite(result['first_wrist_xyz_m']).all()


def run_camera_check(monkeypatch, pattern):
    """50 Hz arm feedback and 10 Hz camera, no ROS or motor publishers."""
    tick = 0
    clock = Msg(monotonic=lambda: tick / 50.)
    monkeypatch.setattr(runner, 'time', clock)
    monkeypatch.setattr(preflight, 'time', clock)
    model = 'policies/grasp_place_sac/policy_final.zip'
    args = Msg(mode='policy', check_start=True, from_current=True, prepare_first=False,
               open_empty_gripper=True, real=False, model=model, config='config.yaml')
    cfg = runner.policy_config(runner.read_yaml(args.config), args.config, model)
    with patch.object(runner, 'load_policy', return_value=lambda *_: np.zeros(2)):
        trial = runner.Trial(args, cfg, lambda *a, **kw: None, ros_now_s=clock.monotonic)
    q = np.array(cfg['real']['ready_joint_positions_rad'])
    fk = forward_matrix(q[:5])[:3, 3]
    inputs = {'/joint_states', '/ee_pose', '/g15/cube_observation', '/joint_targets', '/g15/ik_status'}
    node = Msg(count_publishers=lambda t: int(t in inputs), count_subscribers=lambda _: 1)

    def spin(node, timeout_sec):
        nonlocal tick
        tick += 1
        trial.receive('joints', lambda: q)
        trial.receive('fk', lambda: fk)
        period = 5
        if tick % period:
            return
        i = tick // period
        packet = dict(seq=i, frame_id='base_link', capture_stamp_sec=clock.monotonic() - .02,
                      valid=True, confidence=.9, x_m=.29 + .0001 * i, y_m=0., yaw_rad=0.)
        change = pattern(i)
        if change is not None:
            trial.receive_cube(json.dumps({**packet, **change}))

    result = preflight.check_start(node, trial, Msg(ok=lambda: True, spin_once=spin))
    assert trial.started is None
    return clock.monotonic(), result


@pytest.mark.parametrize('reason', ['no_target', 'unreliable_face'])
def test_intermittent_detection_uses_newest_valid_position(monkeypatch, reason):
    # The 21st frame falls on the first possible completion time and is missing.
    elapsed, result = run_camera_check(monkeypatch, lambda i:
        dict(valid=False, reason=reason) if i in (11, 21) else {})
    assert elapsed == pytest.approx(2.2)
    assert result['cube_xy_m'][0] == pytest.approx(.2922)
    assert result['cube_total_frames'] - result['cube_valid_frames'] == 2


def test_preflight_ratio_counts_frames_not_callbacks(monkeypatch):
    elapsed, result = run_camera_check(monkeypatch, lambda i:
        dict(valid=False, reason='no_target') if i % 5 == 0 else {})
    assert elapsed == pytest.approx(2.1)
    assert (result['cube_valid_frames'], result['cube_total_frames']) == (16, 20)


@pytest.mark.parametrize('pattern', [
    lambda i: dict(valid=False, reason='no_target') if i % 3 == 0 else {},
    lambda i: dict(valid=False, reason='unreliable_face') if i >= 21 else {},
    lambda i: dict(valid=False, reason='invalid_detection') if i % 10 == 0 else {},
    lambda i: dict(valid=False, reason='no_target', seq=i-1) if i % 10 == 0 else {},
    lambda i: dict(valid=False, reason='no_target', capture_stamp_sec=0.) if i % 10 == 0 else {},
    lambda i: dict(session_id=str(i // 10)),
    lambda i: None if i >= 10 else {},
    lambda i: dict(valid=False, reason='no_target'),
])
def test_unstable_or_invalid_stream_cannot_pass_preflight(monkeypatch, pattern):
    with pytest.raises(ValueError, match='preflight: no stable'):
        run_camera_check(monkeypatch, pattern)


def test_preflight_misses_cannot_extend_last_valid_capture(monkeypatch):
    # Two misses at 10 Hz would leave a 320 ms old reading before the next arrival.
    elapsed, _ = run_camera_check(monkeypatch, lambda i:
        dict(valid=False, reason='no_target') if i in (10, 11) else {})
    assert elapsed == pytest.approx(3.2)


@pytest.mark.parametrize('topic,count', [('/target_pose', 1), ('/safety/torque_enable', 1),
                                         ('/joint_states', 2), ('/g15/ik_status', 0)])
def test_missing_or_conflicting_graph(topic, count):
    inputs = {'/joint_states', '/ee_pose', '/g15/cube_observation', '/joint_targets', '/g15/ik_status'}
    node = Msg(count_publishers=lambda t: count if topic == t else int(t in inputs),
               count_subscribers=lambda t: 1)
    with pytest.raises(ValueError, match=topic):
        preflight.check_graph(node, runner.read_yaml(ROOT / 'config.yaml'))


def test_check_cannot_be_combined_with_motion_or_services():
    for opt in ('--real', '--dry-run', '--prepare-first'):
        with patch.object(sys, 'argv', ['robot.control', '--mode', 'policy', '--check-start',
                                       '--model', 'model.zip', opt]), patch('robot.runner.run') as run:
            with pytest.raises(SystemExit):
                control.main()
            run.assert_not_called()


def test_silent_graph_exits_with_diagnostic(monkeypatch):
    now = [0.]
    node = Msg(count_publishers=lambda _: 0, count_subscribers=lambda _: 0)
    ros = Msg(ok=lambda: True, spin_once=lambda *a, **kw: now.__setitem__(0, now[0] + .02))
    monkeypatch.setattr(preflight, 'time', Msg(monotonic=lambda: now[0]))
    with pytest.raises(ValueError, match='/joint_states.*no subscriber'):
        preflight.check_start(node, Msg(cfg=runner.read_yaml(ROOT / 'config.yaml')), ros)
    assert 10. <= now[0] < 10.03


@pytest.mark.parametrize('extra,expected', [
    ([], dict(from_current=True, prepare_first=True, start_here=False)),
    (['--start-here'], dict(from_current=False, prepare_first=False, start_here=True)),
    (['--configured-ready'], dict(from_current=False, prepare_first=False, start_here=False)),
    (['--configured-ready', '--prepare-first'], dict(from_current=False, prepare_first=True)),
])
def test_policy_defaults_to_from_current(extra, expected):
    with patch.object(sys, 'argv', ['robot.control', '--mode', 'policy', '--real', '--model', 'm.zip', *extra]), \
            patch('robot.runner.run') as run:
        control.main()
    args = run.call_args.args[0]
    assert {k: getattr(args, k) for k in expected} == expected


@pytest.mark.parametrize('options,expected', [
    (['--mode', 'ready', '--real'], True),
    (['--mode', 'manual', '--real'], False),
    (['--mode', 'policy', '--model', 'm.zip', '--dry-run'], True),
    (['--mode', 'policy', '--model', 'm.zip', '--real', '--start-here'], False),
    (['--mode', 'policy', '--model', 'm.zip', '--check-start', '--start-here'], False),
    (['--mode', 'policy', '--model', 'm.zip', '--real', '--configured-ready'], False),
    (['--mode', 'policy', '--model', 'm.zip', '--real', '--prepare-first'], True),
    (['--mode', 'policy', '--model', 'm.zip', '--check-start', '--no-open-empty-gripper'], False),
    (['--mode', 'policy', '--model', 'm.zip', '--real', '--open-empty-gripper'], True),
])
def test_auto_open_only_for_ready_paths(options, expected):
    with patch.object(sys, 'argv', ['robot.control', *options]), patch('robot.runner.run') as run:
        control.main()
    assert run.call_args.args[0].open_empty_gripper is expected


@pytest.mark.parametrize('angle,extra,error', [
    (.20, [], None),
    (.472466, [], None),
    (.20, ['--no-open-empty-gripper'], 'empty open gripper required'),
    (.23, [], None),
    (.31, [], None),
    (.31, ['--no-open-empty-gripper'], 'empty open gripper required'),
    (.36, [], None),
    (.579, [], None),
    (.58, [], None),
    (.62, [], None),
    (.70, [], None),
])
def test_policy_start_with_measured_gripper(angle, extra, error):
    model = 'policies/grasp_place_sac/policy_final.zip'
    argv = ['robot.control', '--mode', 'policy', '--model', model, '--real', *extra]
    with patch.object(sys, 'argv', argv), patch('robot.runner.run') as run:
        control.main()
    args = run.call_args.args[0]
    cfg = runner.policy_config(runner.read_yaml(args.config), args.config, model)
    with patch('robot.runner.load_policy', return_value=None):
        trial = runner.Trial(args, cfg, lambda *a, **kw: None)
    q = np.array(cfg['real']['ready_joint_positions_rad'])
    q[5] = angle
    trial.receive('joints', lambda: q)
    trial.receive('fk', lambda: forward_matrix(q[:5])[:3, 3])
    if error:
        with pytest.raises(ValueError, match=error):
            trial.start()
        assert trial.output() is None
        return
    trial.start()
    if angle >= trial.arm.open_threshold():
        assert trial.opening_end == -1
        assert all(point[5] == angle for point, _ in trial.path)
    else:
        assert trial.opening_end > 0
        opening = trial.path[:trial.opening_end + 1]
        assert opening[0][1].gripper_rad == angle
        assert opening[-1][1].gripper_rad == trial.arm.grip_angle(True)
        assert np.all(np.diff([point[5] for point, _ in opening]) > 0)
        for point, target in opening:
            np.testing.assert_array_equal(point[:5], q[:5])
            assert target.gripper_rad == point[5]


@pytest.mark.parametrize('extra', [['--from-current'], ['--prepare-first'], ['--configured-ready']])
def test_start_here_excludes_other_start_options(extra):
    with patch.object(sys, 'argv', ['robot.control', '--mode', 'policy', '--real', '--model', 'm.zip',
                                   '--start-here', *extra]), patch('robot.runner.run') as run:
        with pytest.raises(SystemExit):
            control.main()
        run.assert_not_called()
