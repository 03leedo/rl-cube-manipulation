"""Exercise the real PC and IK callbacks on an in-process ROS-shaped bus."""
from collections import defaultdict
import csv
import importlib
import json
import math
import sys
from types import SimpleNamespace as Msg
import unittest
from unittest.mock import patch

import numpy as np
import pytest

import tempfile
from pathlib import Path

import yaml

from robot.adapter import JOINTS, PACKAGE, bottom_inside, policy_config, read_yaml
from robot.runner import run
from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import heading
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix
from tests.fake_arm import ROOT, VirtualSTS



FULL_MODEL = 'policies/xyz_sac/policy_final.zip'

BASELINE_REAL = dict(
    controller_tolerance_overrides=None, grasp_gripper_range_rad=[0.26, 0.36],
    gripper_frame_to_grasp_center=[-0.0165, 0.0, -0.01], hold_occlusion_grace_s=None,
    joint_tolerance_rad=0.01, occlusion_hold_s=2.5, place_correction_xy_m=None, ready_abort_rad=None,
    ready_joint_positions_rad=[-0.050621366, -1.072252571, 0.852893318, 1.219514726, 1.507903114, 0.630466104],
    ready_settle_samples=None, ready_speed_fraction=None, ready_tolerance_rad=0.05,
    self_align_grasp=None, self_align_heading_rad=None, tool_pitch_rad=0.9599310885968813,
    xy_lag_gain=None)

class Pose:
    def __init__(self):
        self.header = Msg()
        self.pose = Msg(position=Msg(), orientation=Msg(x=0., y=0., z=0., w=0.))


class Joints:
    def __init__(self):
        self.header = Msg()


class VirtualCube:
    """Ideal contact and release driven by measured ticks, independent of trial phase."""
    def __init__(self, cfg, contact_rad, placement=None):
        if placement is None:
            log = ROOT / 'records/hold_ece3_l72/policy_check.json'
            placement = json.loads(log.read_text(encoding='utf-8'))['placement']
        self.xy = np.array([placement['x_m'], placement['y_m']])
        self.yaw = placement['yaw_rad']
        self.contact_rad = contact_rad
        self.surface = cfg['model']['surface_z_m']
        self.bottom = self.surface
        self.max_lift = 0.
        self.attached = False
        self.cfg = cfg

    def follow(self, sim):
        q = sim.bus.read_positions()
        if self.contact_rad is None or q[5] > self.contact_rad:
            self.attached = False
            self.bottom = self.surface
            return
        frame = forward_matrix(q[:5])
        rotation = frame[:3, :3]
        # Use the simulation geometry to check the actual adapter transform.
        x, y, z = self.cfg['model']['grasp_center_offset_m']
        centre = frame[:3, 3] + rotation @ [-z, y, x]
        angle = heading(rotation, [-1., 0., 0.])
        if not self.attached:
            control = self.cfg['control']
            if (math.dist(centre[:2], self.xy) > control['xy_tolerance_m']
                    or abs(centre[2] - control['grasp_height_m']) > control['z_tolerance_m']
                    or abs(math.remainder(angle - self.yaw, math.pi / 2)) > control['yaw_tolerance_rad']):
                return
            self.attached = True
            self.delta = self.xy - centre[:2]
            self.grasp_z = centre[2]
            self.initial_yaw = self.yaw
            self.initial_angle = angle
        # Obstruction limits measured closure only. Leave the commanded tick intact.
        sim.reg[6][56] = sim.bus.rad_to_tick('gripper', self.contact_rad)
        turn = angle - self.initial_angle
        c, s = math.cos(turn), math.sin(turn)
        self.xy = centre[:2] + np.array([[c, -s], [s, c]]) @ self.delta
        self.yaw = self.initial_yaw + turn
        lift = max(0., centre[2] - self.grasp_z)
        self.bottom = self.surface + lift
        self.max_lift = max(self.max_lift, lift)

    def capture(self, seq, stamp):
        return json.dumps(dict(seq=seq, capture_stamp_sec=stamp, frame_id='base_link',
                               valid=True, confidence=.9, x_m=self.xy[0], y_m=self.xy[1],
                               yaw_rad=self.yaw))


class TransportTests(unittest.TestCase):
    def exercise(self, real, mode='manual', *, contact_rad=None, auto_enable=True, model=None,
                 disconnect=False, placement=None):
        listeners, messages = defaultdict(list), defaultdict(list)
        services, timers = {}, defaultdict(list)
        emitted = []
        stamp = Msg(sec=7, nanosec=5)
        elapsed_ms = 0

        class Node:
            def __init__(self, name):
                self.name = name

            def create_subscription(self, kind, topic, callback, depth):
                listeners[topic].append(callback)

            def create_publisher(self, kind, topic, depth):
                def publish(message):
                    messages[topic].append(message)
                    for callback in listeners[topic]:
                        callback(message)
                return Msg(publish=publish)

            def create_timer(self, period, callback, **options):
                timers[self.name].append(callback)

            def create_service(self, kind, topic, callback):
                services[topic] = callback

            def declare_parameter(self, key, default):
                return Msg(value=default)

            def count_publishers(self, topic):
                return 1

            def get_clock(self):
                # PC intentionally runs five seconds behind the Jetson.
                ns = (7000 if self.name == 'g15_control' else 12000) * 10**6 + elapsed_ms * 10**6 + 5
                stamp = Msg(sec=ns // 10**9, nanosec=ns % 10**9)
                return Msg(now=lambda: Msg(nanoseconds=ns, to_msg=lambda: stamp))

            def get_logger(self):
                return Msg(info=emitted.append, warning=emitted.append, error=emitted.append)

            def destroy_node(self):
                pass

        q = [0., -.5, .9, .6, 0., .8]
        # These replays were validated with the simulation-matched real section.
        # The 12/16 hardware tuning (folded ready pose, flat hand-posed grasp, place
        # trim) is checked on the arm; pin the earlier values here.
        cfg = read_yaml(ROOT / 'config.yaml')
        cfg['real'].update(BASELINE_REAL)
        handle = tempfile.NamedTemporaryFile('w', suffix='.yaml', dir=ROOT, delete=False)
        with handle:
            yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
        config = Path(handle.name)
        self.addCleanup(config.unlink)
        cfg = read_yaml(config)
        args = Msg(mode=mode, config=config, real=real, record=None,
                   model=ROOT / (model or cfg['real']['model_path']), prepare_first=mode == 'policy',
                   delta=(.002, 0, 0), roll_delta=0, grip='hold')
        cfg = policy_config(cfg, config, args.model)

        def replay(node, ik):
            nonlocal elapsed_ms
            package = 'ros2_ws.src.week06_ee_control.week06_ee_control.'
            driver = importlib.import_module(package + 'arm_driver').ArmDriver(sim.bus)
            importlib.import_module(package + 'fk_solver').FKSolver()
            step, publish, _, watchdog = timers[node.name]
            start = '/g15/start' if args.prepare_first else '/g15/ready/start'
            initial = sim.read_all_positions()
            assert not sim.packets
            listeners['/safety/torque_enable'][0](Msg(data=True))
            driver._control_step()
            assert driver._torque_enabled, emitted
            assert all(r[42] == initial[m] for m, r in sim.reg.items())
            assert not messages['/joint_targets']
            elapsed_ms = 20
            driver._read_and_publish_state()
            result = services[start](None, Msg())
            assert result.success, result.message
            events = []
            ready_ms = None
            cube = VirtualCube(cfg, contact_rad, placement) if args.prepare_first else None
            frames = {}
            camera_off = occlude_next = False
            first_target = None
            for elapsed_ms in range(30, int(cfg['task']['time_limit_s'] * 1000) + 30, 10):
                if elapsed_ms % 20 == 0:
                    driver._read_and_publish_state()
                if ready_ms is not None and (elapsed_ms - ready_ms) % 50 == 0:
                    # 20 Hz camera, 12/12 Jetson p95 latency rounded up to a 10 ms tick.
                    seq = (elapsed_ms - ready_ms) // 50
                    frames[elapsed_ms + 90] = cube.capture(seq, 12 + elapsed_ms / 1000)
                if not camera_off and elapsed_ms in frames:
                    last_rx_ms = elapsed_ms
                    packet = frames.pop(elapsed_ms)
                    if occlude_next:
                        packet = json.dumps(dict(json.loads(packet), valid=False, reason='no_target'))
                        camera_off = True
                    listeners['/g15/cube_observation'][0](Msg(data=packet))
                if elapsed_ms % 20 == 0:
                    watchdog()
                # Pause both control timers across camera expiry. The last IK
                # response is still fresh, so only the input watchdog can trip.
                if not (disconnect == 'occluded' and camera_off and elapsed_ms - last_rx_ms >= 200):
                    if elapsed_ms % 50 == 0:
                        step()
                    if elapsed_ms % 40 == 0:
                        publish()
                if elapsed_ms % 20 == 0:
                    ik._tick()
                driver._control_step()
                sim.follow()
                if ready_ms is not None:
                    cube.follow(sim)
                for msg in messages['/g15/status'][len(events):]:
                    event = json.loads(msg.data)
                    events.append(event)
                    if event['event'] == 'ready_reached':
                        ready_ms = elapsed_ms
                    if disconnect and event.get('phase') == 'TRANSPORT':
                        if disconnect == 'occluded':
                            occlude_next = True
                        else:
                            camera_off = True
                    if event['event'] == 'published' and ready_ms is not None and first_target is None:
                        assert events[-2]['event'] == 'step'
                        first_target = messages['/joint_targets'][-1].position
                        assert driver._target == first_target
                        assert sim.reg[6][42] == sim.bus.rad_to_tick('gripper', first_target[5])
                if ready_ms is None or elapsed_ms <= ready_ms:
                    assert sim.reg[6][42] == initial[6]  # no extra gripper motion
                if events[-1]['event'] == 'finished':
                    break
            assert events[0]['points'] == 151
            assert len(messages['/joint_targets']) >= 151, (events[-3:], emitted[-3:])
            assert all(json.loads(m.data)['ok'] for m in messages['/g15/ik_status'])
            assert not messages['/safety/torque_enable']
            if disconnect:
                # No new frames, even though FK, gripper and IK feedback continue.
                assert camera_off and cube.attached
                if disconnect == 'occluded':
                    assert 'cube_stream_timeout' in events[-1]['reason'], events[-3:]
                    timeout_ms = cfg['real']['cube_stream_timeout_s'] * 1000
                else:
                    # The last visible image was already 90 ms old on receipt.
                    assert 'stale cube' in events[-1]['reason'], events[-3:]
                    timeout_ms = cfg['real']['observation_timeout_s'] * 1000 - 90
                assert timeout_ms <= elapsed_ms - last_rx_ms <= timeout_ms + 20
                count = len(messages['/joint_targets'])
                step()
                publish()
                ik._tick()
                assert len(messages['/joint_targets']) == count
            elif args.prepare_first:
                assert first_target is not None, (events[-3:], emitted[-3:])
                assert first_target[5] == cfg['real']['gripper_open_rad']
                self.check_policy_replay(cfg, events, cube)
            else:
                assert not listeners['/g15/cube_observation']
                assert events[-1]['reason'] == 'ready_reached' and events[-1]['success'], events[-1]
                np.testing.assert_allclose(sim.bus.read_positions()[:5],
                                           cfg['real']['ready_joint_positions_rad'][:5], atol=.01)
            listeners['/safety/torque_enable'][0](Msg(data=False))
            driver._control_step()
            assert all(r[40] == 0 for r in sim.reg.values())

        def spin(node):
            module = importlib.import_module(
                'ros2_ws.src.week06_ee_control.week06_ee_control.ik_solver')
            ik = module.IKSolver()
            if mode != 'manual':
                with patch('time.monotonic', side_effect=lambda: elapsed_ms / 1000):
                    return replay(node, ik)
            mkpub = lambda topic: node.create_publisher(None, topic, 10)
            joints = Joints()
            joints.header.stamp, joints.name, joints.position = stamp, JOINTS, q
            pose = Pose()
            pose.header.stamp, pose.header.frame_id = stamp, 'base_link'
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = forward_matrix(q)[:3, 3]
            mkpub('/ee_pose').publish(pose)
            mkpub('/joint_states').publish(joints)
            # No camera or ready pose is required for a bounded manual jog.
            step, publish, monitor, watchdog = timers[node.name]
            watchdog()
            publish()
            self.assertFalse(messages['/target_pose'])
            self.assertTrue(services['/g15/start'](None, Msg()).success)
            mkpub('/g15/cube_observation').publish(Msg(data='{"valid": false}'))
            step()
            publish()
            monitor()
            if real:
                # A different wrist arriving before the solver tick cannot be
                # combined with a previously committed pose and gripper.
                ik._on_wrist(Msg(data=.5))
                ik._tick()
                self.assertFalse(messages['/joint_targets'])
                ik._on_wrist(Msg(data=0.))
                ik._tick()
                target, = messages['/joint_targets']
                self.assertEqual(target.name, JOINTS)
                self.assertEqual(len(target.position), 6)
                self.assertAlmostEqual(target.position[-1], .8)
                self.assertTrue(json.loads(messages['/g15/ik_status'][-1].data)['ok'])
                ik._tick()
                self.assertEqual(len(messages['/joint_targets']), 1)
            else:
                self.assertTrue(any(json.loads(m.data)['event'] == 'planned' for m in messages['/g15/status']))
                for topic in ('/target_pose', '/gripper_open', '/g15/wrist_roll_target',
                              '/g15/command_cycle', '/joint_targets', '/safety/torque_enable'):
                    self.assertFalse(messages[topic], topic)
            self.assertTrue(services['/g15/stop'](None, Msg()).success)
            count = len(messages['/target_pose'])
            publish()
            self.assertEqual(len(messages['/target_pose']), count)

        modules = {
            'rclpy': Msg(init=lambda: None, ok=lambda: True, spin=spin, shutdown=lambda: None),
            'rclpy.node': Msg(Node=Node),
            'rclpy.clock': Msg(Clock=Msg, ClockType=Msg(STEADY_TIME=1)),
            'geometry_msgs.msg': Msg(PoseStamped=Pose), 'sensor_msgs.msg': Msg(JointState=Joints),
            'std_msgs.msg': Msg(Bool=Msg, Float32=Msg, String=Msg), 'std_srvs.srv': Msg(Trigger=Msg),
            'ament_index_python.packages': Msg(get_package_share_directory=lambda name: str(PACKAGE)),
        }
        with pytest.MonkeyPatch.context() as monkeypatch:
            if mode != 'manual':
                sim = VirtualSTS(monkeypatch, auto_enable=auto_enable)
            # Restore ROS imports only. Unloading SAC's native dependencies
            # (notably cv2) after a run breaks subsequent tests in this process.
            for name, module in modules.items():
                monkeypatch.setitem(sys.modules, name, module)
            package = importlib.import_module('ros2_ws.src.week06_ee_control.week06_ee_control')
            nodes = ('arm_driver', 'fk_solver', 'ik_solver')
            for node in nodes:
                monkeypatch.delitem(sys.modules, f'{package.__name__}.{node}', raising=False)
                monkeypatch.delattr(package, node, raising=False)
            try:
                run(args)
            finally:
                for node in nodes:
                    sys.modules.pop(f'{package.__name__}.{node}', None)
                    vars(package).pop(node, None)

    @staticmethod
    def check_policy_replay(cfg, events, cube):
        sequence = [e for e in events if e['event'] != 'published']
        assert [e['event'] for e in sequence[:5]] == [
            'ready_plan', 'started', 'ready_reached', 'policy_started', 'step']
        full = cfg['control'].get('policy_mode') == 'full'
        expected = (['APPROACH', 'CLOSE', 'LIFT', 'TRANSPORT'] if full
                    else cfg['control'].get('policy_phases', ['APPROACH', 'TRANSPORT']))
        if full and cfg['observation']['version'] == 'g15_xyz_grip_yaw_all_v2':
            expected = expected + ['LOWER_RELEASE', 'RETREAT', 'HOLD']
        assert sequence[1]['policy_phases'] == expected
        # The first post-arrival image needs one frame period plus delivery time.
        assert sequence[3]['monotonic_s'] - sequence[2]['monotonic_s'] >= .14 - 1e-9
        steps = [e for e in sequence if e['event'] == 'step']
        phases = list(dict.fromkeys(e['phase'] for e in steps))
        end = events[-1]
        assert end['event'] == 'finished', events[-3:]
        print(f"contact={cube.contact_rad} ready={sequence[2]['monotonic_s']:.2f}s "
              f"elapsed={end['elapsed_s']:.2f}s result={end['reason']} "
              f"lift={cube.max_lift * 1000:.1f}mm xy_mm={np.round(cube.xy * 1000, 2)} "
              f"phases={phases}")
        assert not cube.attached and cube.bottom == cube.surface
        if cube.contact_rad is None:
            assert not end['success'] and end['reason'] == 'phase_timeout:CLOSE'
            assert phases == ['APPROACH', 'ALIGN_DESCEND', 'CLOSE']
            assert cube.max_lift == 0
            return
        assert end['success'], events[-3:]
        assert end['elapsed_s'] <= cfg['task']['time_limit_s']
        stages = [p for p in cfg['observation']['stage_order'] if not (full and p == 'ALIGN_DESCEND')]
        assert phases == stages
        retreat = next(e for e in steps if e['phase'] == 'RETREAT')
        assert end['monotonic_s'] - retreat['monotonic_s'] >= cfg['task']['hold_time_s'] - 1e-9
        for phase in (['APPROACH', 'TRANSPORT'] if full else expected):
            assert any(np.linalg.norm(e['action_xy']) > 0 for e in steps if e['phase'] == phase)
        assert cube.max_lift >= cfg['task']['lift_min_height_m']
        assert bottom_inside(cube.xy, cube.yaw, cfg['task'])

    def test_dry_run_has_no_motor_publishers(self):
        self.exercise(False)

    def test_real_transport_joins_cycle_and_publishes_six_joints(self):
        self.exercise(True)

    def test_logged_pose_to_ready_without_vision(self):
        self.exercise(True, mode='ready')

    def test_logged_pose_through_ready_to_deployed_sac(self):
        # Three manual contact measurements from records/g15_arm_measurements_20261212.md.
        for contact, auto in ((.312932, True), (.309864, False), (.305262, True)):
            with self.subTest(contact=contact, auto_enable=auto):
                self.exercise(True, mode='policy', contact_rad=contact, auto_enable=auto)

    def test_policy_cannot_lift_without_contact(self):
        self.exercise(True, mode='policy', contact_rad=None)

    def test_logged_pose_through_ready_to_descend_policy(self):
        self.exercise(True, mode='policy', contact_rad=.309864,
                      model='policies/descend_ftpc_n_s12/policy.zip')

    def test_logged_pose_through_ready_to_fine_xy_policy(self):
        self.exercise(True, mode='policy', contact_rad=.309864,
                      model='policies/descend_xy_sac/policy_final.zip')

    def test_logged_pose_through_ready_to_grasp_place_policy(self):
        # SAC decides the descent and the place XY; ready path and safety checks unchanged.
        self.exercise(True, mode='policy', contact_rad=.309864,
                      model='policies/grasp_place_sac/policy_final.zip')

    def test_logged_pose_through_ready_to_xyz_policy(self):
        # SAC가 매 step XYZ를 정하고 집게·손목은 규칙(강의 Week 11~12 구성). 준비 자세·안전 검사는 그대로.
        self.exercise(True, mode='policy', contact_rad=.309864, model=FULL_MODEL)

    def test_seed9_through_ready_to_descend_policy(self):
        with (ROOT / 'records/eval_e7d2820_072620/trials.csv').open(encoding='utf-8') as log:
            row = next(r for r in csv.DictReader(log) if int(r['seed']) == 9)
        pose = {key: float(row['initial_' + key]) for key in ('x_m', 'y_m', 'yaw_rad')}
        self.exercise(True, mode='policy', contact_rad=.309864, placement=pose,
                      model='policies/descend_ftpc_n_s12/policy.zip')

    def test_seed9_through_ready_to_xyz_policy(self):
        with (ROOT / 'records/eval_e7d2820_072620/trials.csv').open(encoding='utf-8') as log:
            row = next(r for r in csv.DictReader(log) if int(r['seed']) == 9)
        pose = {key: float(row['initial_' + key]) for key in ('x_m', 'y_m', 'yaw_rad')}
        self.exercise(True, mode='policy', contact_rad=.309864, placement=pose, model=FULL_MODEL)

    def test_disconnect_during_transport_stops_even_with_gripper_contact(self):
        for case in ('visible', 'occluded'):
            with self.subTest(disconnect=case):
                self.exercise(True, mode='policy', contact_rad=.309864, disconnect=case,
                              model='policies/descend_ftpc_n_s12/policy.zip')
