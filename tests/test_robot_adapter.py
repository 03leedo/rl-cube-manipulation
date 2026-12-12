"""Offline integration with synthetic measurements. No ROS or motor access."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from learning.env import Contacts, CubePose, SuccessConfig, SuccessTracker, build_observation
from robot.adapter import Arm, bottom_inside, cube_packet, read_yaml
from robot.control import Phase
from robot.runner import Trial
from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import (
    check_workspace, heading, solve,
)
from ros2_ws.src.week06_ee_control.week06_ee_control.kinematics import forward_matrix

CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'


class RobotAdapterTests(unittest.TestCase):
    def setUp(self):
        # Sensor freshness uses simulated time so host load cannot expire a sample.
        clock = patch('robot.runner.time', monotonic=lambda: 100.0)
        clock.start()
        self.addCleanup(clock.stop)
        self.cfg = read_yaml(CONFIG)
        # Synthetic fixtures only. Deliberately use a goal inside the course FK limits.
        self.q = np.array([0., -.5, .9, .6, 0., .8])
        self.frame = forward_matrix(self.q)
        self.xyz = self.frame[:3, 3]
        self.cfg['real'].update(ready_joint_positions_rad=self.q.tolist(), joint_tolerance_rad=.01,
                                observation_timeout_s=.2, manual_step_limit_m=.005,
                                manual_roll_limit_rad=.05, gripper_frame_to_grasp_center=[0, 0, 0],
                                wrist_yaw_mapping=[1, 0, 0], surface_z_m=0., tool_pitch_rad=1.,
                                grasp_gripper_range_rad=[.15, .25],
                                gripper_open_rad=None, gripper_closed_rad=None)  # control 값 사용
        self.cfg['control'].update(action_scale_xy_m=.002, approach_height_m=.045,
                                   grasp_height_m=.025, transport_height_m=.055, place_height_m=.025,
                                   xy_tolerance_m=.002, z_tolerance_m=.001, gripper_open_rad=.8,
                                   gripper_closed_rad=0.)
        self.cfg['observation']['error_scale_m'] = .05
        self.cube = dict(seq=1, capture_stamp_sec=100., valid=True, frame_id='base_link',
                         x_m=self.xyz[0]+.01, y_m=self.xyz[1], yaw_rad=heading(self.frame[:3, :3], [1, 0, 0]),
                         confidence=.9, bottom_z_m=0.)
        self.args = SimpleNamespace(config=str(CONFIG), mode='manual', delta=[.002, 0, 0],
                                    roll_delta=0., grip='hold', real=True, model='example.zip')
        self.events = []

    def trial(self):
        trial = Trial(self.args, self.cfg, lambda event, **kw: self.events.append((event, kw)))
        trial.receive('joints', lambda: self.q)
        trial.receive('fk', lambda: self.xyz)
        trial.receive('cube', lambda: self.cube)
        return trial

    def test_manual_holds_before_ack_and_latches_ik_failure(self):
        trial = self.trial()
        self.assertIsNone(trial.output())
        trial.start()
        trial.step()
        np.testing.assert_allclose(trial.output().frame_xyz, self.xyz)
        trial.sent(10)
        trial.feedback(dict(stamp_ns=3, ok=True))
        self.assertIsNone(trial.ack_at)
        trial.feedback(dict(stamp_ns=10, ok=True))
        trial.step()
        np.testing.assert_allclose(trial.output().frame_xyz, self.xyz + self.args.delta)
        trial.sent(11)
        trial.feedback(dict(stamp_ns=11, ok=False, reason='unreachable'))
        self.assertIsNone(trial.output())
        self.assertIn('unreachable', self.events[-1][1]['reason'])

    def test_start_gates_and_invalid_frame(self):
        trial = self.trial()
        self.args.delta = [.1, 0, 0]
        with self.assertRaisesRegex(ValueError, 'step limit'):
            trial.start()
        self.args.delta = [0, 0, 0]
        trial.start()
        # 수동 모드는 큐브를 쓰지 않으므로 잘못된 큐브 패킷에 멈추지 않고 기록만 한다 (#59).
        trial.receive('cube', lambda: cube_packet('{"valid":false}', 1, 100.))
        self.assertIsNotNone(trial.output())
        self.assertEqual(self.events[-1][0], 'cube_rejected')
        # 정책 모드는 그대로 멈추고, 큐브 없이 시작하지 않는다.
        policy = self.policy_start(self.q)
        policy.receive('cube', lambda: cube_packet('{"valid":false}', 1, 100.))
        self.assertIsNone(policy.output())
        with self.assertRaisesRegex(ValueError, 'cube'):
            policy.start()

    def arm_only(self, q):
        """관절 q의 FK로 팔 관측만 넣은 Trial (큐브 관측 없음)."""
        trial = Trial(self.args, self.cfg, lambda event, **kw: self.events.append((event, kw)))
        trial.receive('joints', lambda: q)
        trial.receive('fk', lambda: forward_matrix(q)[:3, 3])
        return trial

    def test_manual_starts_outside_ready_pose_without_cube(self):
        # #59: 수동 이동은 현재 자세에서 5 mm 이내라 준비 자세·큐브 관측 없이도 시작한다.
        q = self.q.copy()
        q[0] += .3                                             # 준비 자세에서 0.3 rad 벗어남 (베이스 회전)
        q[5] = .3                                              # 그리퍼도 닫힌 쪽
        trial = self.arm_only(q)
        trial.start()
        target = trial.output()
        self.assertIsNotNone(target)
        self.assertNotIn('cube', trial.samples)
        trial.step()
        self.assertIsNotNone(trial.started)
        # 큰 이동은 그대로 거부한다
        self.args.delta = [.1, 0, 0]
        with self.assertRaisesRegex(ValueError, 'step limit'):
            self.arm_only(q).start()

    def policy_start(self, q):
        self.args.mode = 'policy'
        with patch('robot.runner.load_policy', return_value=lambda ctl, state: (0, 0)):
            trial = self.arm_only(q)
        trial.receive('cube', lambda: self.cube)
        trial.start()
        return trial

    def ready_warnings(self):
        return [kw['problems'] for event, kw in self.events if event == 'ready_warning']

    def test_policy_starts_anywhere_and_only_warns_outside_ready_pose(self):
        # #59: 준비 자세는 막지 않고 경고만 한다(시작 검사 때문에 못 움직이는 일 방지). 관절별 차이를 알려준다.
        self.cfg['real']['ready_tolerance_rad'] = .10
        q = self.q.copy()
        q[1] += .08
        q[3] -= .09
        self.assertIsNotNone(self.policy_start(q).started)
        self.assertEqual(self.ready_warnings(), [])
        q = self.q.copy()
        q[0] -= .2
        q[1] += .142
        self.assertIsNotNone(self.policy_start(q).started)
        self.assertRegex(self.ready_warnings()[-1], r'shoulder_pan -0\.200.*shoulder_lift \+0\.142.*tolerance 0\.100')

    def test_policy_starts_without_configured_ready_pose(self):
        self.cfg['real']['ready_joint_positions_rad'] = None
        self.assertIsNotNone(self.policy_start(self.q.copy()).started)
        self.assertIn('not set', self.ready_warnings()[-1])

    def test_policy_start_accepts_any_empty_gripper(self):
        # #59: 그리퍼는 열림·빈 닫힘·중간 어디든 시작한다(접근 단계에서 제어기가 연다). 시뮬도 0.2로 닫힌 채 시작.
        # 큐브를 문 채(잡힘 각도 + 잡는 중심 가까이)로는 시작하지 않는다.
        self.cfg['real'].update(gripper_open_rad=.63, gripper_closed_rad=.20, grasp_gripper_range_rad=[.26, .36],
                                gripper_open_tolerance_rad=.05)
        for angle in (.618, .63, -.017, .20, .50):
            q = self.q.copy()
            q[5] = angle
            with self.subTest(angle=angle):
                self.assertIsNotNone(self.policy_start(q).started)
        q = self.q.copy()
        q[5] = .30                                             # 잡힘 범위 + 큐브가 10 mm 앞
        with self.assertRaisesRegex(ValueError, 'grasp'):
            self.policy_start(q)

    def test_ready_tolerance_defaults_to_joint_tolerance(self):
        self.cfg['real'].pop('ready_tolerance_rad', None)
        q = self.q.copy()
        q[2] += .02                                            # joint_tolerance_rad 0.01 초과
        self.assertIsNotNone(self.policy_start(q).started)
        self.assertRegex(self.ready_warnings()[-1], r'elbow_flex.*tolerance 0\.010')

    def test_no_ack_or_new_observation_cannot_extend_trial(self):
        trial = self.trial()
        trial.start()
        trial.sent(1)
        trial.first_sent -= 1
        with self.assertRaisesRegex(ValueError, 'feedback timeout'):
            trial.output()
        trial.samples['fk'] = (self.xyz, trial.started-1)
        trial.receive('fk', lambda: self.xyz)
        self.assertIsNone(trial.output())
        self.assertEqual(self.events[-1][1]['reason'], 'stale fk')

    def test_cube_expires_from_pc_reception_watchdog(self):
        # #58: 큐브 관측 나이는 PC가 받은 순간(단조 시계)부터 잰다. 촬영 시각과 PC 시각은 비교하지 않는다.
        self.cfg['real']['occlusion_hold_s'] = 0                   # 가림 유지(#50) 없이 워치독만 본다
        trial = self.policy_start(self.q)                          # 큐브는 정책 모드에서만 쓴다 (#59)
        trial.receive_cube(json.dumps(dict(self.cube, seq=2, capture_stamp_sec=100.01)))
        self.assertEqual(trial.samples['cube'][1], 100.0)          # 받은 시각 (patch된 monotonic)
        for key in ('joints', 'fk'):                               # 팔 관측은 계속 새로 온다고 둔다
            trial.samples[key] = (trial.samples[key][0], 100.3)
        trial.snapshot(100.19)
        with self.assertRaisesRegex(ValueError, 'stale cube'):
            trial.snapshot(100.21)

    def test_clock_offset_between_pc_and_jetson_is_accepted(self):
        # 시계가 몇 초 어긋나도(촬영 시각이 PC보다 앞서거나 한참 뒤여도) 순서만 맞으면 받는다.
        trial = self.policy_start(self.q)
        send = lambda **kw: trial.receive_cube(json.dumps(dict(self.cube, **kw)))
        send(seq=2, capture_stamp_sec=103.)                       # PC보다 3 s 앞선 촬영 시각
        self.assertIsNotNone(trial.started)
        self.assertEqual((trial.seq, trial.capture), (2, 103.))
        send(seq=3, capture_stamp_sec=103.05)
        self.assertEqual(trial.seq, 3)
        # 순서 뒤바뀜·재전송은 Jetson 시계끼리 비교라 그대로 거부한다.
        send(seq=4, capture_stamp_sec=103.05)
        self.assertIsNone(trial.started)
        self.assertNotIn('cube', trial.samples)

    def test_no_ros_clock_dependency(self):
        trial = Trial(self.args, self.cfg, lambda event, **kw: None)
        self.assertFalse(hasattr(trial, 'ros_now_s'))

    def test_vision_restart_accepts_first_fresh_frame_and_rejects_replays(self):
        from perception.vision import FrameStream

        trial = self.trial()
        def send(stream, stamp):
            ns = round(stamp * 1e9)
            packet = stream.process(ns, lambda: ns, lambda seq, t: dict(self.cube, seq=seq, capture_stamp_sec=t))
            trial.receive_cube(json.dumps(packet))
            return packet

        first, second = FrameStream(.4), FrameStream(.4)
        send(first, 100.1)
        old = send(first, 100.2)
        self.assertEqual(trial.seq, 2)
        # Equal capture stamp from an unseen session must not rotate the active session.
        send(FrameStream(.4), 100.2)
        self.assertNotIn('cube', trial.samples)
        self.assertEqual(trial.cube_session, first.session_id)
        new = send(second, 100.3)
        self.assertEqual(trial.samples['cube'][0], new)
        self.assertEqual((trial.seq, trial.cube_session), (1, second.session_id))
        for replay in (new, old, dict(old, capture_stamp_sec=100.4),
                       dict(self.cube, seq=20, capture_stamp_sec=100.5)):
            trial.receive_cube(json.dumps(replay))
            self.assertNotIn('cube', trial.samples)
            self.assertEqual(trial.capture, 100.3)
        send(second, 100.6)
        self.assertEqual(trial.seq, 2)
        self.assertIn('cube', trial.samples)

    def test_session_switch_does_not_bypass_invalid_or_order_guard(self):
        trial = self.policy_start(self.q)
        trial.receive_cube(json.dumps(dict(self.cube, session_id="first", seq=1, capture_stamp_sec=100.05)))
        self.assertIsNotNone(trial.started)
        # 새 세션이어도 촬영 시각은 직전 유효 관측보다 늦어야 한다 (#58 뒤에도 남는 순서 검사).
        trial.receive_cube(json.dumps(dict(self.cube, session_id="second", seq=1, capture_stamp_sec=100.04)))
        self.assertIsNone(trial.started)
        self.assertNotIn('cube', trial.samples)
        self.assertEqual(trial.cube_session, "first")
        trial.receive_cube(json.dumps(dict(self.cube, valid=False, session_id="second", capture_stamp_sec=100.4)))
        self.assertEqual(trial.cube_session, "first")
        self.assertNotIn('cube', trial.samples)

    def test_cube_schema_and_footprint(self):
        raw = json.dumps(self.cube)
        self.assertEqual(cube_packet(raw, 0, 99.)['seq'], 1)
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            cube_packet(json.dumps(dict(self.cube, session_id='unknown')), 1, 99.)
        for bad in (dict(x_m=float('nan')), dict(seq=True), dict(capture_stamp_sec=98),
                    dict(frame_id='camera'), dict(confidence=2), dict(valid=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cube_packet(json.dumps(dict(self.cube, **bad)), 0, 99.)
        task = self.cfg['task']
        self.assertTrue(bottom_inside((.4, 0), 0., task))
        self.assertFalse(bottom_inside((.4, 0), math.pi/4, task))

    def test_shared_observation_and_board_limit(self):
        obs = build_observation(Phase.TRANSPORT, (.1, -.025), (.5, -.5), self.cfg)
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_array_equal(obs, [0,0,0,0,1,0,0,0,1,-.5,.5,-.5])
        arm = Arm(self.cfg)
        # #54: 목표 중심 X=0.39에 놓을 수 있게 0.40까지. 그 너머는 여전히 거부한다.
        check_workspace((.39, 0, .05), 1., arm.hardware['pose_range_limit'])
        with self.assertRaisesRegex(ValueError, 'X_LIMIT'):
            check_workspace((.405, 0, .05), 1., arm.hardware['pose_range_limit'])

    def test_shared_observation_rejects_incompatible_policy_inputs(self):
        for override in ({'version': 'unknown'}, {'size': 13},
                         {'stage_order': list(reversed(self.cfg['observation']['stage_order']))},
                         {'error_scale_m': 0}):
            with self.subTest(override=override):
                config = {**self.cfg, 'observation': {**self.cfg['observation'], **override}}
                with self.assertRaises(ValueError):
                    build_observation(Phase.APPROACH, (0, 0), (0, 0), config)

    def test_calibrated_tool_solve_and_jetson_frame_roundtrip(self):
        offset, axis = np.array([.01, -.004, .015]), np.array([1., 0., 0.])
        next_q = self.q[:5] + [.02, .03, -.02, -.01, .08]
        expected = forward_matrix(next_q)
        centre = expected[:3, 3] + expected[:3, :3] @ offset
        yaw = heading(expected[:3, :3], axis)
        q = solve(self.q[:5], centre, 1., offset=offset, axis=axis, yaw=yaw)
        target = forward_matrix(q)
        result = solve(self.q[:5], target[:3, 3], 1., roll=q[4])
        actual = forward_matrix(result)
        self.assertLess(np.linalg.norm(actual[:3, 3] + actual[:3, :3] @ offset - centre), .002)
        self.assertLess(abs(heading(actual[:3, :3], axis)-yaw), .025)
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            solve(self.q[:5], [5, 5, 5], 1., roll=0)

    def test_solve_respects_requested_yaw_period(self):
        # #41: 정사각형 기본(pi/2)은 가장 가까운 대칭 방향을 쓰고, pi면 90도 돌린 축을 지킨다.
        offset, axis = np.array([.01, -.004, .015]), np.array([1., 0., 0.])
        start = forward_matrix(self.q[:5])
        centre = start[:3, 3] + start[:3, :3] @ offset
        rotated = heading(start[:3, :3], axis) + math.pi / 2
        square = forward_matrix(solve(self.q[:5], centre, 1., offset=offset, axis=axis, yaw=rotated))
        self.assertLess(abs(math.remainder(heading(square[:3, :3], axis) - rotated, math.pi / 2)), .025)
        self.assertGreater(abs(math.remainder(heading(square[:3, :3], axis) - rotated, math.pi)), 1.0)
        line = forward_matrix(solve(self.q[:5], centre, 1., offset=offset, axis=axis, yaw=rotated,
                                    yaw_period=math.pi))
        self.assertLess(abs(math.remainder(heading(line[:3, :3], axis) - rotated, math.pi)), .025)
        with self.assertRaisesRegex(ValueError, 'yaw_period'):
            solve(self.q[:5], centre, 1., offset=offset, axis=axis, yaw=rotated, yaw_period=1.0)

    def test_missing_depth_never_lifts_and_assumes_table_only_without_calibration(self):
        arm = Arm(self.cfg)
        arm.configure_policy()
        cube = dict(self.cube, bottom_z_m=None)
        state = arm.state(self.xyz, self.q, cube)
        # #53: 면적 보정이 없으면 잡지 않은 큐브는 작업면에 놓였다고 본다. 들림은 절대 아니다.
        self.assertFalse(state.lifted)
        self.assertTrue(state.supported and state.released)
        self.assertTrue(arm.height_known(cube))
        self.cfg['real']['top_face_height_calibration'] = dict(
            table_area_px2=100, raised_area_px2=144, raise_m=.04)
        arm.configure_policy()
        state = arm.state(self.xyz, self.q, cube)             # 보정이 있는데 면적이 없으면 근거 없음
        self.assertFalse(state.lifted or state.supported or state.released)
        self.assertFalse(arm.height_known(cube))
        self.assertAlmostEqual(arm.bottom_z(dict(cube, top_face_area_px2=144)), .04)
        self.assertAlmostEqual(arm.bottom_z(dict(cube, top_face_area_px2=100)), 0)
        # A 2 mm table measurement error exceeds motion tolerance (1 mm) but
        # is inside the cube's resting tolerance (3 mm).
        inverse_sqrt_area = .1 + (-.002 / .04) * (1 / 12 - .1)
        table_sample = dict(cube, top_face_area_px2=inverse_sqrt_area ** -2)
        self.assertTrue(arm.state(self.xyz, self.q, table_sample).supported)

    def test_table_height_boundaries_for_grasped_and_open_gripper(self):
        arm = Arm(self.cfg)
        arm.configure_policy()
        held = self.q.copy()
        held[5] = .20
        for bottom, supported, lifted in [
                (-.003001, False, False), (-.003, True, False), (.003, True, False),
                (.003001, False, False), (.004, False, False), (.006, False, False),
                (.009999, False, False), (.010, False, True), (.010001, False, True),
                (None, True, False)]:
            with self.subTest(bottom=bottom):
                cube = dict(self.cube, x_m=self.xyz[0], bottom_z_m=bottom)
                state = arm.state(self.xyz, held, cube)
                self.assertEqual((state.grasped, state.supported, state.lifted, state.released),
                                 (True, supported, lifted, False))
                opened = arm.state(self.xyz, self.q, cube)
                self.assertEqual((opened.lifted, opened.released), (False, supported))

    def test_sim_and_real_height_criteria_follow_task_settings(self):
        self.cfg['task'].update(resting_tolerance_m=.002, lift_min_height_m=.012)
        self.cfg['real']['surface_z_m'] = .021
        arm = Arm(self.cfg)
        arm.configure_policy()
        sim = SuccessConfig.from_config(self.cfg)
        self.q[5] = .20
        for height in (.0019, .0021, .004, .006, .010, .0119, .0121):
            with self.subTest(height=height):
                cube = dict(self.cube, x_m=self.xyz[0], bottom_z_m=arm.surface + height)
                state = arm.state(self.xyz, self.q, cube)
                pose = CubePose(np.array([.390, 0, sim.surface_z + sim.cube_half_size + height]), 0.)
                # Hold the sim's contact and tilt conditions constant to isolate height.
                status = SuccessTracker(sim).update(pose, Contacts(surface=True), False, 0.)
                self.assertEqual((state.supported, state.lifted), (status.supported, status.lifted))

    def test_grasp_distance_is_independent_of_approach_and_requires_jaw_contact_angle(self):
        arm = Arm(self.cfg)
        arm.configure_policy()
        self.q[5] = .20
        tolerance = self.cfg['real']['grasp_xy_tolerance_m']
        for offset, expected in [(.0054, True), (tolerance, True), (tolerance + 1e-6, False)]:
            with self.subTest(offset=offset):
                cube = dict(self.cube, x_m=self.xyz[0], y_m=self.xyz[1] + offset)
                self.assertEqual(arm.state(self.xyz, self.q, cube).grasped, expected)
        self.q[5] = 0.0
        cube = dict(self.cube, x_m=self.xyz[0])
        self.assertFalse(arm.state(self.xyz, self.q, cube).grasped)

    def test_older_config_keeps_its_grasp_distance(self):
        del self.cfg['real']['grasp_xy_tolerance_m']
        arm = Arm(self.cfg)
        arm.configure_policy()
        self.assertEqual(arm.grasp_xy_tolerance, self.cfg['control']['xy_tolerance_m'])
        for invalid in (0, None, float('nan')):
            with self.subTest(invalid=invalid):
                self.cfg['real']['grasp_xy_tolerance_m'] = invalid
                with self.assertRaisesRegex(ValueError, 'grasp_xy_tolerance_m'):
                    arm.configure_policy()

    def test_policy_action_reaches_solved_frame_target(self):
        self.args.mode = 'policy'
        with patch('robot.runner.load_policy', return_value=lambda ctl, state: (.75, -.25)):
            trial = self.trial()
        trial.start()
        trial.step()
        target = trial.output()
        expected_xy = self.xyz[:2] + [.0015, -.0005]
        np.testing.assert_allclose(target.frame_xyz[:2], expected_xy, atol=.001)
        self.assertTrue(target.opened)
        self.assertEqual(self.events[-1][1]['action_xy'], (.75, -.25))

    def test_hold_consumes_each_new_capture_once_across_vision_restart(self):
        self.args.mode = 'policy'
        with patch('robot.runner.load_policy', return_value=lambda ctl, state: (0, 0)):
            trial = self.trial()
        trial.receive_cube(json.dumps(dict(self.cube, session_id='first', capture_stamp_sec=100.01)))
        trial.start()
        trial.arm.controller.phase = Phase.HOLD
        with patch.object(trial.arm, 'target', return_value=None):
            trial.step()
            trial.step()
            trial.receive_cube(json.dumps(dict(self.cube, session_id='second', capture_stamp_sec=100.02)))
            trial.step()
            trial.step()
        used = [(data['cube_session'], data['cube_seq']) for event, data in self.events if event == 'step']
        self.assertEqual(used, [('first', 1), ('second', 1)])

    def policy_trial(self, hold):
        # #50: 가림 유지 시험용. 관측 한도 0.2 s, 가림 유지 hold s.
        self.args.mode = 'policy'
        self.cfg['real']['occlusion_hold_s'] = hold
        with patch('robot.runner.load_policy', return_value=lambda ctl, state: (0, 0)):
            trial = self.trial()
        trial.receive_cube(json.dumps(dict(self.cube, session_id='s', capture_stamp_sec=100.01)))
        trial.start()
        return trial

    def occluded(self, stamp=100.05):
        return json.dumps(dict(self.cube, valid=False, reason='no_target', session_id='s', seq=2,
                               capture_stamp_sec=stamp))

    def test_occlusion_keeps_last_cube_while_descending_then_expires(self):
        trial = self.policy_trial(.3)
        trial.arm.controller.phase = Phase.ALIGN_DESCEND
        kept = trial.samples['cube']
        trial.receive_cube(self.occluded())
        self.assertIsNotNone(trial.started)
        self.assertIs(trial.samples['cube'], kept)
        self.assertEqual([e for e, _ in self.events].count('occluded'), 1)
        trial.receive_cube(self.occluded(100.06))
        self.assertEqual([e for e, _ in self.events].count('occluded'), 1)   # 연속 가림은 한 번만 알림
        measured = kept[1]
        for key in ('joints', 'fk'):
            trial.samples[key] = (trial.samples[key][0], measured + .45)
        trial.snapshot(measured + .45)                  # 0.2 + 0.3 안쪽은 마지막 관측 사용
        with self.assertRaisesRegex(ValueError, 'stale cube'):
            trial.snapshot(measured + .55)
        # 다시 보이면 새 관측으로 바뀌고 가림 종료를 알린다.
        trial.receive_cube(json.dumps(dict(self.cube, session_id='s', seq=3, capture_stamp_sec=100.08)))
        self.assertEqual(trial.samples['cube'][0]['seq'], 3)
        self.assertEqual(self.events[-1][0], 'visible')

    def test_occlusion_disabled_still_stops(self):
        trial = self.policy_trial(0)
        trial.arm.controller.phase = Phase.CLOSE
        trial.receive_cube(self.occluded())
        self.assertIsNone(trial.started)
        self.cfg['real']['occlusion_hold_s'] = -.1
        with self.assertRaisesRegex(ValueError, 'occlusion_hold_s'):
            self.trial()

    def test_real_gripper_angles_override_sim_control_values(self):
        # #52: 실물 그리퍼는 시뮬보다 약 0.28 rad 닫힌 쪽이라 실물 전용 열림·닫힘을 쓴다.
        self.cfg['real'].update(gripper_open_rad=.63, gripper_closed_rad=.20, grasp_gripper_range_rad=[.26, .36])
        arm = Arm(self.cfg)
        arm.configure_policy()
        self.assertAlmostEqual(arm.grip_angle(True), .63)
        self.assertAlmostEqual(arm.grip_angle(False), .20)
        self.cfg['real'].update(gripper_open_rad=.30)          # 잡힘 범위와 겹치면 거부
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            Arm(self.cfg).configure_policy()

    def test_gripper_open_is_one_sided_with_its_own_tolerance(self):
        # #57: 실물 그리퍼가 0.63까지 못 가고 0.618에서 멈춘다. 목표 − 여유 이상이면 열림.
        self.cfg['real'].update(gripper_open_rad=.63, gripper_closed_rad=.20, grasp_gripper_range_rad=[.26, .36],
                                gripper_open_tolerance_rad=.05)
        arm = Arm(self.cfg)
        arm.configure_policy()
        for angle, expected in ((.618, True), (.63, True), (.70, True), (.581, True), (.57, False), (.30, False)):
            q = self.q.copy()
            q[5] = angle
            with self.subTest(angle=angle):
                self.assertIs(arm.state(self.xyz, q, self.cube).gripper_open, expected)
                self.assertIs(arm.manual(self.xyz, q, self.args, initial=True).opened, expected)

    def test_gripper_open_tolerance_defaults_to_joint_tolerance(self):
        self.cfg['real'].update(gripper_open_rad=.63, gripper_closed_rad=.20, grasp_gripper_range_rad=[.26, .36])
        self.cfg['real'].pop('gripper_open_tolerance_rad', None)
        arm = Arm(self.cfg)
        arm.configure_policy()
        q = self.q.copy()
        q[5] = .618                                           # joint_tolerance_rad 0.01보다 덜 열림
        self.assertFalse(arm.state(self.xyz, q, self.cube).gripper_open)
        q[5] = .625
        self.assertTrue(arm.state(self.xyz, q, self.cube).gripper_open)

    def test_gripper_open_threshold_must_clear_grasp_range(self):
        # 열림 경계(0.63 − 여유)가 잡힘 범위 위 끝(0.36) 이하면 잡힌 그리퍼를 열림으로 볼 수 있다.
        self.cfg['real'].update(gripper_open_rad=.63, gripper_closed_rad=.20, grasp_gripper_range_rad=[.26, .36],
                                gripper_open_tolerance_rad=.30)
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            Arm(self.cfg).configure_policy()
        self.cfg['real']['gripper_open_tolerance_rad'] = -.01
        with self.assertRaisesRegex(ValueError, 'gripper_open_tolerance_rad'):
            Arm(self.cfg).configure_policy()

    def test_held_cube_follows_grasp_centre_until_vision_returns(self):
        # #53: 들기·운반·내리기에서 잡힘 각도면 큐브는 잡는 중심과 같이 움직인다. 비전 없이도 들림을 안다.
        arm = Arm(self.cfg)
        arm.configure_policy()
        held = self.q.copy()
        held[5] = .20
        grasp_h = self.cfg['control']['grasp_height_m']
        stale = dict(self.cube, x_m=self.xyz[0] - .05, bottom_z_m=None, capture_stamp_sec=100.)
        arm.controller.phase = Phase.LIFT
        low = np.array([self.xyz[0], self.xyz[1], grasp_h + .005])
        state = arm.state(low, held, stale)
        self.assertTrue(state.grasped)
        self.assertFalse(state.lifted)
        self.assertAlmostEqual(state.cube_position_m[0], low[0])
        high = np.array([self.xyz[0] + .03, self.xyz[1], grasp_h + .011])
        arm.controller.phase = Phase.TRANSPORT
        state = arm.state(high, held, stale)
        self.assertTrue(state.grasped and state.lifted)
        self.assertAlmostEqual(state.cube_position_m[0], high[0])
        # 놓은 뒤(열림, RETREAT) 옛 촬영이면 마지막으로 잡고 있던 위치, 새 촬영이 오면 비전 위치.
        arm.controller.phase = Phase.RETREAT
        state = arm.state(high, self.q, stale)
        self.assertAlmostEqual(state.cube_position_m[0], high[0])
        self.assertTrue(state.supported)
        fresh = dict(stale, x_m=self.xyz[0] + .02, capture_stamp_sec=100.5)
        state = arm.state(high, self.q, fresh)
        self.assertAlmostEqual(state.cube_position_m[0], self.xyz[0] + .02)
        self.assertIsNone(arm.held)
        # 잡기 전(CLOSE)에는 비전 위치로 판정한다.
        arm.controller.phase = Phase.CLOSE
        self.assertFalse(arm.state(low, held, stale).grasped)

    def test_occlusion_while_holding_cube_never_expires(self):
        # #53: 잡고 있는 동안 큐브 위치는 그리퍼에서 얻으므로 가려져도 만료되지 않는다.
        trial = self.policy_trial(.3)
        trial.arm.controller.phase = Phase.TRANSPORT
        trial.arm.held = ((.3, 0.), 0., 0., 100.01)
        trial.receive_cube(self.occluded())
        self.assertIsNotNone(trial.started)
        measured = trial.samples['cube'][1]
        for key in ('joints', 'fk'):
            trial.samples[key] = (trial.samples[key][0], measured + 5.)
        trial.snapshot(measured + 5.)
