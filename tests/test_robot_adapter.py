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
        self.now = 100.
        clock = patch('robot.runner.time', monotonic=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.cfg = read_yaml(CONFIG)
        self.cfg['real']['self_align_grasp'] = False  # tested separately
        self.cfg['real']['hold_occlusion_grace_s'] = 0.0  # strict default behaviour
        self.cfg['real']['place_correction_xy_m'] = None  # real-only placement trim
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
        trial = Trial(self.args, self.cfg, lambda event, **kw: self.events.append((event, kw)),
                      ros_now_s=lambda: 100.)
        trial.receive('joints', lambda: self.q)
        trial.receive('fk', lambda: self.xyz)
        trial.receive('cube', lambda: self.cube)
        return trial

    def policy(self):
        self.args.mode = 'policy'
        with patch('robot.runner.load_policy', return_value=lambda ctl, state: (0, 0)):
            return self.trial()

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
        trial.receive('cube', lambda: cube_packet('{"valid":false}', 1, 100.))
        self.assertIsNotNone(trial.output())
        trial = self.policy()
        trial.start()
        trial.receive('cube', lambda: cube_packet('{"valid":false}', 1, 100.))
        self.assertIsNone(trial.output())
        with self.assertRaisesRegex(ValueError, 'cube'):
            trial.start()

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

    def test_late_ik_ack_cannot_reset_an_expired_watchdog(self):
        self.cfg['real']['ik_timeout_s'] = .08
        trial = self.trial()
        trial.start()
        trial.sent(2)
        self.now += .09
        trial.feedback(dict(stamp_ns=2, ok=True))
        self.assertIsNone(trial.output())
        self.assertEqual(self.events[-1][1]['reason'], 'IK feedback timeout')

    def test_delayed_cube_expires_from_capture(self):
        self.cfg['real']['occlusion_hold_s'] = 0
        trial = self.policy()
        trial.ros_now_s = lambda: 100.16
        trial.receive('cube', lambda: dict(self.cube, seq=2, capture_stamp_sec=100.01))
        trial.start()
        trial.snapshot(100.04)
        with self.assertRaisesRegex(ValueError, 'stale cube'):
            trial.snapshot(100.06)
        trial.ros_now_s = lambda: 100.4
        trial.receive('cube', lambda: dict(self.cube, seq=3, capture_stamp_sec=100.05))
        self.assertIsNone(trial.output())
        self.assertNotIn('cube', trial.samples)

    def test_future_cube_does_not_advance_sequence(self):
        trial = self.policy()
        trial.start()
        trial.receive('cube', lambda: dict(self.cube, seq=2, capture_stamp_sec=101.))
        self.assertIsNone(trial.output())
        self.assertNotIn('cube', trial.samples)
        self.assertEqual((trial.seq, trial.capture), (1, 100.))

    def test_capture_age_uses_jetson_fk_and_rejects_stale_or_future_frame(self):
        self.cfg['real']['occlusion_hold_s'] = 0.
        trial = self.policy()
        trial.stamps['fk'] = 100_000_000_000
        trial.ros_now_s = lambda: 95.
        trial.start()
        trial.receive('cube', lambda: dict(self.cube, seq=2, capture_stamp_sec=100.01))
        self.assertIsNotNone(trial.started)
        trial.stamps['fk'] = 100_250_000_000
        with self.assertRaisesRegex(ValueError, 'stale cube capture'):
            trial.output()
        trial.receive('cube', lambda: dict(self.cube, seq=3, capture_stamp_sec=101.))
        self.assertIsNone(trial.started)
        self.assertEqual(trial.seq, 2)

    def test_policy_reports_all_unmeasured_tool_values_before_loading_model(self):
        cfg = read_yaml(CONFIG)
        cfg['real'].update(gripper_frame_to_grasp_center=None, wrist_yaw_mapping=None, surface_z_m=None)
        self.args.mode = 'policy'
        with patch('robot.runner.load_policy') as load:
            with self.assertRaisesRegex(ValueError, 'gripper_frame_to_grasp_center.*wrist_yaw_mapping.*surface_z_m'):
                Trial(self.args, cfg, lambda *args: None)
            load.assert_not_called()

    def test_vision_restart_accepts_first_fresh_frame_and_rejects_replays(self):
        from perception.vision import FrameStream

        trial = self.trial()
        trial.ros_now_s = lambda: 101.0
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

    def test_session_switch_does_not_bypass_invalid_or_stale_guard(self):
        trial = self.policy()
        trial.start()
        trial.ros_now_s = lambda: 100.1
        trial.receive_cube(json.dumps(dict(self.cube, session_id="first", seq=1, capture_stamp_sec=100.05)))
        self.assertIsNotNone(trial.started)
        trial.ros_now_s = lambda: 100.5
        trial.receive_cube(json.dumps(dict(self.cube, session_id="second", seq=1, capture_stamp_sec=100.07)))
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
        # #54: 목표 중심 X=0.39에 놓을 수 있게. 12/16 눕힌 잡기 자세에서 손목이 0.40을 넘어 0.42까지.
        check_workspace((.41, 0, .05), 1., arm.hardware['pose_range_limit'])
        with self.assertRaisesRegex(ValueError, 'X_LIMIT'):
            check_workspace((.425, 0, .05), 1., arm.hardware['pose_range_limit'])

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
        trial.ros_now_s = lambda: 100.1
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
        trial.ros_now_s = lambda: 100.1
        trial.receive_cube(json.dumps(dict(self.cube, session_id='s', capture_stamp_sec=100.01)))
        trial.start()
        return trial

    def occluded(self, stamp=100.05, seq=2, reason='no_target'):
        return json.dumps(dict(self.cube, valid=False, reason=reason, session_id='s', seq=seq,
                               capture_stamp_sec=stamp))

    def test_occlusion_keeps_last_cube_while_descending_then_expires(self):
        trial = self.policy_trial(.3)
        trial.arm.controller.phase = Phase.ALIGN_DESCEND
        kept = trial.samples['cube']
        trial.receive_cube(self.occluded())
        self.assertIsNotNone(trial.started)
        self.assertIs(trial.samples['cube'], kept)
        self.assertEqual([e for e, _ in self.events].count('occluded'), 1)
        trial.receive_cube(self.occluded(100.06, 3))
        self.assertEqual([e for e, _ in self.events].count('occluded'), 1)   # 연속 가림은 한 번만 알림
        # New frames arrive through the occlusion. They do not refresh valid XY.
        self.now = 100.18
        trial.ros_now_s = lambda: self.now
        trial.receive_cube(self.occluded(100.16, 4, 'unreliable_face'))
        self.now = 100.36
        trial.receive_cube(self.occluded(100.34, 5))
        for key in ('joints', 'fk'):
            trial.samples[key] = (trial.samples[key][0], self.now)
        trial.snapshot(self.now)
        with self.assertRaisesRegex(ValueError, 'stale cube'):
            trial.snapshot(100.46)
        # 다시 보이면 새 관측으로 바뀌고 가림 종료를 알린다.
        trial.receive_cube(json.dumps(dict(self.cube, session_id='s', seq=6, capture_stamp_sec=100.35)))
        self.assertEqual(trial.samples['cube'][0]['seq'], 6)
        self.assertEqual(self.events[-1][0], 'visible')

    def test_occlusion_cannot_establish_hold_during_retreat(self):
        trial = self.policy_trial(.3)
        ctl = trial.arm.controller
        ctl.phase = Phase.RETREAT
        ctl._lifted = True
        # The last visible cube was inside. A cached position cannot prove it stayed there.
        x, y = ctl.place_xy
        trial.samples['cube'][0].update(x_m=x, y_m=y, yaw_rad=0.)
        trial.receive_cube(self.occluded())
        with patch.object(trial.arm, 'target', return_value=None):
            for _ in range(2):
                self.now += .04
                trial.step()
        self.assertEqual(ctl.hold_elapsed_s, 0.)

    def placement_trial(self, phase=Phase.HOLD, grace=.8):
        self.now = 100.  # Match policy_trial's initial camera stamp on each subtest.
        self.cfg['real']['hold_occlusion_grace_s'] = grace
        trial = self.policy_trial(30.)
        trial.ros_now_s = lambda: self.now
        ctl = trial.arm.controller
        ctl.phase, ctl._lifted = phase, True
        trial.arm.target = lambda cmd, q: None
        for _ in range(3):
            self.placement_frame(trial)
        self.assertAlmostEqual(ctl.hold_elapsed_s, .2)
        return trial

    def placement_frame(self, trial, dt=.1, *, miss=None, tick=True, **changes):
        self.now += dt
        trial.receive('joints', lambda: self.q)
        trial.receive('fk', lambda: self.xyz)
        packet = dict(self.cube, x_m=.390, y_m=0., yaw_rad=0., session_id='s',
                      seq=trial.frame_seq + 1, capture_stamp_sec=self.now)
        if miss:
            packet.update(valid=False, reason=miss)
        packet.update(changes)
        trial.receive_cube(json.dumps(packet))
        if tick:
            trial.step()

    def test_short_vision_misses_pause_only_the_placement_clock(self):
        trial = self.placement_trial()
        ctl = trial.arm.controller
        for _ in range(3):
            for _ in range(5):
                self.placement_frame(trial)
            self.placement_frame(trial, miss='unreliable_face', tick=False)
            self.placement_frame(trial, y_m=.001)
        self.assertAlmostEqual(ctl.hold_elapsed_s, 1.7)
        self.assertAlmostEqual(ctl.phase_elapsed_s, 2.4)
        self.assertAlmostEqual(ctl.elapsed_s, 2.4)
        for _ in range(2):
            self.placement_frame(trial)
        self.assertIsNotNone(trial.started)
        self.placement_frame(trial)
        self.assertTrue(ctl.success)
        self.assertAlmostEqual(ctl.hold_elapsed_s, 2.)

    def test_occluded_retreat_cannot_count_cached_pose_or_recovery_interval(self):
        trial = self.placement_trial(Phase.RETREAT)
        ctl = trial.arm.controller
        for _ in range(4):
            self.placement_frame(trial, miss='no_target')
        self.assertEqual(ctl.phase, Phase.RETREAT)
        self.placement_frame(trial)
        self.assertAlmostEqual(ctl.hold_elapsed_s, .2)
        self.placement_frame(trial)
        self.assertAlmostEqual(ctl.hold_elapsed_s, .3)

    def test_hold_resets_if_gap_expires_even_on_first_recovery_frame(self):
        trial = self.placement_trial()
        for _ in range(8):
            self.placement_frame(trial, miss='unreliable_face')
        self.assertAlmostEqual(trial.arm.controller.hold_elapsed_s, .2)
        self.placement_frame(trial, dt=.15)
        self.assertEqual(trial.arm.controller.hold_elapsed_s, 0.)

    def test_repeated_misses_alone_never_complete_hold_or_extend_phase_timeout(self):
        trial = self.placement_trial()
        for _ in range(50):
            self.placement_frame(trial, miss='unreliable_face')
            self.placement_frame(trial)
            if trial.started is None:
                break
        self.assertFalse(trial.arm.controller.success)
        self.assertEqual(self.events[-1][1]['reason'], 'phase_timeout:HOLD')

    def test_short_gap_cannot_bridge_changed_position_session_or_lost_support(self):
        for changes in (dict(y_m=.009), dict(session_id='new'), dict(bottom_z_m=.02)):
            with self.subTest(changes=changes):
                trial = self.placement_trial()
                self.placement_frame(trial, miss='no_target')
                self.placement_frame(trial, **changes)
                self.assertEqual(trial.arm.controller.hold_elapsed_s, 0.)

    def test_outside_frame_between_ticks_and_zero_grace_reset_hold(self):
        trial = self.placement_trial()
        self.placement_frame(trial, miss='unreliable_face')
        self.placement_frame(trial, x_m=.420, tick=False)
        self.placement_frame(trial)
        self.assertEqual(trial.arm.controller.hold_elapsed_s, 0.)
        trial = self.placement_trial(grace=0.)
        self.placement_frame(trial, miss='unreliable_face')
        self.assertEqual(trial.arm.controller.hold_elapsed_s, 0.)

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

    def test_no_camera_heartbeat_while_grasped_stops_even_with_fresh_joints(self):
        trial = self.policy_trial(.3)
        trial.arm.controller.phase = Phase.TRANSPORT
        trial.arm.held = ((.3, 0.), 0., 0., 100.01)
        trial.receive_cube(self.occluded())
        self.assertIsNotNone(trial.started)
        self.now += .31
        for key in ('joints', 'fk'):
            trial.samples[key] = (trial.samples[key][0], self.now)
        with self.assertRaisesRegex(ValueError, 'cube_stream_timeout'):
            trial.output()
        trial.ros_now_s = lambda: self.now
        trial.receive_cube(self.occluded(100.30, 3))
        self.assertIsNone(trial.started)
        self.assertIsNone(trial.output())
        self.assertEqual(trial.last_cube_rx, 100.)

    def test_only_ordered_occlusions_can_refresh_pc_watchdog(self):
        for reason in ('camera_timeout', 'processing_error', 'stale_after_inference',
                       'stale_or_unordered', 'image_format', 'invalid_detection', 'unknown'):
            trial = self.policy_trial(.3)
            trial.receive_cube(self.occluded(reason=reason))
            self.assertIsNone(trial.started)
            self.assertIn(reason, self.events[-1][1]['reason'])
        trial = self.policy_trial(.3)
        trial.receive_cube(self.occluded())
        self.now += .05
        trial.receive_cube(self.occluded(100.06, 2))
        self.assertIsNone(trial.started)
        self.assertEqual(trial.last_cube_rx, 100.)

    def test_capture_age_and_pc_heartbeat_are_separate(self):
        self.cfg['real']['cube_stream_timeout_s'] = .12
        trial = self.policy_trial(.3)
        self.assertAlmostEqual(trial.last_cube_rx, 100.)
        self.assertAlmostEqual(trial.samples['cube'][1], 99.91)
        trial.snapshot(100.10)
        with self.assertRaisesRegex(ValueError, 'cube_stream_timeout'):
            trial.snapshot(100.13)

    def test_occlusion_from_another_session_or_stale_capture_stops(self):
        for change in (dict(session_id='new'), dict(capture_stamp_sec=100.04)):
            trial = self.policy_trial(.3)
            trial.ros_now_s = lambda: 100.26
            trial.receive_cube(json.dumps(dict(json.loads(self.occluded()), **change)))
            self.assertIsNone(trial.started)
            self.assertEqual(trial.cube_session, 's')
