"""합성 관측으로 전환·시간·실패 계약을 검증한다. 로봇 물리 검증은 아니다."""

from dataclasses import replace
import math
import subprocess
import sys
import unittest

from robot.control import ControllerConfig, ControllerState, Phase, PhaseController, PHASE_NAMES


def config(**changes):
    # Test fixtures only; these heights are NOT calibrated hardware values.
    return replace(ControllerConfig(
        action_scale_xy_m=0.01, approach_height_m=0.12, grasp_height_m=0.02,
        transport_height_m=0.18, place_height_m=0.02,
        xy_tolerance_m=0.003, z_tolerance_m=0.003), **changes)


def state(**changes):
    return replace(ControllerState(
        eef_position_m=(0.20, 0.0, 0.12), cube_position_m=(0.30, 0.0, 0.0125),
        cube_yaw_rad=0.0, gripper_yaw_rad=0.0, gripper_open=True), **changes)


class PhaseControllerTests(unittest.TestCase):
    def to_hold(self, controller, dt=0.05):
        """Provide actual measured states, not just previously requested targets."""
        observations = [
            (Phase.ALIGN_DESCEND, state(eef_position_m=(0.30, 0.0, 0.12))),
            (Phase.CLOSE, state(eef_position_m=(0.30, 0.0, 0.02))),
            (Phase.LIFT, state(eef_position_m=(0.30, 0.0, 0.02), gripper_open=False, grasped=True)),
            (Phase.TRANSPORT, state(eef_position_m=(0.30, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True)),
            (Phase.LOWER_RELEASE, state(eef_position_m=(0.39, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True)),
            (Phase.LOWER_RELEASE, state(eef_position_m=(0.39, 0.0, 0.02), gripper_open=False, grasped=True)),
            (Phase.RETREAT, state(eef_position_m=(0.39, 0.0, 0.02), released=True, supported=True, bottom_inside=True)),
            (Phase.HOLD, state(eef_position_m=(0.39, 0.0, 0.18), released=True, supported=True, bottom_inside=True)),
        ]
        commands = []
        for expected, obs in observations:
            command, phase = controller.update(obs, (1, -1), dt)
            self.assertEqual(phase, expected)
            self.assertFalse(command.done)
            commands.append(command)
        return observations[-1][1], commands

    def test_import_without_site_packages_or_ros(self):
        code = ('import sys; from robot.control import PhaseController; '
                'from learning.env import PhaseController as EnvController; '
                'assert EnvController is PhaseController; '
                'assert not ({"rclpy", "mujoco", "torch"} & set(sys.modules))')
        # learning.env는 PC venv의 numpy·yaml·gymnasium을 쓰므로 site-packages는 허용하고,
        # import만으로 ROS·시뮬레이터·학습 프레임워크가 올라오지 않는지만 확인한다.
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_phase_order_matches_observation(self):
        self.assertEqual(list(map(int, Phase)), list(range(8)))
        self.assertEqual(PHASE_NAMES, ('APPROACH', 'ALIGN_DESCEND', 'CLOSE', 'LIFT',
                                    'TRANSPORT', 'LOWER_RELEASE', 'RETREAT', 'HOLD'))

    def test_xy_action_is_scaled_and_clipped(self):
        controller = PhaseController(config())
        command, phase = controller.update(state(), (2.0, -0.5), 0)
        self.assertEqual(phase, Phase.APPROACH)
        self.assertAlmostEqual(command.target_position_m[0], 0.21)
        self.assertAlmostEqual(command.target_position_m[1], -0.005)
        self.assertEqual(command.target_position_m[2], 0.12)
        self.assertEqual(command.applied_action_xy, (1.0, -0.5))
        self.assertEqual(controller.previous_action_xy, command.applied_action_xy)
        self.assertTrue(command.policy_used)

    def test_command_does_not_imply_reached_pose(self):
        controller = PhaseController(config())
        for _ in range(20):
            controller.update(state(), (1.0, 0), 0.05)
        self.assertEqual(controller.phase, Phase.APPROACH)

    def test_descent_requires_height_yaw_and_open_gripper(self):
        for obs in [state(eef_position_m=(0.30, 0.0, 0.05)),
                    state(eef_position_m=(0.30, 0.0, 0.12), cube_yaw_rad=0.4),
                    state(eef_position_m=(0.30, 0.0, 0.12), gripper_open=False)]:
            with self.subTest(obs=obs):
                controller = PhaseController(config())
                self.assertEqual(controller.update(obs, (0, 0), 0)[1], Phase.APPROACH)

    def test_square_symmetry_and_yaw_command(self):
        controller = PhaseController(config())
        obs = state(cube_yaw_rad=math.pi/2 + 0.05, gripper_yaw_rad=0.0)
        command, _ = controller.update(obs, (0, 0), 0)
        self.assertAlmostEqual(command.grasp_yaw_rad, 0.05)
        near = replace(obs, eef_position_m=(0.30, 0.0, 0.12))
        self.assertEqual(controller.update(near, (0, 0), 0)[1], Phase.ALIGN_DESCEND)

    def test_close_waits_for_grasp_and_lift_waits_for_cube(self):
        controller = PhaseController(config())
        controller.update(state(eef_position_m=(0.30, 0.0, 0.12)), (0, 0), 0)
        obs = state(eef_position_m=(0.30, 0.0, 0.02))
        command, _ = controller.update(obs, (0, 0), 0)
        self.assertFalse(command.gripper_open)
        self.assertEqual(controller.update(obs, (0, 0), 0.1)[1], Phase.CLOSE)
        held = replace(obs, gripper_open=False, grasped=True)
        controller.update(held, (0, 0), 0.1)
        at_height = replace(held, eef_position_m=(0.30, 0.0, 0.18))
        self.assertEqual(controller.update(at_height, (0, 0), 0.1)[1], Phase.LIFT)
        command, phase = controller.update(replace(at_height, lifted=True), (1, 1), 0.1)
        self.assertEqual(phase, Phase.TRANSPORT)
        self.assertFalse(command.policy_used)  # old phase's action must not leak
        self.assertEqual(command.applied_action_xy, (0, 0))
        self.assertEqual(controller.previous_action_xy, (0, 0))
        command, _ = controller.update(replace(at_height, lifted=True), (-0.5, 0.3), 0.1)
        self.assertTrue(command.policy_used)
        self.assertAlmostEqual(command.target_position_m[0], 0.295)

    def test_full_cycle_and_measured_release(self):
        controller = PhaseController(config())
        obs, commands = self.to_hold(controller)
        self.assertFalse(commands[4].gripper_open)  # lower before release
        self.assertTrue(commands[5].gripper_open)   # measured place height
        self.assertTrue(commands[6].gripper_open)   # observed release -> retreat
        self.assertTrue(all(not c.policy_used for c in commands))
        self.assertEqual(controller.hold_elapsed_s, 0)
        self.assertFalse(controller.update(obs, (1, 1), 1.0)[0].done)
        command, phase = controller.update(obs, (1, 1), 1.0)
        self.assertEqual(phase, Phase.HOLD)
        self.assertTrue(command.success)
        self.assertTrue(command.done)
        self.assertFalse(command.enabled)

    def test_hold_timer_resets_on_every_broken_condition(self):
        for changed in ({'bottom_inside': False}, {'supported': False}, {'released': False},
                        {'gripper_open': False}, {'grasped': True}):
            with self.subTest(changed=changed):
                controller = PhaseController(config())
                obs, _ = self.to_hold(controller)
                controller.update(obs, (0, 0), 1.5)
                controller.update(replace(obs, **changed), (0, 0), 0.1)
                self.assertEqual(controller.hold_elapsed_s, 0)
                controller.update(obs, (0, 0), 1.0)
                self.assertEqual(controller.hold_elapsed_s, 0)  # first valid sample
                self.assertFalse(controller.update(obs, (0, 0), 1.9)[0].done)
                self.assertTrue(controller.update(obs, (0, 0), 0.1)[0].success)

    def test_success_exactly_at_deadline_but_not_after(self):
        for dt, success in ((2.0, True), (2.001, False)):
            with self.subTest(dt=dt):
                controller = PhaseController(config(time_limit_s=2.0))
                obs, _ = self.to_hold(controller, dt=0)
                command, _ = controller.update(obs, (0, 0), dt)
                self.assertEqual(command.success, success)
                self.assertEqual(command.reason, 'success' if success else 'time_limit')

    def test_timeouts_invalid_observation_and_ik(self):
        cases = [(config(phase_timeout_s=40), state(), 30, 'time_limit'),
                 (config(), state(), 10, 'phase_timeout:APPROACH'),
                 (config(), state(valid=False), 0.1, 'invalid_observation'),
                 (config(), state(ik_valid=False), 0.1, 'ik_failure')]
        for cfg, obs, dt, reason in cases:
            with self.subTest(reason=reason):
                controller = PhaseController(cfg)
                command, _ = controller.update(obs, (0, 0), dt)
                self.assertEqual(command.reason, reason)
                self.assertTrue(command.done)
                self.assertFalse(command.enabled)
                self.assertFalse(command.success)

    def test_grasp_loss_aborts_without_open_command(self):
        controller = PhaseController(config())
        controller.update(state(eef_position_m=(0.30, 0, 0.12)), (0, 0), 0)
        obs = state(eef_position_m=(0.30, 0, 0.02), gripper_open=True)
        controller.update(obs, (0, 0), 0)
        controller.update(replace(obs, grasped=True, gripper_open=False), (0, 0), 0)
        command, _ = controller.update(replace(obs, gripper_open=False), (0, 0), 0.1)
        self.assertEqual(command.reason, 'grasp_lost')
        self.assertFalse(command.enabled)
        self.assertFalse(command.gripper_open)

    def test_starting_with_held_cube_does_not_open_gripper(self):
        controller = PhaseController(config())
        command, _ = controller.update(state(grasped=True, gripper_open=False), (0, 0), 0)
        self.assertEqual(command.reason, 'invalid_initial_grasp')
        self.assertFalse(command.enabled)
        self.assertFalse(command.gripper_open)

    def test_terminal_is_latched_and_reset_starts_new_episode(self):
        controller = PhaseController(config())
        terminal = controller.update(state(valid=False), (0, 0), 0.1)
        self.assertEqual(controller.update(state(), (1, 1), 10), terminal)
        controller.reset()
        self.assertFalse(controller.done)
        self.assertEqual(controller.elapsed_s, 0)
        self.assertEqual(controller.hold_elapsed_s, 0)
        self.assertEqual(controller.previous_action_xy, (0, 0))
        self.assertEqual(controller.phase, Phase.APPROACH)

    def to_transport(self, controller):
        for expected, obs in [
            (Phase.ALIGN_DESCEND, state(eef_position_m=(0.30, 0.0, 0.12))),
            (Phase.CLOSE, state(eef_position_m=(0.30, 0.0, 0.02))),
            (Phase.LIFT, state(eef_position_m=(0.30, 0.0, 0.02), gripper_open=False, grasped=True)),
            (Phase.TRANSPORT, state(eef_position_m=(0.30, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True))]:
            self.assertEqual(controller.update(obs, (1, -1), 0.05)[1], expected)
        return state(eef_position_m=(0.32, 0.0, 0.18), gripper_open=False, grasped=True, lifted=True)

    def test_transport_action_smoothing_filters_only_transport(self):
        # 운반 단계만 a*직전 + (1-a)*정책 (#37). 운반 진입 직후 직전 행동은 0.
        controller = PhaseController(config(transport_action_smoothing=0.5))
        command, _ = controller.update(state(), (1.0, -0.5), 0)
        self.assertEqual(command.applied_action_xy, (1.0, -0.5))   # APPROACH는 그대로
        controller.reset()
        carried = self.to_transport(controller)
        applied = [controller.update(carried, (1.0, -1.0), 0.05)[0].applied_action_xy for _ in range(3)]
        for got, want in zip(applied, [(0.5, -0.5), (0.75, -0.75), (0.875, -0.875)]):
            self.assertAlmostEqual(got[0], want[0]); self.assertAlmostEqual(got[1], want[1])
        command = controller.update(carried, (-1.0, 1.0), 0.05)[0]
        self.assertAlmostEqual(command.applied_action_xy[0], -0.0625)   # 급반전도 완만하게
        self.assertAlmostEqual(command.target_position_m[0], 0.32 - 0.0625 * 0.01)
        self.assertEqual(controller.previous_action_xy, command.applied_action_xy)

    def test_transport_action_smoothing_off_by_default(self):
        controller = PhaseController(config())
        carried = self.to_transport(controller)
        self.assertEqual(controller.update(carried, (1.0, -1.0), 0.05)[0].applied_action_xy, (1.0, -1.0))

    def test_preferred_grasp_axis_turns_jaw_to_base_y(self):
        # #41: 선호 닫힘축 pi/2면 90도 대칭 방향 중 base Y에 가까운 쪽, 명령 주기는 pi.
        controller = PhaseController(config(grasp_axis_yaw_rad=math.pi / 2))
        cube = state(eef_position_m=(0.30, 0.0, 0.12), cube_yaw_rad=math.radians(10))
        command, phase = controller.update(cube, (0, 0), 0.05)
        self.assertEqual(phase, Phase.APPROACH)                           # 손목이 아직 0도라 정렬 안 됨
        self.assertAlmostEqual(math.degrees(command.grasp_yaw_rad), 100.0)
        self.assertAlmostEqual(command.grasp_yaw_period_rad, math.pi)
        # 큐브 관측이 흔들려도 한 번 고른 방향을 따라가며 90도 건너뛰지 않는다.
        moved = replace(cube, cube_yaw_rad=math.radians(50))
        self.assertAlmostEqual(math.degrees(controller.update(moved, (0, 0), 0.05)[0].grasp_yaw_rad), 140.0)
        # 닫힘축은 180도 돌아도 같은 선이므로 -40도 손목도 정렬된 것으로 본다.
        _, phase = controller.update(replace(moved, gripper_yaw_rad=math.radians(-40)), (0, 0), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)

    def test_fixed_side_keeps_closing_axis_sign(self):
        # #41: 부호까지 고정하면 손목이 반대(-90도)에 가까워도 +90도 쪽으로 돌리고, 명령 주기는 2pi.
        controller = PhaseController(config(grasp_axis_yaw_rad=math.pi / 2, grasp_axis_fixed_side=True))
        cube = state(eef_position_m=(0.30, 0.0, 0.12), cube_yaw_rad=math.radians(10),
                     gripper_yaw_rad=math.radians(-80))
        command, phase = controller.update(cube, (0, 0), 0.05)
        self.assertEqual(phase, Phase.APPROACH)
        self.assertAlmostEqual(math.degrees(command.grasp_yaw_rad), 100.0)
        self.assertAlmostEqual(command.grasp_yaw_period_rad, 2 * math.pi)
        # 180도 반대(-80도)는 정렬로 보지 않는다. +100도면 정렬.
        _, phase = controller.update(replace(cube, gripper_yaw_rad=math.radians(-80)), (0, 0), 0.05)
        self.assertEqual(phase, Phase.APPROACH)
        _, phase = controller.update(replace(cube, gripper_yaw_rad=math.radians(100)), (0, 0), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)

    def test_fixed_side_requires_axis_and_bool(self):
        with self.assertRaises(ValueError):
            PhaseController(config(grasp_axis_fixed_side=True))
        with self.assertRaises(ValueError):
            PhaseController(config(grasp_axis_yaw_rad=math.pi / 2, grasp_axis_fixed_side='yes'))

    def test_hold_clear_back_moves_toward_base_only_in_hold(self):
        # #50: HOLD에서만 목표를 베이스 쪽으로 물린다(탑뷰 가림 방지).
        cfg = config(hold_clear_back_m=0.06)
        controller = PhaseController(cfg)
        controller._enter(Phase.HOLD)
        px, py = controller.place_xy
        st = state(eef_position_m=(px, py, controller.config.transport_height_m))
        command, _ = controller.update(st, (0, 0), 0.05)
        norm = math.hypot(px, py)
        self.assertAlmostEqual(command.target_position_m[0], px - 0.06 * px / norm)
        self.assertAlmostEqual(command.target_position_m[1], py - 0.06 * py / norm)
        controller = PhaseController(cfg)
        controller._enter(Phase.RETREAT)               # 아직 올라가는 중: 큐브 바로 위로
        low = replace(st, eef_position_m=(px, py, controller.config.place_height_m))
        command, _ = controller.update(low, (0, 0), 0.05)
        self.assertAlmostEqual(command.target_position_m[0], px)
        with self.assertRaises(ValueError):
            PhaseController(config(hold_clear_back_m=-0.01))

    def test_descend_side_offset_moves_away_from_fixed_jaw_until_grasp_height(self):
        # #48: 하강 중에는 닫힘축(+90도 = base +Y) 반대로 4 mm 비키고, 잡는 높이에서는 큐브 위치로.
        cfg = config(descend_side_offset_m=0.004)
        controller = PhaseController(cfg)
        controller._enter(Phase.ALIGN_DESCEND)
        high = state(eef_position_m=(0.30, 0.0, 0.05), cube_position_m=(0.30, 0.0, 0.0125),
                     gripper_yaw_rad=math.pi / 2, cube_yaw_rad=math.pi / 2)
        command, _ = controller.update(high, (0, 0), 0.05)
        self.assertAlmostEqual(command.target_position_m[0], 0.30)
        self.assertAlmostEqual(command.target_position_m[1], -0.004)
        controller2 = PhaseController(cfg)
        controller2._enter(Phase.ALIGN_DESCEND)
        bottom = replace(high, eef_position_m=(0.30, -0.004, controller2.config.grasp_height_m))
        command, phase = controller2.update(bottom, (0, 0), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)                      # 아직 큐브 XY에서 4 mm 떨어져 닫지 않음
        self.assertAlmostEqual(command.target_position_m[1], 0.0)
        with self.assertRaises(ValueError):
            PhaseController(config(descend_side_offset_m=-0.001))

    def test_policy_phases_default_is_approach_and_transport(self):
        # #56: 기본값은 기존 동작 그대로 (하강은 규칙)
        cfg = config()
        self.assertEqual(cfg.policy_phases, (Phase.APPROACH, Phase.TRANSPORT))
        controller = PhaseController(cfg)
        self.assertTrue(controller.policy_active)
        controller._enter(Phase.ALIGN_DESCEND)
        self.assertFalse(controller.policy_active)

    def test_policy_phases_accepts_names_and_rejects_rule_only_phases(self):
        cfg = config(policy_phases=['APPROACH', 'ALIGN_DESCEND', 'TRANSPORT'])
        self.assertEqual(cfg.policy_phases, (Phase.APPROACH, Phase.ALIGN_DESCEND, Phase.TRANSPORT))
        for bad in (['APPROACH', 'CLOSE', 'TRANSPORT'], ['TRANSPORT'], ['APPROACH', 'NOPE'], 'APPROACH'):
            with self.assertRaises(ValueError):
                config(policy_phases=bad)

    def test_policy_phases_from_mapping(self):
        mapping = {
            'control': dict(action_scale_xy_m=0.01, approach_height_m=0.12, grasp_height_m=0.02,
                            transport_height_m=0.18, place_height_m=0.02, xy_tolerance_m=0.003,
                            z_tolerance_m=0.003, policy_phases=['APPROACH', 'ALIGN_DESCEND', 'TRANSPORT']),
            'task': {},
        }
        self.assertIn(Phase.ALIGN_DESCEND, ControllerConfig.from_mapping(mapping).policy_phases)

    def test_policy_drives_descend_xy_when_configured(self):
        # #56: 하강 중 XY = 현재 잡는 중심 + 행동 × scale, 높이는 잡는 높이로 내려간다.
        cfg = config(policy_phases=('APPROACH', 'ALIGN_DESCEND', 'TRANSPORT'))
        controller = PhaseController(cfg)
        controller._enter(Phase.ALIGN_DESCEND)
        self.assertTrue(controller.policy_active)
        st = state(eef_position_m=(0.29, 0.0, 0.08))
        command, phase = controller.update(st, (0.5, -1.0), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)
        self.assertTrue(command.policy_used)
        self.assertEqual(command.applied_action_xy, (0.5, -1.0))
        self.assertAlmostEqual(command.target_position_m[0], 0.29 + 0.5 * 0.01)
        self.assertAlmostEqual(command.target_position_m[1], -0.01)
        self.assertAlmostEqual(command.target_position_m[2], cfg.grasp_height_m)
        # 단계 전환(APPROACH → ALIGN_DESCEND)이 일어난 호출에서는 행동을 버린다
        controller = PhaseController(cfg)
        command, phase = controller.update(state(eef_position_m=(0.30, 0.0, 0.12)), (1, 1), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)
        self.assertFalse(command.policy_used)
        self.assertEqual(command.applied_action_xy, (0.0, 0.0))

    def test_policy_descend_goal_includes_side_offset_above_grasp_height(self):
        # 정책이 하강을 맡아도 4 mm 비켜 내려가기는 정책이 따라갈 목표점에 들어간다.
        cfg = config(policy_phases=('APPROACH', 'ALIGN_DESCEND', 'TRANSPORT'), descend_side_offset_m=0.004)
        controller = PhaseController(cfg)
        controller._enter(Phase.ALIGN_DESCEND)
        high = state(eef_position_m=(0.30, 0.0, 0.05), gripper_yaw_rad=math.pi / 2, cube_yaw_rad=math.pi / 2)
        gx, gy = controller.goal_xy(high)
        self.assertAlmostEqual(gx, 0.30)
        self.assertAlmostEqual(gy, -0.004)
        low = replace(high, eef_position_m=(0.30, -0.004, cfg.grasp_height_m))
        self.assertEqual(tuple(controller.goal_xy(low)), (0.30, 0.0))
        # 규칙 하강(기본값)에서는 관측·보상 목표가 기존처럼 큐브 XY다
        rule = PhaseController(config(descend_side_offset_m=0.004))
        rule._enter(Phase.ALIGN_DESCEND)
        self.assertEqual(tuple(rule.goal_xy(high)), (0.30, 0.0))

    def test_residual_descend_adds_small_correction_to_rule_target(self):
        # #56 D안: 하강 중 XY = 규칙 목표점(큐브 + 비켜 내려가기) + 행동 × 잔차 범위.
        cfg = config(policy_phases=('APPROACH', 'ALIGN_DESCEND', 'TRANSPORT'), descend_side_offset_m=0.004,
                     descend_residual_scale_m=0.002)
        controller = PhaseController(cfg)
        controller._enter(Phase.ALIGN_DESCEND)
        high = state(eef_position_m=(0.29, 0.01, 0.05), gripper_yaw_rad=math.pi / 2, cube_yaw_rad=math.pi / 2)
        command, _ = controller.update(high, (1.0, -0.5), 0.05)
        self.assertTrue(command.policy_used)
        self.assertAlmostEqual(command.target_position_m[0], 0.30 + 0.002)
        self.assertAlmostEqual(command.target_position_m[1], -0.004 - 0.001)
        # 행동 0이면 규칙 하강과 같은 목표
        controller = PhaseController(cfg)
        controller._enter(Phase.ALIGN_DESCEND)
        command, _ = controller.update(high, (0.0, 0.0), 0.05)
        self.assertAlmostEqual(command.target_position_m[1], -0.004)
        # 접근·운반은 그대로 현재 위치 + 행동 × action_scale
        controller = PhaseController(cfg)
        command, _ = controller.update(state(), (1.0, 0.0), 0.05)
        self.assertAlmostEqual(command.target_position_m[0], 0.20 + 0.01)

    def test_residual_descend_validation(self):
        with self.assertRaises(ValueError):
            config(descend_residual_scale_m=-0.001)
        with self.assertRaises(ValueError):
            config(descend_residual_scale_m=0.02)
        with self.assertRaises(ValueError):   # 정책이 하강을 맡지 않으면 잔차는 의미 없음
            config(descend_residual_scale_m=0.002)

    def test_default_grasp_axis_keeps_square_symmetry(self):
        controller = PhaseController(config())
        command, _ = controller.update(state(cube_yaw_rad=math.radians(10)), (0, 0), 0.05)
        self.assertAlmostEqual(math.degrees(command.grasp_yaw_rad), 10.0)
        self.assertAlmostEqual(command.grasp_yaw_period_rad, math.pi / 2)

    def test_rejects_invalid_numbers_shapes_and_settings(self):
        for changes in ({'action_scale_xy_m': None}, {'xy_tolerance_m': 0},
                        {'phase_timeout_s': float('nan')}, {'hold_time_s': 31},
                        {'approach_height_m': 0.02}, {'goal_center_xy_m': [0.39]},
                        {'transport_height_m': 0.01}, {'yaw_tolerance_rad': math.pi/4},
                        {'transport_action_smoothing': 1.0}, {'transport_action_smoothing': -0.1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                config(**changes)
        for action, dt in (((math.nan, 0), 0), ((0,), 0), ((0, 0), -1), ((0, 0), math.inf)):
            with self.subTest(action=action, dt=dt), self.assertRaises(ValueError):
                PhaseController(config()).update(state(), action, dt)
        with self.assertRaises(ValueError):
            state(eef_position_m=(math.nan, 0, 0))
        with self.assertRaises(ValueError):
            state(valid='false')

    def test_whole_config_mapping_and_order_validation(self):
        cfg = config()
        data = {'control': {key: getattr(cfg, key) for key in (
            'action_scale_xy_m', 'approach_height_m', 'grasp_height_m',
            'transport_height_m', 'place_height_m', 'xy_tolerance_m', 'z_tolerance_m')},
            'task': {'goal_center_xy_m': [0.39, 0]},
            'observation': {'stage_order': list(PHASE_NAMES)}}
        self.assertEqual(PhaseController(data).config, cfg)
        data['control']['transport_action_smoothing'] = 0.5
        self.assertEqual(PhaseController(data).config.transport_action_smoothing, 0.5)
        del data['control']['transport_action_smoothing']
        data['observation']['stage_order'].reverse()
        with self.assertRaises(ValueError):
            PhaseController(data)


class PolicyWristYawTests(unittest.TestCase):
    """#71: 세 번째 정책 행동은 '손목을 돌리지 않은 수평 닫힘축'(팔 방향에 수직) 기준 손목 오프셋.
    접근 단계에서만 바뀌고, 정렬 판정도 그 목표를 따른다."""

    def test_two_actions_unless_yaw_scale_is_set(self):
        self.assertEqual(PhaseController(config()).action_size, 2)
        controller = PhaseController(config(policy_yaw_scale_rad=math.pi / 4))
        self.assertEqual(controller.action_size, 3)
        with self.assertRaises(ValueError):
            controller.update(state(), (0.0, 0.0), 0.0)
        with self.assertRaises(ValueError):
            ControllerConfig.from_mapping({
                'task': {}, 'control': {'action_scale_xy_m': 0.01, 'approach_height_m': 0.12,
                                        'grasp_height_m': 0.02, 'transport_height_m': 0.18,
                                        'place_height_m': 0.02, 'xy_tolerance_m': 0.003,
                                        'z_tolerance_m': 0.003, 'policy_yaw_scale_rad': 0.5}})

    def test_zero_yaw_action_keeps_jaws_normal_to_arm_for_any_cube_yaw(self):
        controller = PhaseController(config(policy_yaw_scale_rad=0.6, grasp_axis_yaw_rad=math.pi / 2))
        for cube_yaw in (0.0, 0.3, 0.7):
            command, _ = controller.update(state(cube_yaw_rad=cube_yaw), (0.0, 0.0, 0.0), 0.05)
            self.assertAlmostEqual(command.grasp_yaw_rad, math.pi / 2)      # 큐브 (0.30, 0) → 팔 방향 0
        controller = PhaseController(config(policy_yaw_scale_rad=0.6, grasp_axis_yaw_rad=math.pi / 2))
        command, _ = controller.update(state(cube_position_m=(0.30, 0.06, 0.0125)), (0.0, 0.0, 0.0), 0.05)
        self.assertAlmostEqual(command.grasp_yaw_rad, math.atan2(0.06, 0.30) + math.pi / 2)

    def test_yaw_action_offsets_target_and_alignment_then_freezes_in_descent(self):
        scale = math.pi / 4
        controller = PhaseController(config(policy_yaw_scale_rad=scale, grasp_axis_yaw_rad=math.pi / 2))
        base = math.pi / 2
        command, _ = controller.update(state(gripper_yaw_rad=base), (0.0, 0.0, 0.5), 0.05)
        self.assertAlmostEqual(command.grasp_yaw_rad, base + 0.5 * scale)
        self.assertEqual(controller.yaw_features(state())[0], 0.5)
        above = state(eef_position_m=(0.30, 0.0, 0.12), gripper_yaw_rad=base)
        _, phase = controller.update(above, (0.0, 0.0, 0.5), 0.05)
        self.assertEqual(phase, Phase.APPROACH)                 # 손목이 아직 고른 방향이 아님
        turned = replace(above, gripper_yaw_rad=base + 0.5 * scale)
        _, phase = controller.update(turned, (0.0, 0.0, 0.5), 0.05)
        self.assertEqual(phase, Phase.ALIGN_DESCEND)
        command, _ = controller.update(turned, (0.0, 0.0, -1.0), 0.05)
        self.assertAlmostEqual(command.grasp_yaw_rad, base + 0.5 * scale)   # 하강 중에는 바뀌지 않는다

    def test_place_yaw_assumes_cube_squared_to_jaws_after_closing(self):
        """손목 정책은 큐브가 닫히며 집게 면에 맞춰진다고 보고, 닫기 전 큐브 각으로 다시 돌리지 않는다."""
        controller = PhaseController(config(policy_yaw_scale_rad=0.5, grasp_axis_yaw_rad=math.pi / 2))
        jaw = math.pi / 2 + 0.2
        for obs in (state(gripper_yaw_rad=jaw, cube_yaw_rad=0.6),
                    state(eef_position_m=(0.30, 0.0, 0.12), gripper_yaw_rad=jaw, cube_yaw_rad=0.6),
                    state(eef_position_m=(0.30, 0.0, 0.02), gripper_yaw_rad=jaw, cube_yaw_rad=0.6)):
            controller.update(obs, (0.0, 0.0, 0.2 / 0.5), 0.05)
        self.assertEqual(controller.phase, Phase.CLOSE)
        self.assertAlmostEqual(controller._place_yaw, math.pi / 2)

    def test_yaw_features_measure_cube_turn_from_unturned_jaws(self):
        controller = PhaseController(config(policy_yaw_scale_rad=0.5, grasp_axis_yaw_rad=math.pi / 2))
        self.assertAlmostEqual(controller.yaw_features(state(cube_yaw_rad=math.pi / 2))[1], 0.0)
        self.assertAlmostEqual(controller.yaw_features(state(cube_yaw_rad=0.3))[1], 0.3 / (math.pi / 4))
        self.assertAlmostEqual(controller.yaw_features(state(cube_yaw_rad=-0.3))[1], -0.3 / (math.pi / 4))


if __name__ == '__main__':
    unittest.main()
