"""ROS transport for robot.control. All subscribers and timers run on one executor."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import struct
import time
from uuid import uuid4

import numpy as np

from robot.adapter import Arm, JOINTS, cube_packet, load_policy, policy_config, positive, read_yaml, vector
from robot.control import Phase
from robot import ready


def single_lag_target(arm, target, fk, q, previous_fk, previous_lag):
    """Recheck the compensated wrist command in joint space before publication.

    A second IK solve is necessary because the controller receives a wrist target,
    not the policy's off-axis grasp centre. Never accumulate a discarded correction.
    """
    from robot.adapter import check_workspace, forward_matrix, solve
    gain = float(arm.real.get('xy_lag_gain') or 0.)
    lag = np.zeros(3)
    if gain > 0:
        limit = positive(arm.real['xy_lag_limit_m'], 'xy_lag_limit_m')
        stall = positive(arm.real.get('xy_lag_stall_m', .0005), 'xy_lag_stall_m')
        if previous_fk is not None and np.linalg.norm(np.subtract(fk, previous_fk)) < stall:
            lag = np.clip(previous_lag + gain * np.subtract(target.frame_xyz, fk), -limit, limit)
        else:
            lag = previous_lag * float(arm.real.get('xy_lag_decay', .8))
    max_step = positive(arm.cfg['model']['max_joint_delta_rad'], 'max_joint_delta_rad')
    for scale in ((1., .5, 0.) if lag.any() else (0.,)):
        xyz = np.asarray(target.frame_xyz) + lag * scale
        try:
            check_workspace(xyz, target.pitch, arm.hardware['pose_range_limit'])
            joints = solve(q[:5], xyz, target.pitch, roll=target.roll)
        except ValueError:
            continue
        frame = forward_matrix(joints)
        if (np.max(np.abs(joints - q[:5])) <= max_step
                and (frame[:3, 3] + frame[:3, :3] @ arm.offset)[2] >= arm.surface):
            return replace(target, frame_xyz=tuple(xyz)), lag * scale
    raise ValueError('single-policy wrist command outside IK, joint or surface limits')


class Trial:
    def __init__(self, args, config, report, ros_now_s=None):
        self.args = args
        self.cfg = config
        self.report = report
        self.ros_now_s = ros_now_s
        self.arm = Arm(config)
        self.period = positive(config['control']['policy_period_s'], 'policy_period_s')
        self.limit = positive(config['task']['time_limit_s'], 'time_limit_s')
        # Monitoring can precede /start. A null timeout is still refused on a real start.
        timeout = config['real']['observation_timeout_s']
        self.timeout = .30 if timeout is None else positive(timeout, 'observation_timeout_s')
        real = config['real']
        self.feedback_timeout = positive(real.get('feedback_timeout_s', self.timeout), 'feedback_timeout_s')
        self.stream_timeout = positive(real.get('cube_stream_timeout_s', self.timeout), 'cube_stream_timeout_s')
        self.ik_timeout = positive(real.get('ik_timeout_s', self.timeout), 'ik_timeout_s')
        self.samples = {}
        self.input_errors = {}
        self.stamps = {}
        self.fk_joints = None
        self.seq, self.capture = -1, -1
        # Valid positions and camera liveness have different lifetimes.
        self.last_cube_rx = None
        self.frame_seq, self.frame_capture = -1, -1
        self.cube_session = None
        self.retired_cube_sessions = set()
        self.started = None
        self.target = None
        self.predict = None
        self.single = None
        self.run_id = None
        self.step_index = None
        self.preparing = False
        self.prepare_first = args.mode == 'policy' and getattr(args, 'prepare_first', False)
        self.pending = {}
        # 가림 동안 마지막 유효 큐브 관측을 더 쓰는 시간(초). 없거나 0이면 기존처럼 무효 한 번에 멈춘다.
        hold = config['real'].get('occlusion_hold_s') or 0.0
        if not isinstance(hold, (int, float)) or isinstance(hold, bool) or not math.isfinite(hold) or hold < 0:
            raise ValueError('occlusion_hold_s must be a non-negative number')
        self.occlusion_hold = float(hold)
        self.occluded_since = None
        if getattr(args, 'single_policy', False):
            from robot.single_runtime import SinglePolicy
            # --from-current re-solves the current wrist at the real tool pitch before handoff,
            # so a recorded ready pose is optional.
            if args.mode != 'policy' or getattr(args, 'hover', False):
                raise ValueError('single policy requires --mode policy without hover')
            self.single = SinglePolicy(self.arm, Path(args.model))
        elif args.mode == 'policy':
            self.arm.configure_policy()
            self.predict = load_policy(args.model, Path(args.config), config)

    def stop(self, reason, success=False):
        if self.started is not None:
            elapsed = time.monotonic() - self.started
            self.started = self.target = None
            if self.occluded_since is not None:
                self.samples.pop('cube', None)
                self.occluded_since = None
            self.pending.clear()
            fields = dict(run_id=self.run_id) if self.run_id is not None else {}
            self.report('finished', elapsed_s=elapsed, reason=reason, success=success, **fields)
            self.run_id = self.step_index = None

    def occlusion_allowed(self):
        return (self.needs_cube() and self.occlusion_hold > 0.0 and self.started is not None
                and 'cube' in self.samples)

    def needs_cube(self):
        return self.args.mode == 'policy' and not self.preparing

    def capture_age(self, packet):
        # Live FK echoes /joint_states from the camera's Jetson. Its clock
        # can differ from the PC's. Arrival order between the topics can vary.
        capture = packet['capture_stamp_sec']
        if 'fk' in self.stamps:
            delta = self.stamps['fk'] / 1e9 - capture
            if not math.isfinite(delta) or delta < -self.timeout:
                raise ValueError('cube capture ahead of joint clock')
            return max(0., delta)
        if self.ros_now_s is None:
            raise ValueError('waiting for timestamped FK')
        # Unstamped offline replays supply their own common clock.
        age = self.ros_now_s() - capture
        if not math.isfinite(age) or age < 0:
            raise ValueError('invalid cube capture time')
        return age

    def cube_limit(self):
        if self.occluded_since is not None and self.occlusion_allowed():
            return self.timeout + self.occlusion_hold
        return self.timeout

    def check_cube_stream(self, now):
        if self.last_cube_rx is None or now - self.last_cube_rx > self.stream_timeout:
            raise ValueError('cube_stream_timeout')

    def receive_cube(self, data):
        self.receive('cube', lambda: cube_packet(
            data, self.frame_seq, self.frame_capture, self.cube_session, self.retired_cube_sessions,
            allow_occlusion=self.occlusion_allowed()))

    def accept_frame(self, packet, now):
        """A fresh occlusion proves delivery but cannot update XYZ or extend a hold."""
        self.last_cube_rx = now
        self.frame_seq, self.frame_capture = packet['seq'], packet['capture_stamp_sec']
        if packet.get('valid') is False:
            if self.occluded_since is None:
                self.occluded_since = now
                extra = {} if self.single is not None else dict(phase=self.arm.controller.phase.name)
                self.report('occluded', reason=packet['reason'], **extra)
            if self.single is None:
                self.arm.controller.interrupt_hold()
            else:
                self.single.interrupt_placement()
            return False
        if self.occluded_since is not None:
            self.report('visible', occluded_s=now - self.occluded_since)
            self.occluded_since = None
        session = packet.get('session_id')
        if self.cube_session is not None and session != self.cube_session:
            self.retired_cube_sessions.add(self.cube_session)
        self.cube_session = session
        self.seq, self.capture = self.frame_seq, self.frame_capture
        return True

    def receive(self, key, reader, stamp=None):
        required = key != 'cube' or self.needs_cube()
        try:
            now = time.monotonic()
            if required and self.started is not None:
                # Check the previous arrival before accepting a late recovery packet.
                if key == 'cube':
                    self.check_cube_stream(now)
                previous = None if key not in self.samples else self.samples[key][1]
                if previous is not None and key != 'cube':
                    previous = max(previous, getattr(self, 'plan_done', 0.0))
                if (previous is not None and now - previous >
                        (self.cube_limit() if key == 'cube' else self.feedback_timeout)):
                    self.stop(f'stale {key}')
            if stamp is not None:
                ns = stamp.sec * 10**9 + stamp.nanosec
                if ns <= self.stamps.get(key, -1):
                    raise ValueError('repeated or out-of-order sensor stamp')
                self.stamps[key] = ns
            value = reader()
            measured_at = now
            if key == 'cube':
                age = self.capture_age(value)
                if self.started is not None and age > self.timeout:
                    raise ValueError('stale cube capture')
                if not self.accept_frame(value, now):
                    return
                measured_at -= age
            self.samples[key] = (value, measured_at)
            self.input_errors.pop(key, None)
            if self.single is not None and not self.preparing and self.started is not None:
                # Check every packet, including brief interruptions between policy ticks.
                if key == 'joints' and value[5] < self.arm.open_min:
                    self.single.interrupt_placement()
                if key == 'cube':
                    q, _, cube = self.snapshot(now)
                    if (self.target is None or not self.target.opened
                            or (self.args.real and not self.last_sent_open)
                            or min(q[5], self.samples['joints'][0][5]) < self.arm.open_min):
                        self.single.interrupt_placement()
                    elif self.single.placement_observed(cube, now, min(self.timeout, self.stream_timeout)):
                        self.check(now)
                        self.stop('placement_observed_needs_review', success=False)
            if (not self.preparing and self.started is not None and self.predict is not None
                    and self.arm.controller.phase in (Phase.RETREAT, Phase.HOLD)):
                q, fk, cube = self.snapshot(now)
                state = self.arm.state(fk, q, cube)
                if not (state.released and state.gripper_open and not state.grasped
                        and state.supported and state.bottom_inside):
                    self.arm.controller.interrupt_hold()
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.samples.pop(key, None)
            self.input_errors[key] = str(exc)
            if required:
                self.stop(f'invalid {key}: {exc}')

    def ready_abort(self):
        limit = self.arm.real.get('ready_abort_rad')
        return float(limit) if limit is not None else 3 * self.arm.real['joint_tolerance_rad']

    def snapshot(self, now):
        for key in ('joints', 'fk'):
            # Callbacks cannot run while start() plans a long ready path; give a
            # fresh sample one feedback window after planning ends, not before.
            received = None if key not in self.samples else max(self.samples[key][1],
                                                                 getattr(self, 'plan_done', 0.0))
            if received is None or now - received > self.feedback_timeout:
                raise ValueError(f'missing or stale {key}')
        joints = self.samples['joints'][0] if self.fk_joints is None else self.fk_joints
        cube = None
        if self.needs_cube():
            self.check_cube_stream(now)
            limit = self.cube_limit()
            if 'cube' not in self.samples or now - self.samples['cube'][1] > limit:
                raise ValueError('missing or stale cube')
            cube = self.samples['cube'][0]
            if self.capture_age(cube) > limit:
                raise ValueError('stale cube capture')
        return joints, self.samples['fk'][0], cube

    def start(self):
        if self.started is not None:
            raise ValueError('trial already running')
        now = time.monotonic()
        timeout = self.cfg['real']['observation_timeout_s']
        self.preparing = self.args.mode == 'ready' or self.prepare_first
        if self.preparing and not self.args.real and timeout is None:
            timeout = .30  # Preview only. Real control always requires a configured timeout.
        self.timeout = positive(timeout, 'observation_timeout_s')
        joints, fk, cube = self.snapshot(now)
        if self.preparing and getattr(self.args, 'from_current', False):
            self.align_from_current(joints)
        if self.preparing:
            self.arrival_time = None
            self.path = ready.plan(self.arm, joints, fk, self.period,
                                   open_empty_gripper=getattr(self.args, 'open_empty_gripper', False))
            if self.single is not None:
                # Reject an incompatible ready goal before publishing any preparation motion.
                self.single.check_pitch(self.path[-1][0])
            self.opening_end = -1
            if joints[5] < self.arm.open_threshold():
                self.opening_end = next(i for i, (point, _) in enumerate(self.path)
                                        if point[5] == self.path[-1][0][5])
            if time.monotonic() - now > self.timeout:
                raise ValueError('ready preflight expired, no commands sent')
            self.index = 0
            self.first_ack = None
            self.settled = 0
            self.last_ready_sample = None
            self.waypoint_since = now
            self.target = self.path[0][1]
            self.report('ready_plan', points=len(self.path), opening_steps=max(0, self.opening_end), start=joints.tolist(),
                        goal=self.path[-1][0].tolist(), **asdict(self.path[-1][1]))
        elif self.args.mode == 'manual':
            self.initial = self.arm.manual(fk, joints, self.args, initial=True)
            self.manual = self.arm.manual(fk, joints, self.args, initial=False)
            self.target = self.initial
        elif self.args.mode == 'policy':
            self.arm.ready(joints)
            self.check_policy_start(fk, joints, cube)
            self.target = None
        self.started = self.last_update = self.generated = now
        self.plan_done = time.monotonic() if self.preparing else 0.0
        if self.preparing:
            # The first waypoint is generated when planning finishes.
            self.generated = self.waypoint_since = self.plan_done
        self.occluded_since = None
        self.grasp_sample = None
        self.xy_lag = np.zeros(3)
        self.lag_fk = None
        self.last_hold_capture = None
        self.last_sent_open = False
        self.ack_at = None
        self.first_sent = None
        self.pending.clear()
        policy = {}
        if self.single is not None:
            policy = dict(model=str(self.args.model), single_policy=True)
            if getattr(self.args, 'record', None):
                self.run_id = uuid4().hex
                self.step_index = None
                policy.update(run_id=self.run_id, **self.single.metadata)
        elif self.args.mode == 'policy':
            policy = dict(model=str(self.args.model),
                          policy_phases=[p.name for p in self.arm.controller.config.policy_phases])
        self.report('started', mode=self.args.mode, real=self.args.real, **policy)

    def align_from_current(self, joints):
        """Use the current wrist position, re-solved at the policy's fixed tool pitch,
        as this trial's ready goal: only the wrist turns into the policy posture."""
        from robot.adapter import forward_matrix, solve
        q = self.arm.feedback(joints)
        xyz = forward_matrix(q[:5])[:3, 3].copy()
        xyz[2] = max(xyz[2], float(self.arm.cfg['control']['approach_height_m']))
        last = None
        for shrink in (1.0, 1.1, 1.2, 1.3, 1.45, 1.6, 1.75, 1.9, .94, .88):
            goal = xyz.copy()
            goal[:2] *= shrink
            try:
                angles = solve(q[:5], goal, self.arm.pitch, roll=float(q[4]))
                target = np.r_[np.rint(angles / self.arm.encoder_tick) * self.arm.encoder_tick, q[5]]
                ready.check_pose(self.arm, target)
                # The driver refuses outward shoulder motion below -100 deg.
                if target[1] < min(q[1], -1.74533):
                    raise ValueError('shoulder would move outward in recovery range')
                # The policy's first target is the grasp centre at approach height:
                # it must be solvable with the real tool calibration.
                frame = forward_matrix(target[:5])
                centre = frame[:3, 3] + frame[:3, :3] @ self.arm.offset
                centre[2] = float(self.arm.cfg['control']['approach_height_m'])
                solve(target[:5], centre, self.arm.pitch, offset=self.arm.offset, axis=self.arm.axis,
                      yaw=float(self.arm.real.get('self_align_heading_rad', math.pi / 2)), yaw_period=math.pi)
                break
            except ValueError as error:
                last = error
        else:
            raise ValueError(f'from-current: no policy posture near current wrist ({last})')
        self.arm.real['ready_joint_positions_rad'] = target.tolist()
        self.report('from_current_goal', joints=target.tolist(), frame_xyz=goal.tolist())

    def check_policy_start(self, fk, joints, cube):
        if self.single is not None:
            self.single.reset(joints, fk, cube)
            return
        controller = self.arm.controller
        controller.reset()
        self.arm.reset_held()
        state = self.arm.state(fk, joints, cube)
        if not state.gripper_open or state.grasped:
            raise ValueError('empty open gripper required')
        if (self.args.real or getattr(self.args, 'check_start', False)) and not state.supported:
            raise ValueError('initial cube support unconfirmed: check height evidence')
        return state

    def single_command(self, now, q, fk, cube, sample=None):
        # The last visible measurement stays raw while hidden. Fresh no-target
        # frames only prove camera liveness and never refresh the cube's age.
        age = max(self.capture_age(cube), now - self.samples['cube'][1])
        visible = self.occluded_since is None
        target, action = self.single.command(q, fk, cube, visible, age, sample)
        if sample is not None:
            # The visible measurement may predate the most recent occluded frame.
            sample.update(sample_monotonic_s=now, q=q.tolist(), fk=fk.tolist(),
                          fk_stamp_ns=self.stamps.get('fk'), cube_xy=[cube['x_m'], cube['y_m']],
                          cube_yaw_rad=cube['yaw_rad'], cube_capture_stamp_sec=cube['capture_stamp_sec'],
                          frame_seq=self.frame_seq, frame_capture_stamp_sec=self.frame_capture,
                          target=asdict(target))
        return target, dict(action=action.tolist(), cube_visible=visible, cube_age_s=age,
                            cube_seq=self.seq, cube_session=self.cube_session)

    def command_keys(self):
        """Join any number of ROS publishes to the policy tick that produced their target."""
        if self.run_id is None or self.step_index is None:
            return {}
        return dict(run_id=self.run_id, step_index=self.step_index, fk_stamp_ns=self.stamps.get('fk'))

    def feedback(self, payload):
        if self.started is None:
            return
        stamp = payload['stamp_ns']
        if stamp not in self.pending:
            return
        now = time.monotonic()
        expired = self.ik_expired(now) or now - self.pending[stamp] > self.ik_timeout
        if self.run_id is not None and not self.preparing:
            # The reply can belong to an older tick. Join by the original publish stamp.
            self.report('ik_feedback', run_id=self.run_id, stamp_ns=stamp, fk_stamp_ns=self.stamps.get('fk'),
                        ok=not expired and payload.get('ok') is True)
        if expired:
            self.stop('IK feedback timeout')
        elif payload.get('ok') is not True:
            self.stop('IK: ' + str(payload.get('reason', 'rejected')))
        else:
            self.ack_at = now
            if self.preparing and self.first_ack is None:
                self.first_ack = self.ack_at
            self.pending = {k: v for k, v in self.pending.items() if k > stamp}

    def ik_expired(self, now):
        last = self.first_sent if self.ack_at is None else self.ack_at
        return last is not None and now - last > self.ik_timeout

    def check(self, now):
        values = self.snapshot(now)
        if now - self.started > self.limit:
            raise ValueError('time_limit')
        if self.ik_expired(now):
            raise ValueError('IK feedback timeout')
        if (self.preparing and self.args.real and self.arrival_time is None
                and now - self.waypoint_since >= 1.0):
            raise ValueError('ready waypoint timeout')
        return values

    def watchdog(self):
        """Check input deadlines even between policy steps and command publications."""
        if self.started is not None:
            self.check(time.monotonic())

    def ready_step(self, now, q, fk):
        # A dry run previews the validated plan, never reports physical arrival.
        if not self.args.real:
            self.report('planned', **asdict(self.target))
            if self.index == len(self.path) - 1:
                self.stop('ready_preview_complete')
                return
        else:
            ready.check_pose(self.arm, q, fk)
            if self.index > self.opening_end:
                self.arm.require_open(q[5])
            if self.arrival_time is not None:
                self.arm.ready(q)
                self._handoff(now, q, fk)
                return
            sample = self.samples['fk'][1]
            if self.first_ack is None or sample <= self.first_ack or sample == self.last_ready_sample:
                return
            self.last_ready_sample = sample
            # A fresh matched observation after IK acknowledgement revalidates
            # this stationary setpoint, never the absolute waypoint deadline.
            if now - self.generated > self.ik_timeout:
                raise ValueError('expired control command')
            axes = 6 if self.index <= self.opening_end else 5
            planned = self.path[self.index][0]
            delta = planned - q
            worst = int(np.argmax(np.abs(delta[:axes])))
            error = abs(delta[worst])
            self.report('ready_tracking', index=self.index, planned=planned.tolist(),
                        measured=q.tolist(), worst_joint=JOINTS[worst],
                        error_rad=float(delta[worst]), elapsed_s=now-self.waypoint_since)
            if np.max(np.abs(delta)) > self.ready_abort():
                raise ValueError('ready tracking error')
            self.generated = sample
            if self.index == self.opening_end and q[5] < self.arm.open_threshold():
                return
            if error > self.arm.real['joint_tolerance_rad']:
                self.settled = 0
                return
            if self.index == len(self.path) - 1:
                self.arm.ready(q)
                self.settled += 1
                if self.settled >= int(self.arm.real.get('ready_settle_samples') or 3):
                    if not self.prepare_first:
                        self.stop('ready_reached', success=True)
                        return
                    # Hold the last measured arrival. No repeated targets or
                    # outstanding IK requests while waiting for a fresh cube.
                    self.arrival_time = now
                    self.arrival_stamp = self.stamps.get('fk')
                    self.target = None
                    self.pending.clear()
                    self.first_sent = self.ack_at = None
                    self.report('ready_reached', joints=q.tolist())
                return
        self.index += 1
        self.target = self.path[self.index][1]
        self.generated = self.waypoint_since = now
        self.pending.clear()
        self.first_sent = self.ack_at = self.first_ack = None

    def _handoff(self, now, q, fk):
        if now - self.arrival_time > self.timeout:
            raise ValueError('missing fresh cube after ready')
        if 'cube' not in self.samples:
            return
        cube, measured_at = self.samples['cube']
        if (measured_at <= self.arrival_time or now - measured_at > self.timeout
                or self.capture_age(cube) > self.timeout
                or (self.arrival_stamp is not None
                    and cube['capture_stamp_sec'] <= self.arrival_stamp / 1e9)):
            return
        self.check_cube_stream(now)
        self.check_policy_start(fk, q, cube)
        self.last_update = self.generated = now
        self.preparing = False
        self.report('policy_started', cube_seq=self.seq)

    def compensate_lag(self, target, fk, q=None):
        """Real arm only: integrate the XYZ gap between the wrist target and FK so
        a compliant servo that stalls short of a small step still advances."""
        gain = float(self.arm.real.get('xy_lag_gain') or 0)
        if target is None or not self.args.real or gain <= 0:
            return target
        limit = positive(self.arm.real['xy_lag_limit_m'], 'xy_lag_limit_m')
        gap = np.asarray(target.frame_xyz, float) - np.asarray(fk, float)
        here = np.asarray(fk, float)
        moved = None if self.lag_fk is None else float(np.linalg.norm(here - self.lag_fk))
        self.lag_fk = here
        if moved is not None and moved < float(self.arm.real.get('xy_lag_stall_m') or 5e-4):
            # Integrate only while the wrist is stalled short of its target.
            self.xy_lag = np.clip(self.xy_lag + gain * gap, -limit, limit)
        else:
            # While the arm moves, bleed the correction off to avoid overshoot.
            self.xy_lag *= float(self.arm.real.get('xy_lag_decay') or .8)
        x, y, z = target.frame_xyz
        # The correction itself never pushes a target out of the IK workspace.
        limits, margin = self.arm.hardware['pose_range_limit'], 1e-3
        def bound(value, base, key):
            low, high = limits[key]
            return min(max(value, min(base, low + margin)), max(base, high - margin))
        nz = bound(z + float(self.xy_lag[2]), z, 'Z_LIMIT')
        nx = bound(x + float(self.xy_lag[0]), x, 'X_LIMIT')
        ny = bound(y + float(self.xy_lag[1]), y, 'Y_LIMIT')
        radius = math.hypot(nx, ny)
        high = max(math.hypot(x, y), limits['RADIUS_LIMIT'][1] - margin)
        if radius > high:
            nx, ny = nx * high / radius, ny * high / radius
        out = replace(target, frame_xyz=(nx, ny, nz))
        if q is None or math.hypot(nx, ny) < float(self.arm.real.get('xy_lag_reach_check_m') or .37):
            return out
        # Near full extension the raised target may leave the fixed-pitch reach:
        # drop the Z part, then the whole correction, rather than stop on IK.
        from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import solve
        for xyz in ((nx, ny, nz), (nx, ny, z), (x, y, z)):
            try:
                solve(np.asarray(q[:5], float), xyz, target.pitch, roll=target.roll)
            except ValueError:
                continue
            if xyz != (nx, ny, nz):
                self.xy_lag[2] = 0.0 if xyz[2] == z else self.xy_lag[2]
                if xyz == (x, y, z):
                    self.xy_lag[:] = 0.0
            return replace(target, frame_xyz=xyz)
        return target

    def step(self):
        if self.started is None:
            return
        now = time.monotonic()
        q, fk, cube = self.check(now)
        if self.preparing:
            self.ready_step(now, q, fk)
            return
        if self.single is not None:
            sample = {} if self.run_id is not None else None
            target, fields = self.single_command(now, q, fk, cube, sample)
            # Recheck sensor and acknowledgement deadlines after policy inference and IK.
            now = time.monotonic()
            self.check(now)
            if not target.opened:
                self.single.interrupt_placement()
            self.target = target
            if self.args.real:
                self.target, self.xy_lag = single_lag_target(
                    self.arm, target, fk, q, self.lag_fk, self.xy_lag)
                self.lag_fk = np.asarray(fk).copy()
            self.generated = self.last_update = now
            fields['elapsed_s'] = now - self.started
            if sample is not None:
                sample['policy_target'] = sample['target']
                sample['target'] = asdict(self.target)
                self.step_index = 0 if self.step_index is None else self.step_index + 1
                fields.update(run_id=self.run_id, step_index=self.step_index)
                self.report('policy_sample', real=self.args.real, **self.single.metadata, **sample, **fields)
            self.report('step', **fields)
            return
        if self.predict is None:
            if self.ack_at is not None or not self.args.real:
                self.target = self.manual
            self.generated = now
            return
        controller = self.arm.controller
        if controller.phase == Phase.HOLD and self.last_hold_capture == self.capture:
            # Keep commanding the same retreat pose while waiting for a fresh frame:
            # the gripper must clear the camera's view before the cube can be seen.
            if self.target is not None:
                self.generated = time.monotonic()
            return
        state = self.arm.state(fk, q, cube)
        grace = float(self.arm.real.get('hold_occlusion_grace_s') or 0.0)
        if (self.occluded_since is not None and controller.phase in (Phase.RETREAT, Phase.HOLD)
                and time.monotonic() - self.occluded_since > grace):
            # An estimated position cannot prove continuous placement in the goal.
            state = replace(state, bottom_inside=False)
        if self.args.real and not self.arm.height_known(cube):
            raise ValueError('missing cube height evidence')
        if controller.phase == Phase.CLOSE:
            # An empty gripper also crosses the calibrated contact-angle band
            # while closing. Require it to settle on a later measured sample.
            sample_time = self.samples['fk'][1]
            previous = self.grasp_sample
            settled = (state.grasped and previous is not None and sample_time > previous[0]
                       and abs(float(q[5]) - previous[1]) <= self.arm.encoder_tick)
            self.grasp_sample = (sample_time, float(q[5])) if state.grasped else None
            state = replace(state, grasped=bool(settled))
        action = self.predict(controller, state) if controller.policy_active else (0, 0)
        now = time.monotonic()
        self.check(now)
        cmd, _ = controller.update(state, action, now - self.last_update)
        self.last_update = now
        self.last_hold_capture = self.capture if cmd.phase == Phase.HOLD else None
        self.report('step', phase=cmd.phase.name, elapsed_s=controller.elapsed_s,
                    action_xy=cmd.applied_action_xy, cube_seq=self.seq, cube_session=self.cube_session)
        if cmd.done:
            self.stop(cmd.reason, cmd.success)
            return
        if getattr(self.args, 'hover', False) and cmd.phase != Phase.APPROACH:
            # Calibration: stop above the cube with the grasp yaw, before descending.
            self.report('hover', frame_xyz=list(fk), joints=q.tolist(), cube=cube)
            self.stop('hover_reached', True)
            return
        self.target = self.compensate_lag(self.arm.target(cmd, q), fk, q)
        self.generated = now

    def output(self):
        if self.started is None:
            return None
        now = time.monotonic()
        q, xyz, _ = self.check(now)
        if self.preparing and self.args.real:
            ready.check_pose(self.arm, q, xyz)
            if self.index > self.opening_end:
                self.arm.require_open(q[5])
            elif q[5] > self.path[self.index][0][5] + self.arm.real['joint_tolerance_rad']:
                raise ValueError('ready: gripper ahead of opening target')
            if np.max(np.abs(q - self.path[self.index][0])) > self.ready_abort():
                raise ValueError('ready tracking error')
        if self.target is not None and now - self.generated > self.ik_timeout:
            raise ValueError('expired control command')
        return self.target

    def sent(self, stamp):
        now = time.monotonic()
        if self.single is not None and not self.preparing:
            self.last_sent_open = self.target is not None and self.target.opened
        if self.first_sent is None:
            self.first_sent = now
        self.pending[stamp] = now


def run(args):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, Float32, String
    from std_srvs.srv import Trigger

    config = read_yaml(args.config)
    if getattr(args, 'ready_pose', None):
        config = ready.with_recorded_pose(config, args.ready_pose)
    if args.mode == 'policy' and not getattr(args, 'single_policy', False):
        config = policy_config(config, args.config, args.model)
    topics = config['real']
    rclpy.init()
    node = Node('g15_control')
    log = None
    trial = None
    try:
        status = node.create_publisher(String, topics['status_topic'], 10)
        if args.record:
            path = Path(args.record)
            path.mkdir(parents=True, exist_ok=True)
            log = (path / 'control.jsonl').open('x', encoding='utf-8')

        def report(event, **fields):
            line = json.dumps(dict(event=event, monotonic_s=time.monotonic(), **fields),
                              allow_nan=False, ensure_ascii=False)
            # Detailed joint traces belong in the local record, not the status stream.
            if event not in ('ready_tracking', 'ik_target', 'policy_sample', 'ik_feedback'):
                status.publish(String(data=line))
            if log:
                log.write(line + '\n')
                # The following step / status event flushes the detailed local records.
                if event not in ('policy_sample', 'ik_feedback'):
                    log.flush()
            if event in ('started', 'finished', 'monitor'):
                node.get_logger().info(line)

        trial = Trial(args, config, report)

        # FK echoes the driver's original stamp. Pair by measurement time
        # even when DDS delivers the derived pose before the raw joints.
        joint_history, fk_history = {}, {}

        def pair(stamp, history, value):
            ns = stamp.sec * 10**9 + stamp.nanosec
            history[ns] = (value, time.monotonic())
            if len(history) > 32:
                history.pop(min(history))
            if ns not in joint_history or ns not in fk_history:
                return
            q, joint_time = joint_history.pop(ns)
            xyz, fk_time = fk_history.pop(ns)
            if ns <= trial.stamps.get('fk', -1):
                return
            if trial.started is not None and time.monotonic() - min(joint_time, fk_time) > trial.feedback_timeout:
                trial.stop('stale joint/FK pair')
                trial.samples.pop('fk', None)
                return
            trial.fk_joints = q
            trial.receive('fk', lambda: xyz, stamp)
            if 'fk' in trial.samples:
                trial.samples['fk'] = (xyz, min(joint_time, fk_time))

        def joints(msg):
            def parse():
                if len(msg.name) != len(set(msg.name)) or len(msg.name) != len(msg.position):
                    raise ValueError('malformed JointState')
                values = dict(zip(msg.name, msg.position))
                return trial.arm.feedback([values[k] for k in JOINTS])
            trial.receive('joints', parse, msg.header.stamp)
            if 'joints' in trial.samples:
                pair(msg.header.stamp, joint_history, trial.samples['joints'][0])

        def pose(msg):
            def parse():
                if msg.header.frame_id != 'base_link':
                    raise ValueError('invalid FK frame')
                p = msg.pose.position
                return vector((p.x, p.y, p.z), 3, 'FK position')
            try:
                pair(msg.header.stamp, fk_history, parse())
            except (ValueError, TypeError) as exc:
                trial.samples.pop('fk', None)
                trial.stop(f'invalid fk: {exc}')

        def ik(msg):
            try:
                trial.feedback(json.loads(msg.data))
            except (KeyError, ValueError, TypeError):
                trial.stop('invalid IK feedback')

        # Keep enough history to join FK and joint samples by source stamp.
        # Only the latest matched pair within the watchdog is used.
        depth = 10
        node.create_subscription(JointState, topics['joint_states_topic'], joints, depth)
        node.create_subscription(PoseStamped, topics['ee_pose_topic'], pose, depth)
        if args.mode == 'policy' or (args.mode == 'manual' and not args.real):
            # The manual dry-run also serves as the camera monitor.
            node.create_subscription(String, config['vision']['observation_topic'],
                                     lambda msg: trial.receive_cube(msg.data), 1)
        node.create_subscription(String, '/g15/ik_status', ik, 10)
        if getattr(args, 'check_start', False):
            # Exit before any command publisher, start service or control timer exists.
            from robot.preflight import check_start
            result = check_start(node, trial, rclpy)
            report('preflight', **result)
            print('G15 사전 점검 통과', json.dumps(result, ensure_ascii=False))
            return
        if args.real and log and (args.mode == 'ready' or trial.prepare_first):
            def record_ik_target(msg):
                if trial.started is not None and trial.preparing:
                    report('ik_target', names=list(msg.name), positions=list(msg.position),
                           stamp_ns=msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec)
            node.create_subscription(JointState, '/joint_targets', record_ik_target, depth)
        if args.real:
            pose_pub = node.create_publisher(PoseStamped, topics['target_pose_topic'], 10)
            roll_pub = node.create_publisher(Float32, topics['wrist_roll_topic'], 10)
            grip_pub = node.create_publisher(Bool, topics['gripper_open_topic'], 10)
            cycle_pub = node.create_publisher(String, '/g15/command_cycle', 10)

        def start(request, response):
            try:
                trial.start()
                response.success, response.message = True, 'started'
            except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                response.success, response.message = False, str(exc)
            return response

        def stop(request, response):
            trial.stop('operator_stop')
            response.success, response.message = True, 'stopped'
            return response

        start_name = '/g15/ready/start' if args.mode == 'ready' else topics['start_service']
        node.create_service(Trigger, start_name, start)
        node.create_service(Trigger, '/g15/stop', stop)

        def publish():
            if args.real and trial.started is not None:
                if any(node.count_publishers(name) > 1 for name in
                       (topics['target_pose_topic'], topics['wrist_roll_topic'],
                        topics['gripper_open_topic'], '/g15/command_cycle')):
                    trial.stop('conflicting command publisher')
                    return
            target = trial.output()
            if target is None:
                return
            if not args.real:
                if not trial.preparing:
                    report('planned', **asdict(target), **trial.command_keys())
                return
            msg = PoseStamped()
            stamp = node.get_clock().now()
            msg.header.stamp = stamp.to_msg()
            msg.header.frame_id = 'base_link'
            p, o = msg.pose.position, msg.pose.orientation
            p.x, p.y, p.z = map(float, target.frame_xyz)
            o.y, o.w = math.sin(target.pitch / 2), math.cos(target.pitch / 2)
            roll = struct.unpack('f', struct.pack('f', target.roll))[0]
            cycle = dict(stamp_ns=stamp.nanoseconds, roll=roll, open=target.opened,
                         gripper_rad=target.gripper_rad)
            roll_pub.publish(Float32(data=roll))
            grip_pub.publish(Bool(data=target.opened))
            pose_pub.publish(msg)
            cycle_pub.publish(String(data=json.dumps(cycle)))
            trial.sent(stamp.nanoseconds)
            report('published', **asdict(target), stamp_ns=stamp.nanoseconds, **trial.command_keys())

        def monitor():
            now = time.monotonic()
            frames = {}
            for key, (value, received) in trial.samples.items():
                frames[key] = dict(value=value.tolist() if isinstance(value, np.ndarray) else value,
                                   age_s=now - received)
            report('monitor', samples=frames, running=trial.started is not None,
                   cube_rx_age_s=None if trial.last_cube_rx is None else now - trial.last_cube_rx,
                   cube_occluded=trial.occluded_since is not None,
                   target=asdict(trial.target) if trial.target else None)

        def guarded(callback):
            def invoke():
                try:
                    callback()
                except (ValueError, KeyError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                    trial.stop(str(exc))
            return invoke

        def step_and_publish():
            # In single-policy mode each fresh inference owns its publication.
            # A ready -> policy handoff has no inference on that tick.
            policy_tick = trial.single is not None and not trial.preparing and trial.started is not None
            trial.step()
            if policy_tick and trial.started is not None:
                publish()

        def periodic_publish():
            if trial.single is None or trial.preparing:
                publish()

        steady = Clock(clock_type=ClockType.STEADY_TIME)
        hz = positive(config['control']['real_publish_hz'], 'real_publish_hz')
        node.create_timer(trial.period, guarded(step_and_publish), clock=steady)
        node.create_timer(1 / hz, guarded(periodic_publish), clock=steady)
        node.create_timer(1.0, monitor, clock=steady)
        node.create_timer(.02, guarded(trial.watchdog), clock=steady)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if trial is not None and rclpy.ok():
                trial.stop('shutdown')
        finally:
            if log:
                log.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
