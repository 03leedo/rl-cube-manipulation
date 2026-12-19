"""ROS transport for robot.control. All subscribers and timers run on one executor."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from robot.adapter import Arm, JOINTS, cube_packet, forward_matrix, load_policy, policy_config, positive, read_yaml, vector
from robot.full_control import closing_target
from robot.control import Phase
from robot import ready


def blend_target(previous, current, fraction):
    """One policy interval of linear interpolation, never extrapolate."""
    if (previous is None or current is None or previous.fallback or current.fallback
            or previous.opened != current.opened or previous.gripper_rad != current.gripper_rad):
        return current
    if fraction >= 1:
        return current
    k = max(0., fraction)
    def mix(a, b):
        return a + (b - a) * k
    return replace(current, frame_xyz=tuple(map(mix, previous.frame_xyz, current.frame_xyz)),
                   pitch=mix(previous.pitch, current.pitch), roll=mix(previous.roll, current.roll))


def smooth_pose(history, target, now):
    """Causal 50 Hz FIR. Never replay stale, fallback or pre-grip samples."""
    if target is None or target.fallback:
        history.clear()
        return target
    if history:
        stamp, last = history[-1]
        if (not 0 < now - stamp <= .04 or now - history[0][0] > .06
                or last.opened != target.opened or last.gripper_rad != target.gripper_rad):
            history.clear()
    history.append((now, target))
    if len(history) == 1:
        return target
    previous, older = history[-2][1], history[0][1]
    del history[:-2]
    def average(a, b, c):
        return .4*a + .4*b + .2*c
    return replace(target, frame_xyz=tuple(map(average, target.frame_xyz, previous.frame_xyz, older.frame_xyz)),
                   pitch=average(target.pitch, previous.pitch, older.pitch),
                   roll=average(target.roll, previous.roll, older.roll))


class Trial:
    def __init__(self, args, config, report, ros_now_s=None, cached_predict=None):
        self.args = args
        self.cfg = config
        self.report = report
        self.ros_now_s = ros_now_s
        self.arm = Arm(config)
        self.period = positive(config['control']['policy_period_s'], 'policy_period_s')
        self.sync_ready = (str(getattr(args,'ready_pose','')) in (
                           'runs/servo_c_low50_xy5r/join_low.yaml',
                           'runs/servo_c_low50_ga3b/join_low.yaml', 'runs/servo_c_low50_ga3f/join_low.yaml')
                           and getattr(args,'standby',False) and args.real and config['control']['real_publish_hz']==50)
        if self.sync_ready:
            self.arm.ready_tick_s = .035
            self.arm.ready_half = str(args.ready_pose) == 'runs/servo_c_low50_ga3f/join_low.yaml'
        self.midpoint_stamp = None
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
        self.lead_anchor = None
        self.target = None
        self.predict = None
        self.preparing = False
        self.prepare_first = args.mode == 'policy' and getattr(args, 'prepare_first', False)
        self.pending = {}
        # 가림 동안 마지막 유효 큐브 관측을 더 쓰는 시간(초). 없거나 0이면 기존처럼 무효 한 번에 멈춘다.
        hold = config['real'].get('occlusion_hold_s') or 0.0
        if not isinstance(hold, (int, float)) or isinstance(hold, bool) or not math.isfinite(hold) or hold < 0:
            raise ValueError('occlusion_hold_s must be a non-negative number')
        self.occlusion_hold = float(hold)
        self.occluded_since = None
        if args.mode == 'policy':
            self.arm.configure_policy()
            self.predict = cached_predict if cached_predict is not None else load_policy(args.model, Path(args.config), config)

    def stop(self, reason, success=False):
        if self.started is not None:
            elapsed = time.monotonic() - self.started
            self.started = self.target = None
            if self.occluded_since is not None:
                self.samples.pop('cube', None)
                self.occluded_since = None
            self.pending.clear()
            self.report('finished', elapsed_s=elapsed, reason=reason, success=success)

    def occlusion_allowed(self):
        return (self.needs_cube() and self.occlusion_hold > 0.0 and self.started is not None
                and 'cube' in self.samples)

    def free(self):
        """단계 없는 정책인지 (robot/free_control.py). 단계별 처리·보정을 하나도 쓰지 않는다."""
        return bool(getattr(getattr(self.arm, 'controller', None), 'free', False))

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
                self.report('occluded', phase=self.arm.controller.phase.name, reason=packet['reason'])
            if not self.free():               # 단계 없는 정책은 step()에서 hold_occlusion_grace_s로 판정한다
                self.arm.controller.interrupt_hold()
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
        if self.preparing and self.args.mode == 'policy':
            # A ready pose whose first SAC target the IK refuses would stop the run on
            # its first step: re-solve it at the policy pitch (always with --from-current).
            self.align_ready(joints, from_current=getattr(self.args, 'from_current', False))
        if self.preparing:
            self.arrival_time = None
            self.path = ready.plan(self.arm, joints, fk, self.period,
                                   open_empty_gripper=getattr(self.args, 'open_empty_gripper', False))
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
        self.pose_history = []
        self.previous_policy_target = None
        self.started = self.last_update = self.generated = now
        self.lead_anchor = None
        self.plan_done = time.monotonic() if self.preparing else 0.0
        if self.preparing:
            # The first waypoint is generated when planning finishes.
            self.generated = self.waypoint_since = self.plan_done
        self.occluded_since = None
        self.grasp_sample = None
        self.xy_lag = np.zeros(3)
        self.lag_fk = None
        self.z_sag = 0.0
        self.last_hold_capture = None
        self.ack_at = None
        self.first_sent = None
        self.pending.clear()
        policy = {}
        if self.args.mode == 'policy':
            policy = dict(model=str(self.args.model),
                          policy_phases=[p.name for p in getattr(self.arm.controller, 'POLICY_PHASES',
                                                                self.arm.controller.config.policy_phases)])
        self.report('started', mode=self.args.mode, real=self.args.real, **policy)

    def align_from_current(self, joints):
        """Use the current wrist position, re-solved at the policy's fixed tool pitch,
        as this trial's ready goal: only the wrist turns into the policy posture."""
        self.align_ready(joints, from_current=True)

    def joined_low(self):
        return (getattr(self.args, 'configured_ready', False)
                and str(getattr(self.args, 'ready_pose', '')) in (
                    'runs/servo_c_low50_xy3/join_low.yaml', 'runs/servo_c_low50_xy4/join_low.yaml',
                    'runs/servo_c_low50_xy5/join_low.yaml',
                    'runs/servo_c_low50_xy5r/join_low.yaml',
                    'runs/servo_c_low50_xy5z/join_low.yaml',
                    'runs/servo_c_low50_ga1/join_low.yaml', 'runs/servo_c_low50_ga3/join_low.yaml',
                    'runs/servo_c_low50_ga3b/join_low.yaml', 'runs/servo_c_low50_ga3f/join_low.yaml',
                    'runs/kwak_low50/join_low.yaml', 'runs/steady_low50/join_low.yaml',
                    'runs/steady4_low50/join_low.yaml', 'runs/carry_low50/join_low.yaml'))

    def checked_first(self, cmd, q):
        from robot.adapter import solve
        u = self.arm.target(cmd, q, strict=True)
        if cmd.done or not u.opened or u.fallback:
            raise ValueError('invalid initial command')
        sol = solve(q[:5], u.frame_xyz, u.pitch, roll=float(np.float32(u.roll)))
        tick = self.arm.encoder_tick
        ticks = np.rint(sol / tick) * tick
        delta = np.max(np.abs(ticks - q[:5]))
        if not (np.linalg.norm(forward_matrix(ticks)[:3, 3] - u.frame_xyz) < .001
                and abs(sum(ticks[1:4]) - u.pitch) < .005 and delta < .08):
            raise ValueError(f'initial IK or joint step outside bounds: {delta}')
        ready.check_pose(self.arm, np.r_[ticks, u.gripper_rad])
        return u

    def align_ready(self, joints, from_current=False):
        if self.joined_low():
            # Free policy predicts its own first target. Validate that exact target.
            if from_current or not self.free() or 'cube' not in self.samples:
                raise ValueError('joined start needs live cube and free policy')
            cube, stamp = self.samples['cube']
            if max(time.monotonic() - stamp, self.capture_age(cube)) > self.timeout:
                raise ValueError('stale cube before preparation')
            q = self.arm.ready_goal()
            ready.check_pose(self.arm, q)
            state = self.check_policy_start(forward_matrix(q[:5])[:3, 3], q, cube)
            ctrl = self.arm.controller
            cmd, _ = ctrl.update(state, self.predict(ctrl, state), 0.)
            self.checked_first(cmd, q)
            ctrl.reset()
            self.arm.reset_held()
            return
        try:
            target = ready.align_for_policy(self.arm, joints, from_current=from_current)
        except ValueError as error:
            prefix = 'from-current' if from_current else 'ready'
            raise ValueError(f'{prefix}: {error}') from error
        if target is not None:
            self.report('from_current_goal' if from_current else 'ready_goal_realigned',
                        joints=target.tolist(),
                        frame_xyz=forward_matrix(target[:5])[:3, 3].tolist())

    def check_policy_start(self, fk, joints, cube):
        controller = self.arm.controller
        controller.reset()
        self.arm.reset_held()
        state = self.arm.state(fk, joints, cube)
        if not state.gripper_open or state.grasped:
            raise ValueError('empty open gripper required')
        if (self.args.real or getattr(self.args, 'check_start', False)) and not state.supported:
            raise ValueError('initial cube support unconfirmed: check height evidence')
        return state

    def feedback(self, payload):
        if self.started is None:
            return
        stamp = payload['stamp_ns']
        if stamp not in self.pending:
            return
        now = time.monotonic()
        if self.ik_expired(now) or now - self.pending[stamp] > self.ik_timeout:
            self.stop('IK feedback timeout')
        elif payload.get('ok') is not True:
            self.stop('IK: ' + str(payload.get('reason', 'rejected')))
        else:
            self.ack_at = now
            if self.preparing and self.first_ack is None and stamp != getattr(self,'midpoint_stamp',None):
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
            tolerance = self.arm.real['joint_tolerance_rad']
            if self.index == len(self.path) - 1:
                # Let the final waypoint settle under the existing absolute deadline.
                tolerance = min(tolerance, positive(self.arm.real.get('ready_tolerance_rad', tolerance),
                                                    'ready_tolerance_rad'))
            if error > tolerance:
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

    def lead_target(self, controller, state, cmd):
        """Real arm, xyz_sac only: let APPROACH/LIFT/TRANSPORT policy steps accumulate on the last target.

        The full controller targets the measured grasp centre plus one policy step (8 mm).
        Carrying the cube, the low-gain real servos sag and lag, so every new target restarted
        from the lagging measurement and the arm crept (12/18 xyz_sac: TRANSPORT 3~4 mm/s,
        phase_timeout). The policy still decides the direction and size of every step; here
        the step is only added to the previous target. XY lead over the measurement is capped
        by real.policy_target_lead_m and the distance to the goal point (cube before the grasp,
        place point after). Z is not stacked (compensate_sag handles the height). APPROACH was
        added after the 12/18 4th xyz run: the arm crept toward the cube at 1.5 cm/s while the
        policy asked for 16 cm/s and hit phase_timeout:APPROACH. CLOSE is unchanged. 0 or missing: off.
        """
        lead = float(self.arm.real.get('policy_target_lead_m') or 0.0)
        if (self.args.real and lead > 0.0 and cmd.policy_used and cmd.phase == Phase.CLOSE
                and getattr(controller, 'all_phases', False)):
            anchor = self.lead_anchor
            xyz = closing_target(None if anchor is None or anchor[0] != cmd.phase else anchor[1],
                                 state.eef_position_m[:3], cmd.target_position_m[:3], lead)
            self.lead_anchor = (cmd.phase, np.asarray(xyz, float))
            return replace(cmd, target_position_m=xyz)
        if (not self.args.real or lead <= 0.0 or not cmd.policy_used
                or not hasattr(controller, 'max_height')
                or cmd.phase not in (Phase.APPROACH, Phase.LIFT, Phase.TRANSPORT)):
            self.lead_anchor = None
            return cmd
        measured = np.asarray(state.eef_position_m[:3], float)
        step = np.asarray(cmd.target_position_m[:3], float) - measured
        anchor = self.lead_anchor
        base = measured if anchor is None or anchor[0] != cmd.phase else anchor[1]
        ahead = base + step - measured
        goal = np.asarray(controller.goal_xy(state), float)
        cap = max(min(lead, float(np.linalg.norm(goal - measured[:2]))), float(np.linalg.norm(step[:2])))
        size = float(np.linalg.norm(ahead[:2]))
        if size > cap:
            ahead[:2] *= cap / size
        # Z stays measured + one policy step: compensate_sag owns the height. Stacking Z here
        # as well made two integrators chase one gap and the wrist bobbed (12/18 3rd xyz run).
        ahead[2] = float(step[2])
        xyz = measured + ahead
        xyz[2] = float(cmd.target_position_m[2])
        self.lead_anchor = (cmd.phase, xyz)
        return replace(cmd, target_position_m=tuple(float(v) for v in xyz))

    def compensate_sag(self, target, fk, q, phase):
        """Real arm only: integral feedback on wrist height under the policy.

        Reaching forward the real servos sag below the commanded height, which the sim
        never did. Carrying the cube at x 0.40: command 6~6.8 cm, FK 3.3~5 cm (12/18 xyz_sac),
        so the policy kept asking for +Z and never placed. Before the grasp the same sag
        pulled the open jaws down to the cube while the policy asked for +Z, and the jaws
        pushed the cube 8 cm forward (12/18 4th xyz run, phase_timeout:APPROACH). Every step
        the gap (target z - FK z) is integrated and the wrist target is raised by it. Only
        upward (a wrist pressed on the table or cube never pushes down further), bounded by
        real.z_sag_limit_m, the Z workspace and the fixed-pitch IK. During CLOSE the value
        is held, not integrated, so the jaws close at the height where the grasp was decided.
        It changes where the servo is sent, never what the policy decides.
        real.z_sag_gain 0 or missing: off.
        """
        gain = float(self.arm.real.get('z_sag_gain') or 0.0)
        if target is None or not self.args.real or gain <= 0.0:
            return target
        limit = positive(self.arm.real['z_sag_limit_m'], 'z_sag_limit_m')
        x, y, z = target.frame_xyz
        if phase != Phase.CLOSE:
            gap = float(z) - float(fk[2])  # desired (policy) height minus measured
            self.z_sag = min(limit, max(0.0, self.z_sag + gain * gap))
        if self.z_sag <= 0.0:
            return target
        high = self.arm.hardware['pose_range_limit']['Z_LIMIT'][1] - 1e-3
        from ros2_ws.src.week06_ee_control.week06_ee_control.cartesian import solve
        for part in (1.0, 0.5, 0.0):
            nz = min(max(float(z), high), float(z) + part * self.z_sag)
            if q is None or part == 0.0:
                return replace(target, frame_xyz=(x, y, nz))
            try:
                solve(np.asarray(q[:5], float), (x, y, nz), target.pitch, roll=target.roll)
            except ValueError:
                continue
            if part < 1.0:
                self.z_sag *= part
            return replace(target, frame_xyz=(x, y, nz))

    def compensate_lag(self, target, fk, q=None):
        """Real arm only: integrate the XYZ gap between the wrist target and FK so
        a compliant servo that stalls short of a small step still advances."""
        gain = float(self.arm.real.get('xy_lag_gain') or 0)
        if target is None or not self.args.real or gain <= 0:
            return target
        limit = positive(self.arm.real['xy_lag_limit_m'], 'xy_lag_limit_m')
        gap = np.asarray(target.frame_xyz, float) - np.asarray(fk, float)
        if getattr(self, 'z_sag', 0.0) > 0.0:
            # compensate_sag owns Z while the cube is held: do not integrate the same gap twice.
            gap[2] = 0.0
            self.xy_lag[2] = 0.0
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
            if not self.sync_ready or self.arrival_time is not None:
                self.ready_step(now, q, fk)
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
        estimated_inside = state.bottom_inside
        grace = float(self.arm.real.get('hold_occlusion_grace_s') or 0.0)
        if (self.occluded_since is not None and (self.free() or controller.phase in (Phase.RETREAT, Phase.HOLD))
                and time.monotonic() - self.occluded_since > grace):
            # An estimated position cannot prove continuous placement in the goal.
            state = replace(state, bottom_inside=False)
        if self.args.real and not self.arm.height_known(cube):
            raise ValueError('missing cube height evidence')
        if self.free() or controller.phase == Phase.CLOSE:
            # An empty gripper also crosses the calibrated contact-angle band
            # while closing. Require it to settle on a later measured sample.
            sample_time = self.samples['fk'][1]
            previous = self.grasp_sample
            settled = (state.grasped and previous is not None and sample_time > previous[0]
                       and abs(float(q[5]) - previous[1]) <= self.arm.encoder_tick)
            self.grasp_sample = (sample_time, float(q[5])) if state.grasped else None
            state = replace(state, grasped=bool(settled))
        # 가려진 동안의 '칸 밖' 처리는 성공 판정에만 쓴다. 단계 없는 정책의 입력에 넣으면 바르게 놓고도 다시 잡는다 (12/18).
        seen = replace(state, bottom_inside=estimated_inside) if self.free() else state
        action = (self.predict(controller, seen) if controller.policy_active
                  else (0,) * getattr(controller, 'ACTION_SIZE', 2))
        now = time.monotonic()
        self.check(now)
        cmd, _ = controller.update(state, action, now - self.last_update)
        self.last_update = now
        self.last_hold_capture = self.capture if cmd.phase == Phase.HOLD else None
        self.report('step', phase='POLICY' if self.free() else cmd.phase.name, elapsed_s=controller.elapsed_s,
                    action_xy=cmd.applied_action_xy, cube_seq=self.seq, cube_session=self.cube_session)
        if cmd.done:
            self.stop(cmd.reason, cmd.success)
            return
        if getattr(self.args, 'hover', False) and cmd.phase != Phase.APPROACH:
            # Calibration: stop above the cube with the grasp yaw, before descending.
            self.report('hover', frame_xyz=list(fk), joints=q.tolist(), cube=cube)
            self.stop('hover_reached', True)
            return
        if self.free():
            # 목표 누적은 제어기가 모든 순간에 같은 식으로 한다. 단계별 추종 보정은 쓰지 않는다.
            self.previous_policy_target = self.target
            if self.target is None and self.joined_low():
                self.arm.ready(q)
                self.target = self.checked_first(cmd, q)
            else:
                self.target = self.arm.target(cmd, q)
            self.generated = now
            return
        cmd = self.lead_target(controller, state, cmd)
        self.target = self.compensate_lag(self.compensate_sag(self.arm.target(cmd, q), fk, q, cmd.phase), fk, q)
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
        if (self.preparing and self.target is not None and self.first_sent is None
                and self.index > 0 and getattr(self.arm,'ready_half',False)):
            return self.arm.ready_midpoints[self.index]
        if (not self.preparing and self.args.real and self.predict is not None
                and self.free() and self.cfg['control']['real_publish_hz'] == 50
                and self.cfg['real'].get('interpolate_policy_targets', False)):
            target = blend_target(self.previous_policy_target, self.target, (now - self.generated) / self.period)
            if self.cfg['real'].get('smooth_pose_50hz', False):
                return smooth_pose(self.pose_history, target, now)
            return target
        return self.target

    def sent(self, stamp):
        now = time.monotonic()
        if self.first_sent is None:
            self.first_sent = now
            if self.preparing and self.index > 0 and getattr(self.arm,'ready_half',False):
                self.midpoint_stamp = stamp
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
    if args.mode == 'policy':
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
            if event not in ('ready_tracking', 'ik_target'):
                status.publish(String(data=line))
            if log:
                log.write(line + '\n')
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

        repeat = getattr(args, 'standby', False)
        cancelled = False

        def stop(request, response):
            nonlocal cancelled
            if repeat and trial.started is None:
                cancelled = True
            trial.stop('operator_stop')
            response.success, response.message = True, 'stopped'
            return response

        start_name = '/g15/ready/start' if args.mode == 'ready' else topics['start_service']
        if not repeat:
            node.create_service(Trigger, start_name, start)
        node.create_service(Trigger, '/g15/stop', stop)

        def publish():
            if args.real and trial.started is not None:
                if any(node.count_publishers(name) > 1 for name in
                       (topics['target_pose_topic'], topics['wrist_roll_topic'],
                        topics['gripper_open_topic'], '/g15/command_cycle')):
                    trial.stop('conflicting command publisher')
                    return
            # Advance only at publish boundaries, after the original matched IK + fresh FK
            # checks. No skipped points or catch-up bursts after a delayed callback.
            if (trial.sync_ready and trial.started is not None and trial.preparing
                    and trial.arrival_time is None and trial.first_sent is not None):
                now = time.monotonic()
                if now - trial.first_sent >= trial.arm.ready_tick_s:
                    q, fk, _ = trial.check(now)
                    trial.ready_step(now, q, fk)
            target = trial.output()
            if target is None:
                return
            if not args.real:
                if not trial.preparing:
                    report('planned', **asdict(target))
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
            report('published', **asdict(target), stamp_ns=stamp.nanoseconds)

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

        steady = Clock(clock_type=ClockType.STEADY_TIME)
        hz = positive(config['control']['real_publish_hz'], 'real_publish_hz')
        if repeat:
            from robot import standby as sb
            from robot.preflight import check_start
            from std_msgs.msg import Bool
            import sys
            sb.require(sys.stdin.isatty() and trial.joined_low() and trial.free()
                       and args.real and args.record and trial.prepare_first
                       and not args.open_empty_gripper, 'invalid session options')
            torque = node.create_publisher(Bool, '/safety/torque_enable', 1)
            model = trial.predict
            discovery_end = time.monotonic()+6
            while time.monotonic() < discovery_end:
                rclpy.spin_once(node, timeout_sec=.02)
                try:
                    sb.graph(node,config)
                    if torque.get_subscription_count() == 1:
                        break
                except ValueError:
                    pass
            else:
                raise ValueError('ROS graph unavailable')
            count = 0
            while rclpy.ok() and not cancelled:
                sb.release(node,trial,rclpy,torque,Bool)
                if cancelled:
                    break
                if count:
                    log.close()
                    log = (path / f'control_{count+1:03d}.jsonl').open('x', encoding='utf-8')
                    joint_history.clear()
                    fk_history.clear()
                    trial = Trial(args, config, report, cached_predict=model)
                count += 1
                sb.wait_for_setup(node,trial,rclpy,lambda: cancelled)
                try:
                    result = check_start(node,trial,rclpy,graph_check=sb.graph)
                    report('preflight',**result)
                    start_time = sb.standby(node,trial,rclpy,torque,Bool,result['cube_xy_m'],lambda: cancelled)
                    if start_time is None:
                        continue
                except ValueError as exc:
                    if cancelled or trial.started is not None or not sb.is_off() or str(exc)=='cancelled':
                        raise
                    print('무동작 재점검:',exc,flush=True)
                    continue
                timers = [node.create_timer(trial.period, guarded(trial.step), clock=steady),
                          node.create_timer(1/hz, guarded(publish), clock=steady),
                          node.create_timer(1., monitor, clock=steady),
                          node.create_timer(.02, guarded(trial.watchdog), clock=steady)]
                try:
                    while rclpy.ok() and trial.started is not None:
                        rclpy.spin_once(node, timeout_sec=.02)
                finally:
                    for timer in timers:
                        node.destroy_timer(timer)
                print('go부터 종료까지 %.3f초 | 토크 유지 중' % (time.monotonic()-start_time),flush=True)
            return
        node.create_timer(trial.period, guarded(trial.step), clock=steady)
        node.create_timer(1 / hz, guarded(publish), clock=steady)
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
