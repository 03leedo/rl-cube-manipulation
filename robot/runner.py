"""ROS transport for robot.control. All subscribers and timers run on one executor."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from robot.adapter import Arm, JOINTS, cube_packet, load_policy, positive, read_yaml, vector
from robot.control import Phase

# 탑뷰에서 그리퍼가 큐브를 가려도 마지막 관측을 쓸 수 있는 단계 (#50).
# 큐브가 가만히 있거나(접근·놓은 뒤) 잡는 중심과 XY가 같이 있는(하강·닫기·들기·내리기) 단계다.
# 잡은 동안(들기·운반·내리기)과 놓은 직후는 큐브 위치를 그리퍼에서 얻으므로(#53) 만료 없이 기다린다.
OCCLUSION_PHASES = tuple(Phase)


class Trial:
    def __init__(self, args, config, report):
        self.args = args
        self.cfg = config
        self.report = report
        self.arm = Arm(config)
        self.period = positive(config['control']['policy_period_s'], 'policy_period_s')
        self.limit = positive(config['task']['time_limit_s'], 'time_limit_s')
        self.samples = {}
        self.stamps = {}
        self.fk_joints = None
        self.seq, self.capture = -1, -1
        self.cube_session = None
        self.retired_cube_sessions = set()
        self.started = None
        self.target = None
        self.predict = None
        self.pending = {}
        # 가림 동안 마지막 유효 큐브 관측을 더 쓰는 시간(초). 없거나 0이면 기존처럼 무효 한 번에 멈춘다.
        hold = config['real'].get('occlusion_hold_s') or 0.0
        if not isinstance(hold, (int, float)) or isinstance(hold, bool) or not math.isfinite(hold) or hold < 0:
            raise ValueError('occlusion_hold_s must be a non-negative number')
        self.occlusion_hold = float(hold)
        self.occluded_since = None
        if args.mode == 'policy':
            self.arm.configure_policy()
            self.predict = load_policy(args.model, Path(args.config), config)

    def stop(self, reason, success=False):
        if self.started is not None:
            elapsed = time.monotonic() - self.started
            self.started = self.target = None
            self.pending.clear()
            self.report('finished', elapsed_s=elapsed, reason=reason, success=success)

    def occlusion_allowed(self):
        return (self.occlusion_hold > 0.0 and self.started is not None and self.predict is not None
                and self.arm.controller.phase in OCCLUSION_PHASES and 'cube' in self.samples)

    def cube_limit(self):
        if not self.occlusion_allowed():
            return self.timeout
        if getattr(self.arm, 'held', None) is not None:
            return math.inf
        return self.timeout + self.occlusion_hold

    def receive_cube(self, data):
        if self.occlusion_allowed():
            try:
                packet = json.loads(data)
            except (TypeError, ValueError):
                packet = None
            if isinstance(packet, dict) and packet.get('valid') is False:
                # 가려진 프레임은 버리고 마지막 유효 관측을 유지한다. 만료는 cube_limit()가 지킨다.
                if self.occluded_since is None:
                    self.occluded_since = time.monotonic()
                    self.report('occluded', phase=self.arm.controller.phase.name,
                                reason=str(packet.get('reason', '')))
                return
        self.receive('cube', lambda: cube_packet(data, self.seq, self.capture,
                                                 self.cube_session, self.retired_cube_sessions))
        if self.occluded_since is not None and 'cube' in self.samples:
            self.report('visible', occluded_s=time.monotonic() - self.occluded_since)
            self.occluded_since = None

    def needs_cube(self):
        # #59: 수동 모드는 큐브를 쓰지 않는다. 비전이 없거나 끊겨도 측정용 수동 이동은 계속한다.
        return self.predict is not None

    def receive(self, key, reader, stamp=None):
        try:
            now = time.monotonic()
            if (self.started is not None and key in self.samples and (key != 'cube' or self.needs_cube())
                    and now - self.samples[key][1] > (self.cube_limit() if key == 'cube' else self.timeout)):
                self.stop(f'stale {key}')
            if stamp is not None:
                ns = stamp.sec * 10**9 + stamp.nanosec
                if ns <= self.stamps.get(key, -1):
                    raise ValueError('repeated or out-of-order sensor stamp')
                self.stamps[key] = ns
            value = reader()
            measured_at = now
            if key == 'cube':
                # #58: 관측 나이는 PC가 받은 순간(단조 시계)부터 잰다. PC·Jetson 시계를 비교하지 않으므로
                # 시계 동기화가 필요 없다. 새 관측이 observation_timeout_s 동안 없으면 snapshot이 멈춘다(워치독).
                # 늦은 프레임은 Jetson(perception/vision.py max_age_s)이 거르고, 순서·재전송·세션 검사는
                # cube_packet이 Jetson 촬영 시각끼리 비교한다.
                session = value.get('session_id')
                if self.cube_session is not None and session != self.cube_session:
                    self.retired_cube_sessions.add(self.cube_session)
                self.cube_session = session
                self.seq, self.capture = value['seq'], value['capture_stamp_sec']
            self.samples[key] = (value, measured_at)
            if (self.started is not None and self.predict is not None
                    and self.arm.controller.phase in (Phase.RETREAT, Phase.HOLD)):
                q, fk, cube = self.snapshot(now)
                state = self.arm.state(fk, q, cube)
                if not (state.released and state.gripper_open and not state.grasped
                        and state.supported and state.bottom_inside):
                    self.arm.controller.interrupt_hold()
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.samples.pop(key, None)
            if key == 'cube' and not self.needs_cube():
                self.report('cube_rejected', reason=str(exc))       # 수동 모드는 멈추지 않는다 (#59)
                return
            self.stop(f'invalid {key}: {exc}')

    def snapshot(self, now):
        keys = ('joints', 'fk', 'cube') if self.needs_cube() else ('joints', 'fk')
        for key in keys:
            limit = self.cube_limit() if key == 'cube' else self.timeout
            if key not in self.samples or now - self.samples[key][1] > limit:
                raise ValueError(f'missing or stale {key}')
        joints = self.samples['joints'][0] if self.fk_joints is None else self.fk_joints
        cube = self.samples['cube'][0] if self.needs_cube() else None
        return joints, self.samples['fk'][0], cube

    def start(self):
        if self.started is not None:
            raise ValueError('trial already running')
        now = time.monotonic()
        self.timeout = positive(self.cfg['real']['observation_timeout_s'], 'observation_timeout_s')
        joints, fk, cube = self.snapshot(now)
        warning = self.arm.ready_warning(joints) if self.predict is not None else None
        if warning:
            # 정책은 첫 명령에서 접근 높이로 크게 움직인다. 준비 자세가 권장이지만 막지 않고 알린다 (#59).
            self.report('ready_warning', problems=warning)
        if self.predict is None:
            self.initial = self.arm.manual(fk, joints, self.args, initial=True)
            self.manual = self.arm.manual(fk, joints, self.args, initial=False)
            self.target = self.initial
        else:
            controller = self.arm.controller
            controller.reset()
            self.arm.reset_held()
            state = self.arm.state(fk, joints, cube)
            if state.grasped:
                # 그리퍼 열림 여부는 보지 않는다(#59). 큐브를 문 채로만 시작하지 않는다.
                raise ValueError('cube already grasped: start with an empty gripper')
            if self.args.real and not state.supported:
                raise ValueError('initial cube support unconfirmed: check height evidence')
            self.target = None
        self.started = self.last_update = self.generated = now
        self.occluded_since = None
        self.grasp_sample = None
        self.last_hold_capture = None
        self.ack_at = None
        self.first_sent = None
        self.pending.clear()
        self.report('started', mode=self.args.mode, real=self.args.real)

    def feedback(self, payload):
        if self.started is None:
            return
        stamp = payload['stamp_ns']
        if stamp not in self.pending:
            return
        if payload.get('ok') is not True:
            self.stop('IK: ' + str(payload.get('reason', 'rejected')))
        else:
            self.ack_at = time.monotonic()
            self.pending = {k: v for k, v in self.pending.items() if k > stamp}

    def check(self, now):
        values = self.snapshot(now)
        if now - self.started > self.limit:
            raise ValueError('time_limit')
        if self.first_sent is not None and now - (self.ack_at or self.first_sent) > self.timeout:
            raise ValueError('IK feedback timeout')
        return values

    def step(self):
        if self.started is None:
            return
        now = time.monotonic()
        q, fk, cube = self.check(now)
        if self.predict is None:
            if self.ack_at is not None or not self.args.real:
                self.target = self.manual
            self.generated = now
            return
        controller = self.arm.controller
        if controller.phase == Phase.HOLD and self.last_hold_capture == self.capture:
            return
        state = self.arm.state(fk, q, cube)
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
        self.target = self.arm.target(cmd, q)
        self.generated = now

    def output(self):
        if self.started is None:
            return None
        now = time.monotonic()
        self.check(now)
        if self.target is not None and now - self.generated > self.timeout:
            raise ValueError('expired control command')
        return self.target

    def sent(self, stamp):
        now = time.monotonic()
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
            if trial.started is not None and time.monotonic() - min(joint_time, fk_time) > trial.timeout:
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

        node.create_subscription(JointState, topics['joint_states_topic'], joints, 1)
        node.create_subscription(PoseStamped, topics['ee_pose_topic'], pose, 1)
        node.create_subscription(String, config['vision']['observation_topic'],
                                 lambda msg: trial.receive_cube(msg.data), 1)
        node.create_subscription(String, '/g15/ik_status', ik, 10)
        if args.real:
            pose_pub = node.create_publisher(PoseStamped, topics['target_pose_topic'], 10)
            roll_pub = node.create_publisher(Float32, topics['wrist_roll_topic'], 10)
            grip_pub = node.create_publisher(Bool, topics['gripper_open_topic'], 10)
            cycle_pub = node.create_publisher(String, '/g15/command_cycle', 10)

        def start(request, response):
            try:
                trial.start()
                response.success, response.message = True, 'started'
            except (ValueError, KeyError, TypeError) as exc:
                response.success, response.message = False, str(exc)
            return response

        def stop(request, response):
            trial.stop('operator_stop')
            response.success, response.message = True, 'stopped'
            return response

        node.create_service(Trigger, topics['start_service'], start)
        node.create_service(Trigger, '/g15/stop', stop)

        def publish():
            target = trial.output()
            if target is None:
                return
            if not args.real:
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
        node.create_timer(trial.period, guarded(trial.step), clock=steady)
        node.create_timer(1 / hz, guarded(publish), clock=steady)
        node.create_timer(1.0, monitor, clock=steady)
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
