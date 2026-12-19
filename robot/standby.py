"""One local, preloaded, single-use run. Never queue a start while loading."""
import os
import select
import sys
import termios
import time
from collections import deque
from pathlib import Path

import numpy as np

DRIVER = Path(__file__).resolve().parents[1] / 'records/vision_first19/arm_driver.log'
ACK = 'Servo torque enabled; current pose is the initial hold target'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def graph(node, cfg):
    r = cfg['real']
    topics = [r['joint_states_topic'], r['ee_pose_topic'], cfg['vision']['observation_topic'],
              '/joint_targets', '/g15/ik_status', r['target_pose_topic'], r['wrist_roll_topic'],
              r['gripper_open_topic'], '/g15/command_cycle', '/safety/torque_enable']
    for i, name in enumerate(topics):
        require(node.count_publishers(name) == 1, 'publisher conflict or missing: ' + name)
        if i >= 3:
            require(node.count_subscribers(name) >= 1, 'missing subscriber: ' + name)
    require(node.count_subscribers(topics[-1]) == 1, 'torque subscriber conflict')
    require(node.get_node_names().count('arm_driver') == 1, 'arm_driver count')
    require(not any(n in ('/g15/start','/g15/ready/start') for n, _ in
                    node.get_service_names_and_types()), 'another runner')


def current(trial):
    require(not trial.input_errors and trial.occluded_since is None, 'invalid live data')
    q, fk, c = trial.snapshot(time.monotonic())
    require(q[5] > .58 and c['valid'], 'check gripper and cube')
    xy = np.array([c['x_m'], c['y_m']])
    zone = os.environ.get('G15_PRACTICE_ZONE','strict')
    require(np.isfinite(xy).all() and np.isfinite(c['yaw_rad']), 'invalid cube coordinates')
    msg = f"X {xy[0]*100:.1f} cm Y {xy[1]*100:+.1f} cm"
    if zone == 'strict':
        require(.27 <= xy[0] <= .33 and abs(xy[1]) <= .06, msg+' | outside official start area')
    else:
        from robot.adapter import forward_matrix
        from types import SimpleNamespace
        require(zone in ('two_cells','reachable'), 'unknown practice mode')
        if zone == 'two_cells':
            require(.15 <= xy[0] <= .45 and abs(xy[1]) <= .18, msg+' | outside two-cell extension')
        cfg = trial.cfg['task']
        goal = np.asarray(cfg['goal_center_xy_m'])
        require(np.max(np.abs(xy-goal)) > cfg['goal_side_m']/2 + cfg['cube_size_m']/np.sqrt(2),msg+' | goal area occupied')
        arm = trial.arm
        start = arm.ready_goal()
        frame = forward_matrix(start[:5])
        center = frame[:3,3]+frame[:3,:3]@arm.offset
        require(xy[0]>0 and np.linalg.norm(xy-center[:2])>=.04, msg+' | behind base or too close to ready pose')
        command = SimpleNamespace(grasp_yaw_rad=arm.control['grasp_axis_yaw_rad'],grasp_yaw_period_rad=2*np.pi)
        try:
            for height in ('approach_height_m','grasp_height_m'):
                arm.solve_target(start,np.r_[xy,arm.control[height]],command)
        except ValueError as exc:
            raise ValueError(msg+' | outside reach: '+str(exc)) from exc
    return q.copy(), xy, c['yaw_rad']


def stable(qs, cs, ref):
    require(len(qs) == 22 and len(cs) == 15, 'waiting for samples')
    require(np.max(np.ptp(qs, axis=0)) < .025 and np.max(np.ptp(cs, axis=0)) < .006,
            'unstable arm or cube')
    require(np.linalg.norm(cs[-1] - ref) < .006, 'cube moved since preflight')


def same(before, after):
    q, xy, yaw = before
    a, b, angle = after
    require(np.max(np.abs(q-a)) < .008 and np.linalg.norm(xy-b) < .006
            and abs((yaw-angle+np.pi/4) % (np.pi/2)-np.pi/4) < .055,
            'pose changed during torque hold')


def standby(node, trial, ros, torque, message, reference, cancelled):
    from robot import ready
    require(sys.stdin.isatty(), 'interactive terminal required')
    qs, cs = deque(maxlen=22), deque(maxlen=15)
    end = time.monotonic() + 300
    split = getattr(trial.args, 'split_start', False)
    announced = False
    last_q = last_c = None
    last_error = ''
    while ros.ok() and not cancelled() and time.monotonic() < end:
        ros.spin_once(node, timeout_sec=.01)
        try:
            q, xy, yaw = current(trial)
        except ValueError as exc:
            if time.monotonic() > end - 290:
                raise
            qs.clear()
            cs.clear()
            if announced:
                raise
            last_error = str(exc)
            continue
        if trial.stamps['fk'] != last_q:
            last_q = trial.stamps['fk']
            qs.append(q)
        if trial.seq != last_c:
            last_c = trial.seq
            cs.append(xy)
        if not announced:
            if time.monotonic() < end - 290:
                try:
                    stable(qs, cs, reference)
                    graph(node, trial.cfg)
                    require(torque.get_subscription_count() == 1, 'driver not matched')
                except ValueError as exc:
                    last_error = str(exc)
                    continue
            else:
                raise ValueError(last_error or 'standby timeout')
            require(DRIVER.read_text().splitlines()[-1].endswith('Servo torque disabled')
                    or DRIVER.read_text().splitlines()[-1].endswith('Servo torque disabled on startup'),
                    'torque off not confirmed')
            offset = DRIVER.stat().st_size
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            print('READY | on + Enter = 현재 자세 유지용 토크만 켜기 (5분 이내)' if split else
                  'READY | go + Enter = 실물 1회, Ctrl+C = 취소 (5분 이내)', flush=True)
            announced = True
        stable(qs, cs, reference)
        if select.select([sys.stdin], [], [], 0)[0]:
            if split:
                require(read_command() == 'on', 'cancelled')
            else:
                require(sys.stdin.readline().strip() == 'go', 'cancelled')
            break
    else:
        raise ValueError('standby cancelled or expired: ' + last_error)
    t0 = time.monotonic()
    print('시작 | 토크 유지 확인 중', flush=True)
    stable(qs, cs, reference)
    graph(node, trial.cfg)
    before = current(trial)
    q, fk, _ = trial.snapshot(time.monotonic())
    trial.align_ready(q)
    ready.plan(trial.arm, q, fk, trial.period, open_empty_gripper=False)
    same(before, current(trial))
    require(not cancelled() and ros.ok() and DRIVER.stat().st_size == offset
            and torque.get_subscription_count() == 1, 'driver changed')
    trial.report('torque_on_request' if split else 'go', input_s=t0)
    torque.publish(message(data=True))
    ack = None
    while ros.ok() and not cancelled() and time.monotonic() - t0 < 2.:
        ros.spin_once(node, timeout_sec=.01)
        with DRIVER.open('rb') as f:
            f.seek(offset)
            lines = f.read().decode(errors='replace')
        require(not any(k in lines for k in ('disabled','ERROR','FATAL')), 'hold failed')
        if ACK in lines and ack is None:
            ack = time.monotonic()
        if ack and trial.samples['fk'][1] > ack and trial.samples['cube'][1] > ack:
            graph(node, trial.cfg)
            same(before, current(trial))
            require(not cancelled() and ros.ok(), 'cancelled')
            if split:
                trial.report('hold_confirmed')
                return wait_for_go(node, trial, ros, torque, message, before, cancelled)
            trial.start()
            print('준비 이동 시작 | go 이후 %.3f초' % (time.monotonic()-t0), flush=True)
            return t0
    raise ValueError('torque/feedback timeout or cancelled')

def read_command():
    # Canonical TTY reads exactly one line. No read-ahead of a pasted second command.
    return os.read(sys.stdin.fileno(),4096).decode('utf-8',errors='replace').strip()


def wait_for_go(node, trial, ros, torque, message, before, cancelled):
    # No target timers exist during HOLD. Discard anything sent before confirmation.
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print('HOLD | 토크 ON, 이동 대기. go = 1회, 팔 지지 후 off = 취소 및 해제',flush=True)
    end=time.monotonic()+300
    qs,cs=deque(maxlen=22),deque(maxlen=15)
    last_q=last_c=None
    while ros.ok() and not cancelled() and time.monotonic()<end:
        ros.spin_once(node,timeout_sec=.01)
        if cancelled() or not ros.ok():
            break
        try:
            q,xy,_=current(trial)
            if trial.stamps['fk']!=last_q:
                last_q=trial.stamps['fk']
                qs.append(q)
            if trial.seq!=last_c:
                last_c=trial.seq
                cs.append(xy)
        except ValueError:
            qs.clear()
            cs.clear()
        if not select.select([sys.stdin],[],[],0)[0]:
            continue
        cmd=read_command()
        if cmd=='off':
            release(node,trial,ros,torque,message,requested=True)
            return None
        if cmd!='go':
            print('HOLD | go 또는 팔 지지 후 off',flush=True)
            continue
        t0=time.monotonic()
        try:
            graph(node,trial.cfg)
            require(not is_off() and torque.get_subscription_count()==1,'torque state changed')
            stable(qs,cs,before[1])
            same(before,current(trial))
            require(ros.ok() and not cancelled(),'cancelled')
        except ValueError as exc:
            print('이동 보류 |',exc,'| 상태 확인 후 go 재입력 또는 팔 지지 후 off',flush=True)
            continue
        trial.report('go',input_s=t0)
        trial.start()
        print('준비 이동 시작 | go 이후 %.3f초' % (time.monotonic()-t0),flush=True)
        return t0
    raise ValueError('HOLD cancelled/expired, verify torque')


def is_off():
    return DRIVER.read_text().splitlines()[-1].endswith(
        ('Servo torque disabled', 'Servo torque disabled on startup'))


def release(node, trial, ros, torque, message, requested=False):
    if is_off():
        return
    # No motion timers exist here. Discard input typed before the hold prompt.
    qs = deque(maxlen=20)
    stamp = None
    end = time.monotonic()+8
    while ros.ok() and time.monotonic() < end:
        ros.spin_once(node, timeout_sec=.02)
        if trial.stamps.get('fk') != stamp and 'fk' in trial.samples:
            stamp = trial.stamps['fk']
            qs.append(trial.fk_joints.copy())
        if len(qs)==20 and np.max(np.ptp(qs,axis=0)) < .008:
            break
    else:
        raise ValueError('stationary feedback not confirmed')
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    if not requested:
        print('팔 정지 | 팔을 받치고 끼임 범위를 비운 뒤 off + Enter로 토크 해제', flush=True)
    while ros.ok():
        ros.spin_once(node, timeout_sec=.02)
        if is_off():
            return
        if requested or select.select([sys.stdin],[],[],0)[0]:
            if not requested:
                require(sys.stdin.readline().strip()=='off', 'cancelled')
            graph(node,trial.cfg)
            require(torque.get_subscription_count()==1 and 'fk' in trial.samples and
                    time.monotonic()-trial.samples['fk'][1] < trial.feedback_timeout and
                    np.max(np.abs(trial.fk_joints-qs[-1]))<.008,'hold changed')
            torque.publish(message(data=False))
            end = time.monotonic()+2
            while ros.ok() and time.monotonic()<end:
                ros.spin_once(node,timeout_sec=.01)
                if is_off():
                    return
            raise ValueError('torque off not confirmed')
    raise ValueError('shutdown')


def wait_for_setup(node, trial, ros, cancelled):
    print('토크 해제 확인 | 팔과 큐브 재배치, 빈 집게 열림 확인. READY까지 대기', flush=True)
    qs, cs = deque(maxlen=22), deque(maxlen=15)
    last_q = last_c = None
    next_hint = 0.
    while ros.ok() and not cancelled():
        ros.spin_once(node, timeout_sec=.02)
        try:
            q, xy, yaw = current(trial)
        except ValueError as exc:
            if time.monotonic() >= next_hint:
                print('READY 대기 |', exc, flush=True)
                next_hint = time.monotonic()+4.
            qs.clear()
            cs.clear()
            continue
        if trial.stamps['fk'] != last_q:
            last_q = trial.stamps['fk']
            qs.append(q)
        if trial.seq != last_c:
            last_c = trial.seq
            cs.append(xy)
        try:
            stable(qs, cs, xy)
            graph(node,trial.cfg)
        except ValueError:
            continue
        require(is_off(), 'unexpected torque state')
        return
    raise ValueError('cancelled')

