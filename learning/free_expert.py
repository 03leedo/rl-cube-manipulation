"""단계 없는 정책의 시연. 지금 잰 상태만 보고 행동을 정한다(기억 없음). 학습에만 쓰고 실행에는 쓰지 않는다."""
import math

import numpy as np

# 닫기 시작하는 범위. 좁으면(3·4 mm) 정책이 경계에서 '더 이동'과 '닫기'의 중간값을 내고 멈춘다 (12/18)
CLOSE_ALONG, CLOSE_ACROSS = 0.008, 0.010
# 약한 서보가 덜 간 만큼 목표를 더 앞에 둔다. 크면(3) 명령이 100~200 ms 늦을 때 흔들려 시범도 실패한다 (12/19: 3/32, 1이면 31/32)
BOOST = 1.0


def free_action(c, state, config):
    ctrl = config['control']
    eef, cube = np.asarray(state.eef_position_m), np.asarray(state.cube_position_m[:2])
    aim = eef if c.target is None else np.asarray(c.target)
    goal_xy, place = np.asarray(config['task']['goal_center_xy_m']), np.asarray(c.place_xy)
    high, low, put = ctrl['transport_height_m'], ctrl['grasp_height_m'], ctrl['place_height_m']
    turn = float(np.clip(c.yaw_error(state) / c.yaw_scale, -1, 1))

    def go(x, y, z, grip, turn=turn):
        goal = np.array([x, y, z])
        lead = goal + BOOST * (goal - eef)
        lead = np.minimum(lead, [max(0.405, x), np.inf, max(high + 0.012, z)])    # 팔이 닿지 않는 곳을 가리키지 않는다
        return np.r_[np.clip((lead - aim) / c.scale, -1, 1), grip, turn]

    def stay(grip):
        return np.array([0., 0., 0., grip, 0.])

    def arrived(z):
        h = c.z_history
        return eef[2] - z <= 0.002 or (eef[2] - z <= 0.005 and len(h) > 5 and h[0] - eef[2] < 0.0008)

    if c.held(state) and not state.gripper_open:
        if c.open_command:
            return stay(1.)
        if c.command_age_s < 0.6 and eef[2] < low + 0.015:         # 다 조인 뒤에 든다
            return stay(-1.)
        off = float(np.linalg.norm(eef[:2] - place))
        if off > 0.006:
            if eef[2] < high - 0.015:
                return go(*(place if off < 0.02 else eef[:2]), high, -1.)
            return go(*place, high, -1.)
        if abs(c.yaw_error(state)) < 0.1 and arrived(put) and off < 0.005:
            return stay(1.)
        return go(*place, put, -1.)
    if not c.open_command:                                  # 닫는 중: 1.2초 안에 안 잡히면 다시 연다
        return stay(1. if c.command_age_s > 1.2 else -1.)
    if not state.gripper_open:
        return stay(1.)
    if state.bottom_inside or np.all(np.abs(cube - goal_xy) < 0.009):              # 놓였으면 위로 물러난다
        if eef[2] < high - 0.012 and np.linalg.norm(eef[:2] - cube) < 0.04:
            return go(*eef[:2], high + 0.01, 1.)
        return go(goal_xy[0] - 0.06, goal_xy[1], high, 1.)

    wide = float(ctrl['demo_side_m'])                       # 고정 jaw를 큐브 옆으로 비켜 내려간 뒤 붙인다
    axis = np.array([math.cos(state.gripper_yaw_rad), math.sin(state.gripper_yaw_rad)])
    along = float((eef[:2] - cube) @ axis)
    across = float(np.linalg.norm(eef[:2] - cube - along * axis))
    aligned, side = abs(c.yaw_error(state)) < 0.1, cube - wide * axis
    if eef[2] <= low + 0.012 and across < 0.010 and -wide - 0.010 < along < 0.010:
        settled = arrived(low)
        if settled and abs(along) < CLOSE_ALONG and across < CLOSE_ACROSS and aligned:
            return stay(-1.)
        return go(*(cube if settled else side), low, 1.)
    if float(np.linalg.norm(eef[:2] - side)) > 0.008 or not aligned:
        hover = ctrl['approach_height_m']
        if eef[2] < hover - 0.015 and 0.006 < np.linalg.norm(eef[:2] - cube) < 0.05:
            return go(*eef[:2], hover + 0.01, 1.)
        return go(*side, hover, 1.)
    return go(*side, low, 1.)
