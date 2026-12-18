"""Week 6 FK and damped least squares, with a calibrated tool point and grasp axis."""
import math

import numpy as np

from .kinematics import LOWER, UPPER, forward_matrix

POSITION_ERROR_M = 0.001
HEADING_ERROR_RAD = 0.02


def vector(values, size, name):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'invalid {name} (expected {size} finite values)')
    return result


def unit_axis(values):
    axis = vector(values, 3, 'grasp axis')
    length = np.linalg.norm(axis)
    if length < 1e-8:
        raise ValueError('grasp axis is zero')
    return axis / length


def heading(rotation, axis):
    x, y, _ = rotation @ axis
    if math.hypot(x, y) < 1e-4:
        raise ValueError('grasp axis has no measurable horizontal direction')
    return math.atan2(y, x)


def check_workspace(xyz, pitch, limits):
    values = (*xyz, pitch, math.hypot(*xyz[:2]))
    for key, val in zip(('X_LIMIT', 'Y_LIMIT', 'Z_LIMIT', 'PITCH_LIMIT', 'RADIUS_LIMIT'), values):
        low, high = limits[key]
        if not low <= val <= high:
            raise ValueError(f'{key}: {val:.5f} outside [{low}, {high}]')


def solve(seed, target, pitch, *, roll=None, offset=(0, 0, 0), axis=None, yaw=None,
          yaw_period=math.pi / 2):
    """Solve XYZ at constant joint-sum pitch. Hold roll or align a square grasp.

    The calibrated offset and jaw axis are expressed in gripperframe. The
    yaw residual uses the nearest equivalent jaw direction at the seed.
    yaw_period: rotations treated as the same grasp (pi/2 for a square cube;
    pi when the controller asks for a specific jaw axis, #41).
    """
    q = vector(seed, 5, 'IK seed').copy()
    target = vector(target, 3, 'IK target')
    offset = vector(offset, 3, 'tool offset')
    if not math.isfinite(pitch):
        raise ValueError('invalid pitch')
    if roll is None:
        axis = unit_axis(axis)
        initial = heading(forward_matrix(q)[:3, :3], axis)
        if yaw is None or not math.isfinite(yaw):
            raise ValueError('invalid grasp yaw')
        count = int(round(2 * math.pi / yaw_period))
        if count not in (1, 2, 4) or not math.isclose(count * yaw_period, 2 * math.pi):
            raise ValueError('yaw_period must be 2*pi, pi or pi/2')
        equivalents = (math.remainder(yaw + i * yaw_period - initial, 2 * math.pi)
                       for i in range(count))
        for delta in sorted(equivalents, key=abs):
            solution = _iterate(q.copy(), target, pitch, offset, axis, initial + delta)
            if solution is not None:
                return solution
    else:
        if not LOWER[4] <= roll <= UPPER[4]:
            raise ValueError('wrist roll outside joint limits')
        q[4] = roll
        solution = _iterate(q, target, pitch, offset, None, None)
        if solution is not None:
            return solution
    raise ValueError('IK target unreachable at requested pitch, roll and joint limits')


def _iterate(q, target, pitch, offset, axis, desired):
    variables = (0, 1, 2) if desired is None else (0, 1, 2, 4)

    def residual(joints):
        joints[3] = pitch - joints[1] - joints[2]
        frame = forward_matrix(joints)
        delta = target - (frame[:3, 3] + frame[:3, :3] @ offset)
        if desired is not None:
            angle = math.remainder(desired - heading(frame[:3, :3], axis), 2 * math.pi)
            return np.append(delta, 0.05 * angle)
        return delta

    for _ in range(45):
        error = residual(q)
        if (np.linalg.norm(error[:3]) <= POSITION_ERROR_M
                and (desired is None or abs(error[3]) <= 0.05 * HEADING_ERROR_RAD)
                and np.all(q >= LOWER) and np.all(q <= UPPER)):
            return q
        columns = []
        for joint in variables:
            shifted = q.copy()
            shifted[joint] += 1e-5
            columns.append((error - residual(shifted)) / 1e-5)
        jac = np.column_stack(columns)
        step = np.linalg.solve(jac.T @ jac + 0.0001 * np.eye(len(variables)), jac.T @ error)
        previous = q.copy()
        for index, joint in enumerate(variables):
            q[joint] = np.clip(q[joint] + np.clip(step[index], -0.20, 0.20), LOWER[joint], UPPER[joint])
        if np.max(np.abs(q - previous)) < 1e-9:
            # 관절이 더 움직이지 않으면(대개 한계에 걸림) 남은 반복도 같은 q라 실패가 확정된다.
            # 실물 full 정책은 닿지 않는 기울기를 여러 개 시도하므로 여기서 끊어야 제어 주기를 지킨다.
            return None
    return None
