"""12/16 자세와 G15 설정으로 CLOSE 명령까지 계산한다. ROS와 모터를 사용하지 않는다."""

import argparse
import json
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from learning.env import resolve_path
from learning.evaluate import write_csv
from learning.train_descend_xy import SOURCE
from robot import adapter, ready
from robot.control import Phase
from robot.runner import Trial


def fk(q):
    return adapter.forward_matrix(q[:5])[:3, 3]


def to_close(trial, q, cube):
    """마찰·하중 없는 속도 제한 관절 추종을 가정한다. 물체 접촉은 모델링하지 않는다."""
    arm = trial.arm
    ctrl = arm.controller
    arm.ready(q)
    trial.check_policy_start(fk(q), q, cube)
    trial.xy_lag = np.zeros(3)
    trial.lag_fk = None
    velocities = arm.hardware["max_vel_rad_s"]
    step = np.array([velocities[j] for j in adapter.JOINTS]) * trial.period
    max_delta = 0.
    for i in range(int(trial.limit / trial.period) + 1):
        xyz = fk(q)
        state = arm.state(xyz, q, cube)
        action = trial.predict(ctrl, state)
        cmd, phase = ctrl.update(state, action, trial.period if i else 0.)
        if cmd.done:
            raise ValueError(cmd.reason)
        if phase == Phase.ALIGN_DESCEND:
            scale = ctrl.config.descend_residual_scale_m
            max_delta = max(max_delta, max(abs(a) for a in cmd.applied_action_xy) * scale)
        target = trial.compensate_lag(arm.target(cmd, q), xyz, q)
        adapter.check_workspace(target.frame_xyz, target.pitch, arm.hardware["pose_range_limit"])
        angles = adapter.solve(q[:5], target.frame_xyz, target.pitch, roll=float(np.float32(target.roll)))
        if angles[1] < min(-1.74533, q[1]) - 1e-10:
            raise ValueError("outward shoulder")
        goal = arm.feedback(np.r_[angles, target.gripper_rad])
        if phase == Phase.CLOSE:
            error = math.dist(state.cube_position_m[:2], state.eef_position_m[:2])
            return dict(result="CLOSE", steps=i, target_error_mm=round(error * 1000, 4),
                        max_residual_mm=round(max_delta * 1000, 4))
        next_q = q + np.clip(goal - q, -step, step)
        q = arm.feedback(np.rint(next_q / arm.encoder_tick) * arm.encoder_tick)
    raise ValueError("timeout")


def check(name, model):
    config_path = resolve_path("config.yaml")
    cfg = adapter.policy_config(adapter.read_yaml(config_path), config_path, model)
    # real=True로 실물용 지연 보정을 계산한다. runner.run 또는 드라이버를 호출하지 않는다.
    args = SimpleNamespace(mode="policy", real=True, from_current=True, prepare_first=True,
                           config=config_path, model=model)
    trial = Trial(args, cfg, lambda *a, **kw: None)
    rows = []
    for path in sorted(resolve_path("records").glob("policy_real_20261216_08*/control.jsonl")):
        events = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        log = {r["event"]: r for r in events}
        if "from_current_goal" not in log:
            continue
        start = np.array(log["ready_plan"]["start"])
        trial.align_from_current(start)
        plan = ready.plan(trial.arm, start, fk(start), trial.period)
        goal = plan[-1][0]
        np.testing.assert_allclose(goal, log["ready_plan"]["goal"], rtol=0, atol=1e-10)
        starts = {"planned": goal}
        if "ready_reached" in log:
            starts["measured"] = np.array(log["ready_reached"]["joints"])
        for kind, q in starts.items():
            for seed in range(10):
                rng = np.random.default_rng(seed)
                cube = {k: float(rng.uniform(*cfg["task"]["spawn_" + k]))
                        for k in ("x_m", "y_m", "yaw_rad")}
                try:
                    result = to_close(trial, q, cube)
                except ValueError as error:
                    result = dict(result=str(error))
                rows.append(dict(model=name, run=path.parent.name[-6:], start=kind, seed=seed, **result))
    if not rows:
        raise RuntimeError("12/16 --from-current 로그가 없습니다.")
    print(name, Counter(row["result"] for row in rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = check("original", resolve_path(SOURCE))
    rows += check("xy_sac", resolve_path("policies/descend_xy_sac/policy_final.zip"))
    write_csv(resolve_path(args.output), rows)
