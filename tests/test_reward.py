import numpy as np
import pytest

from learning.env import RewardConfig, RewardStep, compute_reward

BASE = RewardConfig(variant="baseline", action_change_weight=0.0)
SMOOTH = RewardConfig(variant="smooth", action_change_weight=0.05)


def step(**overrides):
    values = dict(d_before=0.05, d_after=0.04, same_destination=True,
                  action=np.array([1.0, 0.0]), previous_action=np.array([0.0, 0.0]),
                  policy_active=True, success=False, failure=False)
    values.update(overrides)
    return RewardStep(**values)


def test_progress_rewards_getting_closer():
    reward, terms = compute_reward(step(), BASE)
    assert terms["progress"] == pytest.approx(10.0 * 0.01)
    assert reward == pytest.approx(0.1)


def test_no_progress_reward_when_destination_changes():
    _, terms = compute_reward(step(d_before=0.0, d_after=0.09, same_destination=False), BASE)
    assert terms["progress"] == 0.0


def test_success_and_failure_terms():
    _, ok = compute_reward(step(success=True), BASE)
    _, bad = compute_reward(step(failure=True), BASE)
    assert ok["success"] == 10.0
    assert bad["failure"] == -5.0


def test_total_is_sum_of_terms():
    reward, terms = compute_reward(step(success=True, action=np.array([1.0, -1.0])), SMOOTH)
    assert reward == pytest.approx(sum(terms.values()))


def test_baseline_has_no_action_change_penalty():
    _, terms = compute_reward(step(), BASE)
    assert terms["action_change"] == 0.0


def test_smooth_differs_only_by_action_change_penalty():
    s = step(action=np.array([1.0, -1.0]), previous_action=np.array([-1.0, 1.0]))
    base, _ = compute_reward(s, BASE)
    smooth, terms = compute_reward(s, SMOOTH)
    assert terms["action_change"] == pytest.approx(-0.05 * 8.0)
    assert smooth == pytest.approx(base - 0.4)


def test_no_penalty_outside_policy_stages():
    s = step(action=np.zeros(2), previous_action=np.array([1.0, 1.0]), policy_active=False)
    _, terms = compute_reward(s, SMOOTH)
    assert terms["action_change"] == 0.0


def test_phase_bonus_only_when_policy_phase_done():
    config = RewardConfig(variant="baseline", phase_bonus=2.0)
    total, terms = compute_reward(step(phase_done=True), config)
    assert terms["phase"] == 2.0
    assert total == pytest.approx(sum(terms.values()))
    assert compute_reward(step(), config)[1]["phase"] == 0.0
    assert compute_reward(step(phase_done=True), BASE)[1]["phase"] == 0.0


def test_grasp_center_term_rewards_centred_grasp():
    # #56: 하강을 끝내고 닫기로 넘어간 틱에, 잡는 중심이 실제 큐브 중심에 가까울수록 보상.
    config = RewardConfig(variant="smooth", grasp_center_weight=3.0, grasp_center_scale_m=0.004)
    assert compute_reward(step(grasp_offset_m=0.0), config)[1]["grasp_center"] == pytest.approx(3.0)
    assert compute_reward(step(grasp_offset_m=0.001), config)[1]["grasp_center"] == pytest.approx(2.25)
    assert compute_reward(step(grasp_offset_m=0.006), config)[1]["grasp_center"] == 0.0
    assert compute_reward(step(), config)[1]["grasp_center"] == 0.0              # 전환 틱이 아님
    assert compute_reward(step(grasp_offset_m=0.0), SMOOTH)[1]["grasp_center"] == 0.0   # 기본 0
    reward, terms = compute_reward(step(grasp_offset_m=0.002), config)
    assert reward == pytest.approx(sum(terms.values()))


def test_grasp_center_config_defaults_off():
    from learning.env import load_config
    cfg = load_config("config.yaml")
    assert RewardConfig.from_config(cfg, "smooth").grasp_center_weight == 0.0
    cfg["reward"].update(grasp_center_weight=3.0, grasp_center_scale_m=0.004)
    loaded = RewardConfig.from_config(cfg, "smooth")
    assert (loaded.grasp_center_weight, loaded.grasp_center_scale_m) == (3.0, 0.004)


def test_place_center_term_rewards_cube_released_near_goal_centre():
    # #56 4차: 놓기를 마친 틱에 w * max(0, 1 - 큐브 중심과 목표 중심 XY 거리 / scale)
    config = RewardConfig(variant="smooth", place_center_weight=3.0, place_center_scale_m=0.01)
    assert compute_reward(step(place_offset_m=0.0), config)[1]["place_center"] == pytest.approx(3.0)
    assert compute_reward(step(place_offset_m=0.005), config)[1]["place_center"] == pytest.approx(1.5)
    assert compute_reward(step(place_offset_m=0.02), config)[1]["place_center"] == 0.0
    assert compute_reward(step(), config)[1]["place_center"] == 0.0
    assert compute_reward(step(place_offset_m=0.0), SMOOTH)[1]["place_center"] == 0.0   # 기본 0
    from learning.env import load_config
    cfg = load_config("config.yaml")
    cfg["reward"].update(place_center_weight=2.0, place_center_scale_m=0.008)
    loaded = RewardConfig.from_config(cfg, "smooth")
    assert (loaded.place_center_weight, loaded.place_center_scale_m) == (2.0, 0.008)


def test_cube_push_penalty_scales_with_distance():
    """잡기 전에 큐브를 민 거리만큼 벌점 (#68). 기본은 꺼짐."""
    base = {"reward": {"progress_weight": 10.0, "success_bonus": 10.0, "failure_penalty": 5.0,
                       "baseline_action_change_weight": 0.0, "smooth_action_change_weight": 0.0}}
    off = RewardConfig.from_config(base, "baseline")
    on = RewardConfig.from_config({"reward": {**base["reward"], "cube_push_weight": 100.0}}, "baseline")
    pushed = RewardStep(0.1, 0.1, True, np.zeros(2), np.zeros(2), False, False, False, cube_push_m=0.01)
    assert compute_reward(pushed, off)[1]["cube_push"] == 0.0
    total, terms = compute_reward(pushed, on)
    assert terms["cube_push"] == pytest.approx(-1.0) and total == pytest.approx(-1.0)


def test_grasp_quality_penalises_close_disturbance_and_slip_and_is_off_by_default():
    """#71: 닫는 동안 큐브가 밀리고 돈 양, 들고 있는 동안 집게 안에서 움직인 양만큼 벌점. 기본 0."""
    from learning.env import load_config
    base = load_config()
    on = RewardConfig.from_config({"reward": {**base["reward"], "close_push_weight": 100.0,
                                              "close_turn_weight": 3.0, "grasp_slip_weight": 300.0}}, "baseline")
    off = RewardConfig.from_config(base, "baseline")
    step = RewardStep(0.0, 0.0, True, np.zeros(2), np.zeros(2), False, False, False,
                      close_push_m=0.01, close_turn_rad=0.2, grasp_slip_m=0.002)
    assert compute_reward(step, off)[1]["grasp_quality"] == 0.0
    assert compute_reward(step, on)[1]["grasp_quality"] == pytest.approx(-(1.0 + 0.6 + 0.6))
    total, terms = compute_reward(step, on)
    assert total == pytest.approx(sum(terms.values()))


def test_grasp_pitch_rewards_low_wrist_only_when_on():
    from learning.env import RewardConfig, RewardStep, compute_reward
    import dataclasses
    base = RewardStep(0.1, 0.1, True, np.zeros(2), np.zeros(2), True, False, False)
    off = RewardConfig()
    on = dataclasses.replace(off, grasp_pitch_weight=2.0)
    assert compute_reward(dataclasses.replace(base, grasp_pitch_rad=0.5), off)[1]["grasp_pitch"] == 0.0
    assert compute_reward(dataclasses.replace(base, grasp_pitch_rad=0.5), on)[1]["grasp_pitch"] == pytest.approx(2.0)
    assert compute_reward(dataclasses.replace(base, grasp_pitch_rad=0.81), on)[1]["grasp_pitch"] == pytest.approx(1.0)
    assert compute_reward(dataclasses.replace(base, grasp_pitch_rad=1.2), on)[1]["grasp_pitch"] == 0.0
    assert compute_reward(base, on)[1]["grasp_pitch"] == 0.0


def test_release_outside_penalty_only_when_on():
    import dataclasses
    step = RewardStep(0.1, 0.1, True, np.zeros(2), np.zeros(2), True, False, False)
    step = dataclasses.replace(step, released_outside=True)
    assert compute_reward(step, RewardConfig())[1]["release"] == 0.0
    on = dataclasses.replace(RewardConfig(), release_outside_penalty=5.0)
    assert compute_reward(step, on)[1]["release"] == -5.0



def test_release_drop_penalty_scales_with_height():
    import dataclasses
    st = dataclasses.replace(step(), release_drop_m=0.015)
    assert compute_reward(st, RewardConfig())[1]["release"] == 0.0
    on = dataclasses.replace(RewardConfig(), release_drop_weight=2.0)
    assert abs(compute_reward(st, on)[1]["release"] + 3.0) < 1e-9


def test_time_penalty_only_when_on_and_policy_active():
    import dataclasses
    assert compute_reward(step(), RewardConfig())[1]["time"] == 0.0
    on = dataclasses.replace(RewardConfig(), time_weight=0.02)
    assert compute_reward(step(), on)[1]["time"] == -0.02
    assert compute_reward(step(policy_active=False), on)[1]["time"] == 0.0


def test_grasp_align_penalty_scales_with_misalignment():
    import dataclasses, math
    st = dataclasses.replace(step(), close_misalign_rad=math.pi / 8)
    assert compute_reward(st, RewardConfig())[1]["grasp_align"] == 0.0
    on = dataclasses.replace(RewardConfig(), grasp_align_weight=2.0)
    assert abs(compute_reward(st, on)[1]["grasp_align"] + 1.0) < 1e-9
