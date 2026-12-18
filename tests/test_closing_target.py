"""닫는 동안 행동 0이면 제자리, 행동은 그대로 더해지고 lead를 넘지 않는다."""
import pytest

from robot.full_control import closing_target


def test_zero_action_stays_at_close_start_even_if_arm_is_lifted():
    start = (0.30, 0.0, 0.02)
    anchor = closing_target(None, start, start, 0.025)
    assert anchor == pytest.approx(start)
    for k in range(1, 20):                               # 보정 때문에 측정 위치가 떠도 목표는 시작점
        measured = (0.30, 0.0, 0.02 + 0.001 * min(k, 10))
        anchor = closing_target(anchor, measured, measured, 0.025)
    assert anchor == pytest.approx(start)


def test_policy_step_is_added_and_capped():
    here = (0.30, 0.0, 0.02)
    first = closing_target(None, here, (0.304, 0.0, 0.02), 0.025)
    second = closing_target(first, here, (0.304, 0.0, 0.02), 0.025)
    assert second == pytest.approx((0.308, 0.0, 0.02))
    for _ in range(20):
        second = closing_target(second, here, (0.308, 0.0, 0.02), 0.025)
    assert second[0] - here[0] == pytest.approx(0.025)
