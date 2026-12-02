"""Rewards for the policy-controlled phases (approach, transport).

r_base     = w_progress * (d_before - d_after) + success_bonus * I_success - failure_penalty * I_failure
r_smooth   = r_base - lam * ||a_t - a_prev||^2

d is the horizontal distance from the gripper control point to the destination
of the *current* policy phase (cube centre while approaching, goal centre while
transporting). Both distances must use the same destination, so the progress term
is zero on a step where the phase changed. The success bonus is only paid for the
full official success (2 s hold completed). The previous action is reset to zero
at the start of every policy phase, and the smoothness penalty is only computed
inside policy phases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REWARD_TYPES = ("baseline", "smooth")


@dataclass
class RewardConfig:
    kind: str = "baseline"       # "baseline" or "smooth"
    w_progress: float = 10.0     # per metre of horizontal progress
    success_bonus: float = 10.0
    failure_penalty: float = 5.0
    smooth_lambda: float = 0.05  # only used by "smooth"

    def __post_init__(self) -> None:
        if self.kind not in REWARD_TYPES:
            raise ValueError(f"reward kind must be one of {REWARD_TYPES}, got {self.kind!r}")

    @classmethod
    def from_dict(cls, data: dict, kind: str | None = None) -> "RewardConfig":
        values = dict(data)
        if kind is not None:
            values["kind"] = kind
        return cls(**values)


@dataclass
class RewardStep:
    d_before: float              # m, to the destination of the phase active before the step
    d_after: float               # m, to the same destination after the step
    same_destination: bool       # False if the phase (destination) changed during the step
    action: np.ndarray           # normalized XY action in [-1, 1]
    previous_action: np.ndarray  # zeros at the start of a policy phase
    success: bool
    failure: bool


def compute_reward(step: RewardStep, config: RewardConfig) -> tuple[float, dict[str, float]]:
    progress = (step.d_before - step.d_after) if step.same_destination else 0.0
    terms = {
        "progress": config.w_progress * float(progress),
        "success": config.success_bonus * float(step.success),
        "failure": -config.failure_penalty * float(step.failure),
    }
    delta = np.asarray(step.action, dtype=np.float64) - np.asarray(step.previous_action, dtype=np.float64)
    action_change = float(np.dot(delta, delta))
    terms["smoothness"] = -config.smooth_lambda * action_change if config.kind == "smooth" else 0.0
    return float(sum(terms.values())), terms
