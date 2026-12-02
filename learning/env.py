"""환경·관측·보상·성공 판정의 구현 골격.

담당: 이도헌
참고: 내부 10주차 환경 구조, 11주차 week11_sac/env.py,
observation.py, reward.py, config.yaml. 주차는 ZIP 파일명과 다를 수 있다.

TODO:
- load_config: 필수값/null·경로·관측/행동 계약 검사.
- compute_reward: 기본형과 이동 구간 행동 급변 패널티.
- SuccessTracker: 실제 집기·들림 이력, 해제·안착·밑면 전체·연속 2초.
- PickPlaceEnv: Gymnasium reset/step/render/close, XY action 2개,
  무작위 배치·물리 시간 30초·info 기록.
- robot.control의 PhaseController를 재사용하며 import 시 ROS를 실행하지 않음.

아직 Gymnasium 환경이나 학습 코드를 구현하지 않았다.
"""

from robot.control import ControllerState, PhaseController


def build_observation(stage, goal_error_xy, previous_action_xy, config):
    """시뮬레이션과 실물에서 공유하는 g15_xy_phase8_prev2_v1 관측."""
    import numpy as np
    from robot.control import PHASE_NAMES, Phase

    obs = config['observation']
    if (obs['version'] != 'g15_xy_phase8_prev2_v1' or obs['size'] != 12
            or tuple(obs['stage_order']) != PHASE_NAMES):
        raise ValueError('unsupported observation contract')
    scale = np.asarray(obs['error_scale_m'], dtype=float)
    error = np.asarray(goal_error_xy, dtype=float)
    previous = np.asarray(previous_action_xy, dtype=float)
    if scale.shape not in ((), (2,)) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('error_scale_m must be a positive scalar or XY pair')
    if error.shape != (2,) or previous.shape != (2,) or not np.isfinite([error, previous]).all():
        raise ValueError('expected finite XY error and previous action')
    result = np.zeros(12, dtype=np.float32)
    result[Phase(stage)] = 1
    result[8:10] = np.clip(error / scale, -1, 1)
    result[10:12] = np.clip(previous, -1, 1)
    return result


class PickPlaceEnv:
    """Gymnasium 환경 구현 전 자리 표시자. 생성 시 미구현을 알린다."""

    def __init__(self, config_path='config.yaml', render_mode=None):
        raise NotImplementedError('PickPlaceEnv 미구현: docs/practice.md 9~11절을 구현하세요.')
