"""환경·관측·보상·성공 판정의 구현 골격.

담당: 이도헌
참고: 내부 10주차 환경 구조, 11주차 week11_sac/env.py,
observation.py, reward.py, config.yaml. 주차는 ZIP 파일명과 다를 수 있다.

TODO:
- load_config: 필수값/null·경로·관측/행동 계약 검사.
- build_observation: 단계 one-hot 8개 + XY 오차 2개 + 직전 행동 2개.
- compute_reward: 기본형과 이동 구간 행동 급변 패널티.
- SuccessTracker: 실제 집기·들림 이력, 해제·안착·밑면 전체·연속 2초.
- PickPlaceEnv: Gymnasium reset/step/render/close, XY action 2개,
  무작위 배치·물리 시간 30초·info 기록.
- robot.control의 PhaseController를 재사용하며 import 시 ROS를 실행하지 않음.

아직 Gymnasium 환경이나 학습 코드를 구현하지 않았다.
"""

from robot.control import ControllerState, PhaseController


class PickPlaceEnv:
    """Gymnasium 환경 구현 전 자리 표시자. 생성 시 미구현을 알린다."""

    def __init__(self, config_path='config.yaml', render_mode=None):
        raise NotImplementedError('PickPlaceEnv 미구현: docs/practice.md 9~11절을 구현하세요.')
