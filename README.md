# RL Cube Manipulation — 임베디드 시스템 텀프로젝트

MuJoCo 시뮬레이션에서 강화학습(RL)으로 로봇팔의 큐브 조작 정책을 학습하고, ROS 2로 실물 로봇에 적용하는 텀프로젝트.

## 환경

| 항목 | 버전 |
|---|---|
| OS | Windows 11 + WSL2 Ubuntu 22.04 |
| ROS 2 | Humble |
| 시뮬레이터 | MuJoCo (Python bindings) |
| RL | Gymnasium + Stable-Baselines3 (PyTorch CPU) |

## 설치 (WSL Ubuntu 22.04)

```bash
git clone <this-repo> ~/term_project
cd ~/term_project
bash scripts/setup_wsl.sh
source ~/.bashrc
```

Python 의존성은 `requirements.txt` 참고. ROS 2 노드(`rclpy`)에서 같이 import해야 하므로 venv 대신 시스템 `python3`에 `--user`로 설치함.

## 디렉터리 구조

```text
term_project/
├── scripts/        # 환경 설치 스크립트
├── models/         # 제공 MuJoCo 모델 (XML/메시)
├── sim/            # Gymnasium 환경, 학습·평가 코드
├── ros2_ws/src/    # 실물 적용용 ROS 2 패키지
├── policies/       # 최종 정책 모델
└── docs/           # 보고서 자료
```

## 실행 방법

TBD
