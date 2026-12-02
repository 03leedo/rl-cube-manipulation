# RL Cube Manipulation — 임베디드 시스템 텀프로젝트

MuJoCo 시뮬레이션에서 강화학습(RL)으로 로봇팔의 큐브 조작 정책을 학습하고, ROS 2로 실물 로봇에 적용하는 텀프로젝트.

## 환경

| 항목 | 버전 |
|---|---|
| OS | Windows 11 + WSL2 Ubuntu 22.04 |
| ROS 2 | Humble |
| Python | 3.10 (시스템) + `.venv` (`--system-site-packages`) |
| 시뮬레이터 | MuJoCo 3.11.0 |
| RL | Gymnasium 1.3.0, Stable-Baselines3 2.9.2, PyTorch 2.9.1+cpu |

버전은 수업 11·12주차 SAC 실습의 검증 버전에 맞춤 (`requirements.txt`).

## 설치 (WSL Ubuntu 22.04)

```bash
git clone https://github.com/03leedo/rl-cube-manipulation.git ~/term_project
cd ~/term_project
bash scripts/setup_wsl.sh
```

## 새 터미널마다

```bash
cd ~/term_project
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
```

venv는 9주차 실습처럼 `--system-site-packages`로 만들어서 `rclpy`(ROS 2)와 MuJoCo/RL 패키지를 같은 Python에서 import할 수 있음.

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
