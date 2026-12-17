# 6차원 로봇팔 정책 학습과 MuJoCo 평가

2026-12-17에 `origin/main`의 `bae4b50`에서 시작했다. 최종 실험 모델은 [policy_best.npz](../../policies/arm_rl_yaw/policy_best.npz)와 [config_resolved.yaml](../../policies/arm_rl_yaw/config_resolved.yaml)이다. 모델은 NumPy 배열로 저장했다. 기존 실물용 SAC 파일과 실행 설정은 유지했다.

## 평가 결과

같은 MuJoCo 장면, 준비 자세, 큐브 초기 위치와 각도에서 평가했다. [비교 코드](../arm_benchmark.py)가 각 배치의 세 좌표가 같은지 검사한다. 각 칸은 성공 횟수와 총 시도 횟수다.

| 평가 배치 | main 기본 SAC + 단계 제어 | 첫 6차원 정책 | 각도 표현까지 학습한 최종 정책 |
|---|---:|---:|---:|
| 공식 seed 0~9 | 9/10 | 8/10 | **10/10** |
| 개발 seed 100~129 | 30/30 | 28/30 | **30/30** |
| 시작 영역 경계 8개 | 8/8 | 8/8 | **8/8** |
| 새 배치 seed 500~599 | **95/100** | 90/100 | 92/100 |
| 같은 100개에 관측 오차 추가 | 91/100 | 88/100 | **92/100** |

[회차별 원본 CSV](trials_500.csv)에서 `main`은 `policies/policy_final.zip`, `arm`은 `policies/arm_rl`의 best, `angle`은 최종 모델을 뜻한다. 오차 조건에는 XY 축별 회차 편향 표준편차 1 mm, 프레임 흔들림 0.34 mm, yaw 흔들림 1.95°를 사용했다. 성공 판정에는 참값을 썼다.

공식 성공 회차의 평균 소요 시간은 기존 5.75초, 최종 4.95초였다. 최초 6차원 정책의 공식 실패와 별도 배치 실패를 분석한 뒤 각도 표현을 바꿨다. **공식·개발·경계 배치는 재평가 결과다.** 최종 모델을 고정한 뒤 처음 사용한 seed 500~599에서 일반화 성능을 확인했다. 오차를 넣은 100회도 같은 위치와 각도를 사용했다.

새 배치에서 최종 모델의 실패 8회는 전부 30초 시간 초과였다. 5회는 잡은 채 10 mm 이상 들지 못했고 3회는 들어 올렸지만 큐브 밑면이 목표 안에 완전히 들어오지 않았다. 성공 회차 평균은 기존 5.67초, 최종 4.94초였다. 행동 차원과 적용 주기가 달라 기존 XY 행동 변화량을 여섯 축 변화량과 직접 비교할 수 없다.

## 정책이 결정하는 동작

- [기존 제어기](../../robot/control.py)는 접근과 운반에서 기본 SAC의 XY 행동을 받아 나머지 동작을 정한다. 하강 보정 정책도 규칙 목표에 XY 잔차를 더한다.
- [ArmEnv와 ArmPolicy](../../learning/arm.py)는 단계 전환, 단계별 목표 높이, 하강·놓기 위치 보정, 운반 필터, 자동 개폐, 후퇴 명령을 사용하지 않는다. 한 번 예측하면 0.05초 동안 MuJoCo가 25회 진행된다. 매 틱마다 모델을 다시 호출한다.
- 관측 7개는 현재 잡는 중심에서 본 최초 큐브 상대 XY, 목표 상대 XY, 현재 Z, 큐브의 초기 yaw, 경과 틱이다. 거리는 최대 이동량 8 mm 단위다. 출력 6개는 XYZ 이동량, 관절 합 pitch, 집게 닫힘축 yaw, 개폐 신호다. pitch는 0.70~1.20 rad, yaw는 π/2 ± 1 rad 범위로 변환한다. 개폐 신호가 0 이상이면 연다.
- 정책은 시간에 따라 계수가 달라지는 선형 모델이다. 8틱씩 10구간에서 상대 위치 가중치, 위치 편향, 높이, 손목 각도, 각도에 따른 XY 변화, 개폐를 학습한다. 마지막 계수는 4초 이후에도 유지한다. 구간마다 수행할 동작을 지정하지 않았다. 이 모델의 개폐 시점은 학습 후 고정된다. 위치 피드백은 매 틱 반영하지만 최초 관측 이후 큐브가 움직이거나 파지가 풀려도 이를 감지해 다시 잡는 기능은 없다.
- 역기구학, 관절 범위·변화량 제한과 물리 적분은 [공용 시뮬레이터](../../learning/env.py)가 처리한다. 새 정책은 pitch를 직접 지정하고 IK 반복 상한은 시도당 7회로 설정했다. 양쪽 집게로 잡은 채 들어 올린 이력이 있어야 하며, 개방 명령과 실제 개방, 접촉 해제, 작업면 안착, 회전된 밑면 네 꼭짓점의 영역 내 유지가 필요하다. 제한 30초와 연속 유지 2초 조건은 기존과 같다.

## 학습 과정

이 실험은 기존 SAC 가중치나 단계 제어기의 시범을 쓰지 않았다. 사람이 설계한 보상에는 위치와 각도 오차, 접촉, 들림, 목표까지 거리, 해제와 안착, 성공을 반영했다. 탁자 충돌, 집게로 큐브를 미는 동작, 정렬이 부족한 상태에서의 닫기, IK 거부에는 감점을 줬다. 보상은 학습에만 사용하며 정책 행동을 덮어쓰지 않는다.

1. 초기 정책은 교차 엔트로피 방법(CEM)으로 학습했다. 먼저 학습한 구간을 재생한 뒤 같은 물리 상태에서 후보 계수를 시험했다. 각 구간의 누적 보상 평균에서 표준편차의 0.1배를 뺀 값을 사용해 상위 후보의 분포를 갱신했다. [학습 기록](training_log.csv)에 후보 행동 115,200틱을 남겼다. 이 수에는 앞 구간 재생이 빠져 있다.
2. [PGPE 학습](refine_log.csv)은 같은 배치에서 연속 계수에 서로 반대인 변화를 주고 누적 보상 차이로 계수를 갱신했다. 개폐 신호는 CEM에서 학습한 값을 유지했다. 120회 갱신에 197,303틱을 사용했고 선택 seed 200~231에서 31/32를 기록한 60회 모델을 보관했다. 마지막 120회 모델은 27/32였다.
3. [오차 추가 실험](augmented_log.csv)에서는 같은 60회 모델에서 별도로 시작해 각도 양 끝을 자주 추출하고 관측 오차를 더했다. 선택 seed 232~295에서 56/64에서 57/64로 바뀌었다. [seed 400~499 비교](trials_400.csv)에서 기본 조건은 90/100에서 88/100, 오차 조건은 90/100에서 93/100으로 바뀌었다. 이 모델은 별도로 보관했다. [처음 비교한 seed 300~399](trials.csv)의 결과도 남겼다.
4. 최종 모델은 2번의 가중치에서 시작했다. 정사각형의 yaw는 90° 주기로 같지만 다른 수치로 표현하면 손목 동작이 달라진다. 새 무작위 배치 512개에서 원래 표현과 중심 후보 65개의 평균 보상을 비교해 [각도 표현의 중심](angle_log.csv)을 −0.159534 rad로 학습했다. 같은 입력을 만드는 후보는 물리 실행을 공유했다. 학습용 seed는 10000 이상이며 공식·개발·선택 배치의 행동을 저장해 재생하지 않는다.

PGPE와 각도 탐색의 학습용 실행 상한은 121틱(6.05초)이다. 표의 모든 평가는 과제의 30초를 그대로 적용했다. 8개 계수로 시작한 CEM은 PGPE에서 각도에 따른 XY 일차·이차항 네 개가 추가돼 구간당 12개가 된다. 모델 파일에는 계수와 시간 간격, 최종 모델의 각도 중심이 들어 있다.

## 재현

저장소 루트에서 프로젝트 가상환경의 Python으로 실행한다. Windows PowerShell에서 가상환경을 활성화하지 않았다면 `python`을 `.\.venv\Scripts\python.exe`로 바꾼다. 기존 결과가 있는 경우 새 실행 이름과 출력 경로를 사용한다.

```bash
python -m learning.evaluate --mode evaluate --run policies/arm_rl_yaw --policy best --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/arm_replay
python -m learning.evaluate --mode video --gl glfw --run policies/arm_rl_yaw --policy best --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/arm_replay.mp4
python -m records.arm_benchmark --jobs 7 --angle-run policies/arm_rl_yaw --holdout-start 500 --output runs/arm_comparison.csv
```

영상 명령은 Windows에서 확인했다. WSL의 OSMesa 환경에서는 `--gl glfw`를 생략한다. 학습은 다음 순서로 실행한다. 마지막 줄은 별도 오차 실험이다.

```bash
python -m learning.train_arm --run-name new_cem --workers 6 --batch 6 --population 24 --ticks 8 --bins 10 --iterations 9 --seed 12
python -m learning.train_arm --refine-from new_cem --run-name new_pgpe --batch 8 --workers 8 --seed 71 --updates 120
python -m learning.train_arm --refine-from new_pgpe --init-kind best --angle-episodes 512 --run-name new_yaw --workers 8 --seed 143
python -m learning.train_arm --refine-from new_pgpe --init-kind best --augment --run-name new_augmented --batch 8 --workers 8 --seed 824 --updates 100
```

재학습한 모델은 평가 명령의 `--run`을 `new_yaw`로 바꿔 실행한다. 이 실험에는 Windows, Python 3.10.21, MuJoCo 3.11.0, NumPy 1.26.4, Gymnasium 1.3.0과 CPU를 사용했다.

## 실물 범위

실험 정책은 MuJoCo 전용이다. G15 실행기는 기존 12차원 관측과 2차원 SAC 행동을 검사하며 이 모델을 받지 않는다. 실물용 pitch, 손목 방향과 잡는 중심 보정도 시뮬레이션과 다르다. 모터 명령을 보내지 않았다. 전체 테스트에서 `tests/test_preflight.py::test_preflight_reads_only_and_solves_first_policy_goal`의 첫 실물 목표 IK가 실패했고, 변경 전 `bae4b50` 사본에서도 같은 실패를 확인했다.
