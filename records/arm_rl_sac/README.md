# 집기 방향만 SAC로 보정하는 로봇팔

[기존 6차원 정책](../arm_rl/README.md)의 가중치를 고정했다. [최종 모델](../../policies/arm_rl_sac/policy_final.arm.zip)에 기존 계수와 학습한 SAC를 함께 넣었다. [설정 파일](../../policies/arm_rl_sac/config_resolved.yaml)과 같은 폴더에 두고 실행한다.

## 같은 조건에서 보정 전후 비교

| MuJoCo 배치 | 기존 CEM·PGPE와 각도 학습 | 집기 방향 SAC 추가 |
|---|---:|---:|
| 공식 0~9 | 10/10 | 10/10 |
| 개발 100~129 | 30/30 | 30/30 |
| 시작 영역 경계 | 8/8 | 8/8 |
| 새 배치 800~899 | 94/100 | **100/100** |
| 800~899에 관측 오차 추가 | 94/100 | **98/100** |
| 재평가 500~599 | 92/100 | **99/100** |
| 500~599에 관측 오차 추가 | 92/100 | **97/100** |

[새 배치 기록](trials_800.csv)과 [재평가 기록](trials_500.csv)의 `base`는 기존 모델, `arm_sac`는 같은 모델에 SAC 보정을 켠 결과다. 공식·개발·경계는 두 CSV에 공통으로 들어 있다. 500~599에서 발생한 실패를 분석해 보정 대상을 정했으므로 새 배치와 구분했다. 800~899는 학습이 끝난 모델로 처음 평가했다. 각 오차 조건은 같은 100개 배치에 XY 축별 회차 편향 1 mm, 프레임별 흔들림 0.34 mm, yaw 흔들림 1.95°를 표준편차로 더했다.

평가는 30초 안에 양쪽 집게로 잡은 채 10 mm 이상 들어 올리고 놓은 뒤, 회전된 밑면 전체가 목표 안에 안착한 상태를 2초 연속 유지해야 성공이다. 공식 10회는 두 모델 모두 평균 4.95초였다. 새 배치에서 오차를 넣었을 때 기존 실패 6개 중 5개가 성공으로 바뀌었다. seed 817은 두 모델 모두 실패했고 843은 보정을 켰을 때만 실패했다. 두 경우 모두 들어 올렸지만 마지막에 밑면이 목표 영역을 벗어났다. 재평가의 기본 조건에서는 504가 같은 이유로 실패했다.

## 역할 분담

1. [기존 정책](../../learning/arm.py)이 매 틱 6개 행동을 정한다. XYZ 이동, 손목 기울기, 개폐 시점과 운반·놓기·후퇴 제어는 그대로 쓴다.
2. [보정 모듈](../../learning/arm_sac.py)은 기존 모델이 집게를 닫기 시작하는 구간과 그 바로 앞 구간을 찾는다. 이 두 구간에만 SAC를 쓰도록 설계했다. 저장된 모델에서는 16틱과 24틱(0.80초와 1.20초)에 한 번씩 추론해 각각 8틱 동안 적용한다. 접근 단계나 개폐 시점을 새로 지정하지 않는다.
3. SAC 입력은 최초 큐브 각도, 최초 큐브와 목표의 상대 XY, 현재 집게 중심에서 본 큐브 XY, 현재 큐브와 집게의 각도 차이, 기존 정책의 개폐 명령이다. 관측은 `seen_cube`를 사용한다. 접촉 정보, 성공 여부, 실제 큐브 좌표 참값은 SAC에 입력하지 않는다.
4. 출력은 집게 닫힘축의 yaw 보정값 하나다. 최대 ±0.32 rad(약 18.3°)로 제한해 기존 명령에 더하고 원래 yaw 명령 범위를 지킨다. 보정으로 물리 상태가 달라지면 이후 기존 정책의 위치 피드백도 달라질 수 있다. 역기구학, 관절 변화량 제한과 성공 판정은 공통 환경을 사용한다.

## 학습과 재현

[학습 코드](../../learning/train_arm_sac.py)는 Stable-Baselines3의 SAC를 사용한다. 학습 배치 seed는 10000 이상에서 뽑고 각 회차마다 50% 확률로 관측 오차를 넣었다. 첫 결정에는 보정 크기의 제곱에 비례하는 감점을 준다. 두 번째 결정에는 같은 감점과 함께 들어 올림, 안착 여부, 목표 중심까지 거리를 반영한다. 보상 계산은 놓기 시작 후 두 구간까지 물리를 진행한다. [학습 로그](training_log.csv)의 `placed`는 이때의 안착 횟수이며 2초 유지를 포함한 최종 평가는 위 표에 있다.

CPU 작업자 8개로 2,048회, SAC 결정 4,096회, 물리 제어 147,456틱을 학습했다. 최종 가중치를 그대로 사용했다. 저장소 루트에서 가상환경을 활성화하고 새 출력 경로를 지정한다.

```bash
python -m learning.train_arm_sac --run-name new_grasp_sac --base policies/arm_rl_yaw --workers 8 --episodes 2048 --seed 211
python -m learning.evaluate --mode evaluate --run policies/arm_rl_sac --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/grasp_eval
python -m learning.evaluate --mode video --gl glfw --run policies/arm_rl_sac --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/grasp_eval.mp4
python -m records.arm_benchmark --sac-run policies/arm_rl_sac --holdout-start 800 --jobs 8 --output runs/grasp_800.csv
python -m records.arm_benchmark --sac-run policies/arm_rl_sac --holdout-start 500 --jobs 8 --output runs/grasp_500.csv
```

재학습 결과를 확인할 때는 평가와 비교 명령의 `policies/arm_rl_sac`를 `new_grasp_sac`로 바꾼다. 영상 명령의 `--gl glfw`는 Windows에서 사용했다. [비교 코드](../arm_benchmark.py)는 기존 모델과 SAC 파일에 저장한 계수의 일치, 환경 설정과 초기 배치의 일치를 검사한다.

## 실물 적용 범위

MuJoCo 전용이다. 집게에 가려진 큐브의 관측 누락이나 지연은 시험하지 않았다. 실물 G15 실행기의 관측·행동 규격, 모터 명령과 안전 설정을 변경하지 않았다. 실물 준비 검사 `tests/test_preflight.py::test_preflight_reads_only_and_solves_first_policy_goal`의 첫 목표 역기구학 실패는 준비 목표 재계산으로 해결했다.
