# 잡기·내려놓기를 SAC가 정하는 G15 정책

12/16 실물 실행에서 쓴 준비 경로(`--from-current`), 안전 검사와 제한은 바꾸지 않았다. [실행용 모델](../../policies/grasp_place_sac/policy_final.zip)은 단계마다 다음 actor를 쓴다.

| 단계 | 담당 |
|---|---|
| 준비·접근 | 기존 준비 경로와 12/16 원본 SAC (동결) |
| 하강 정렬(잡기 위치) | 원본 SAC 75% + [하강 XY SAC](../descend_xy_sac/README.md) 25% (동결), 축별 최대 ±2 mm |
| 닫기·들기 | 기존 규칙 (닫힘 판정, 들어 올림 높이) |
| 운반 | 원본 SAC (동결) |
| **내려놓기** | **새로 학습한 SAC**. 내려가는 동안 놓는 XY를 기존 목표점에서 축별 최대 ±4 mm 옮긴다 |
| 집게 열기·후퇴·유지 | 기존 규칙. 놓는 높이에 닿으면 열고, 여는 동안 XY는 마지막 정책 목표에 고정 |

관측 12개와 행동 2개 형식은 그대로라 실물 어댑터의 `SAC.load`와 `predict`를 그대로 쓴다. 내려놓기 외 단계에서는 같은 관측에 대해 `policies/descend_xy_sac`와 출력이 완전히 같다(무작위 관측 400개로 확인, 최대 차이 0). 관절·작업공간 제한, IK 확인, 워치독, 준비 경로 검사는 공통 실행기를 그대로 쓴다.

## MuJoCo 비교

같은 배치와 같은 마찰에서 규칙 내려놓기(`policies/descend_xy_sac`)와 SAC 내려놓기를 결정적으로 실행했다. 새 배치 6000~6099는 모델 선택 뒤 처음 평가했다. `final_mm`은 종료 시 큐브 중심과 목표 중심의 평균 거리, `여유`는 밑면이 목표 사각형 안쪽에 남긴 거리의 평균이다. [요약](summary.csv), [전체 기록](trials.csv).

| 조건 | 규칙 성공 → SAC 성공 | final_mm 규칙 → SAC | 평균 여유 mm |
|---|---:|---:|---:|
| 공식 Seed 0~9 | 10/10 → 10/10 | 2.02 → 2.38 | 9.70 → 9.48 |
| 경계 8곳 | 8/8 → 8/8 | 2.52 → 2.23 | 9.52 → 9.79 |
| 새 배치 100개 | 99 → 99 | 2.90 → 2.67 | 9.05 → 9.32 |
| 같은 배치 + 관측 오차 | 98 → 98 | 3.39 → 3.08 | 8.48 → 8.82 |
| 같은 배치, 마찰 0.7배 | 81 → 80 | 15.26 → 14.04 | -2.23 → -1.04 |
| 같은 배치, 마찰 1.3배 | 100 → 100 | 2.31 → 2.60 | 10.11 → 9.67 |

성공률은 규칙과 같은 수준이고 평균 위치 오차는 6개 조건 중 4개에서 줄었다. 마찰 0.7배의 실패는 대부분 내려놓기 전에 잡은 큐브가 빠지는 경우(grasp_lost)라 내려놓기 정책으로 고칠 수 없다. 내려놓는 동안 큐브는 집게에 가려 정책 관측에는 집게 위치와 목표의 차이만 들어간다. 그래서 회차마다 다른 잡힘 치우침을 보고 보정하지는 못하고, 내려가는 경로와 평균 놓는 위치를 학습한다.

## 학습

[학습 코드](../../learning/train_place_xy.py): 동결된 모델로 접근부터 운반까지 진행하고 내려놓기 단계에서만 SAC가 행동한다. 회차의 절반에는 원본 학습과 같은 관측 오차를, 모든 회차에 작업면 마찰 0.7~1.3배를 적용했다. 보상은 성공 +10, 실패 -5, 종료 시 목표 중심 거리 1 mm당 -0.4(최대 25 mm), 잔차 크기와 행동 변화에 각각 0.05 비용이다. CPU 작업자 8개로 16,384스텝(약 10분) 학습했다. [학습 로그](training_log.csv).

체크포인트 4096·8192·12288스텝을 Seed 5000~5099(마찰 1.0, 0.7)에서 비교해 12288스텝을 골랐다. 16384스텝 최종 가중치는 같은 배치의 마찰 0.7에서 60/100으로 규칙(70/100)보다 낮았다.

## 실물 실행

12/16과 같은 `--from-current` 절차에서 모델만 바꾼다. `config.yaml`의 `real.policy_control_overrides`가 이 모델을 고르면 내려놓기 단계를 정책에 맡긴다. 장비에서 실행한 이력은 없다.

```bash
python -m robot.control --mode policy --from-current --check-start --model policies/grasp_place_sac/policy_final.zip
python -m robot.control --mode policy --from-current --real --model policies/grasp_place_sac/policy_final.zip --record runs/g15_grasp_place
```

## 재현

```bash
python -m learning.train_place_xy --output runs/place_train --workers 8 --steps 16384 --seed 23
python -m learning.evaluate_place_xy --output runs/place_eval --seed-start 6000
python -m pytest -q tests/test_place_policy.py tests/test_ros_transport.py -k "place or grasp_place"
```
