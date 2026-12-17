# full 모드 SAC (#73): 하강 XYZ·집게 개폐 시점·운반을 SAC가 정함

## 무엇을 SAC가 정하나

매 틱(0.05 s) 행동 4개, 모두 [-1, 1].

| 행동 | 뜻 |
|---|---|
| dx, dy, dz | 측정한 잡는 중심 + 행동 × 8 mm (한 틱 최대 이동) |
| 집게 | +0.5 넘으면 열기, -0.5 밑이면 닫기, 그 사이면 직전 명령 유지 |

단계는 정책 명령과 측정 사건으로만 바뀐다 (`robot/full_control.py`).

```
APPROACH --닫기 명령--> CLOSE --잡힘 측정--> LIFT --들림 측정--> TRANSPORT
CLOSE --열기 명령--> APPROACH (다시 잡기)
LIFT·TRANSPORT --열기 명령--> LOWER_RELEASE --놓임 측정--> RETREAT --> HOLD
```

규칙으로 남긴 것: 높이 하한·상한, 관절·작업공간·IK 검사(실행기), 시간 제한, 잡힘·들림·놓임·성공 판정,
운반 중 놓침 실패, 손목 방향(#71에서 별도), 닫는 동안 XYZ 정지(집게만 정책), 놓은 뒤 물러나기·유지,
준비 자세와 `--from-current` 절차(12/16 실물 버전).

관측 26개: 단계 3, 잡을 점·놓을 점까지 오차(15 cm·1 cm 두 단위), 높이, 집게 상태·명령·잡힘·들림 이력,
접근 중 손목 정렬 오차, 직전 행동 4, 최근 0.25 s 높이 변화.

## 학습 (`learning/train_full.py`)

1. 같은 행동 4개 규칙 스크립트(`learning/full_expert.py`)로 시연 400회. 절반은 실행 행동에 잡음.
2. 행동 복제: 닫는 순간·여는 순간 표본에 가중치 20.
3. DAgger 3회(각 200회): 복제 정책이 움직인 상태에 스크립트 라벨을 붙여 다시 학습.
4. 시연만으로 critic 예열 20,000 갱신.
5. SAC 100,000 스텝, 8 환경. 갱신마다 시연 행동과의 가중 제곱오차를 함께 줄인다(가중치 2).
   이 항 없이 SAC를 이으면 성공률이 0으로 무너졌다.

시뮬 랜덤화: 관측 오차(descend_ftpc_n_s12와 같음), 마찰 0.7~1.3, 회차 절반에서 팔이 목표 높이보다
0~7 mm 위에서 멈춤(실물 처짐 #70, 12/16 z 허용 8 mm). 가상 ROS 재생에서 첫 모델이 4 mm 위에서 멈춰
놓지 못한 것을 보고 넣었다.

체크포인트 선택(seed 5000~5099, 잡음 없음): 행동 복제 87, SAC 30k 0, 80k 96, 90k 69, 100k 97 → 100k.
`checkpoint_select.csv`.

## 비교 (seed 7000~7099, 같은 배치·마찰·관측)

`summary.csv`, `trials.csv`. 숫자는 성공 횟수.

| 조건 | 규칙 스크립트 | 행동 복제 | full SAC | grasp_place_sac |
|---|---|---|---|---|
| official (10) | 7 | 7 | 5 | 10 |
| clean (100) | 74 | 87 | 81 | 99 |
| edge (8) | 7 | 8 | 6 | 8 |
| bias1 (100) | 78 | 72 | 79 | 99 |
| friction 0.7 (100) | 45 | 60 | 60 | 78 |
| friction 1.3 (100) | 67 | 72 | 73 | 100 |
| 팔 멈춤 floor (100) | 68 | 76 | 78 | (해당 없음) |

실패는 대부분 `grasp_lost`(clean에서 full SAC 18회): 닫은 직후 들거나 옮기다 큐브가 빠진다.
45도 근처로 놓인 큐브에서 많다. 기존 단계 제어(grasp_place_sac)는 정렬 하강·잡은 자리 고정 들기를
규칙으로 하므로 이 실패가 거의 없다.

## 가상 ROS 재생

`tests/test_ros_transport.py`의 `test_logged_pose_through_ready_to_full_policy`,
`test_seed9_through_ready_to_full_policy`: 준비 자세 → full SAC → 유지 2 s 성공.
닫는 동안 정책 XYZ를 쓰던 첫 버전은 실물 runner의 닫힘 정착 확인(시뮬보다 김) 동안 팔이 7 cm 흘러가
실패했고, 닫는 동안 XYZ를 멈추도록 고쳤다.

## 실물 실행

```
python -m robot.control --mode policy --from-current --check-start --model policies/full_sac/policy_final.zip
python -m robot.control --mode policy --from-current --real --model policies/full_sac/policy_final.zip --record runs/g15_full_sac
```

모델 옆 `config_resolved.yaml`이 full 관측이면 실행기가 full 모드로 바꾼다(`robot/adapter.py policy_config`).
실물에서는 아직 돌려보지 않았다.

## 다시 만들기

```
python -m learning.train_full --output runs/full_train --steps 100000 --workers 8 --seed 31
python -m learning.evaluate_full --output runs/full_eval --seed-start 7000 --models script=script bc=full:policies/full_sac/policy_bc.zip full_sac=full:policies/full_sac/policy_final.zip grasp_place_sac=phase:policies/grasp_place_sac/policy_final.zip
python -m pytest -q tests/test_full_control.py tests/test_ros_transport.py -k full
```
