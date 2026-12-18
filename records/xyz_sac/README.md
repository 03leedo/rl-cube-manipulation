# XYZ SAC: 강의 Week 11~12 구성으로 바꾼 grasp_place_sac

grasp_place_sac(policies/grasp_place_sac)에서 출발해, 강의 자료에서 SAC가 맡은 부분은 SAC로,
규칙으로 구현한 부분은 규칙으로 두었다.

| 항목 | Week 11~12 | grasp_place_sac | xyz_sac (이 모델) |
|---|---|---|---|
| SAC 출력 | XYZ | XY | XYZ (dx, dy, dz) |
| X·Y축 이동 | SAC | SAC 또는 규칙 | SAC |
| Z축 이동 | SAC | 규칙 | SAC |
| 손목 | 고정 | 규칙 | 규칙 |
| 그리퍼 | 고정 | 규칙 | 규칙 (위치 조건) |
| 단계 구분 | 없음 / 단계 힌트 | 8단계 상태 제어 | 단계 힌트(관측 one-hot) |
| 단계 전환 | 정책 행동에 따라 | 규칙 조건문 | 정책이 팔을 움직인 결과로 집게 조건이 맞을 때 |
| SAC 적용 시점 | 매 step | 지정된 phase | 매 step (닫는 동안·놓은 뒤 제외) |
| IK | 규칙 | 규칙 | 규칙 |

## 제어 (`robot/full_control.py`, `control.action_size: 3`)

- 행동 3개 [-1, 1]: 측정한 잡는 중심 + 행동 × 8 mm, 높이 하한·상한으로 자름.
- 집게 규칙
  - 닫기: 잡는 중심이 큐브 XY 허용(4 mm) 안, 손목 정렬, 잡는 높이에 닿음
    (또는 그 위 10 mm 안에서 0.25 s 동안 더 못 내려감. 실물 처짐 #70).
  - 열기: 들림 뒤 목표 XY 허용 안, 놓는 높이에 닿음(또는 같은 멈춤 조건).
- 단계: APPROACH → CLOSE(잡힘) → LIFT(들림) → TRANSPORT → LOWER_RELEASE(놓임) → RETREAT → HOLD.
  정책이 어디로 움직였는지에 따라 위 조건이 맞을 때 바뀐다. 관측에 단계 3개를 힌트로 준다.
- 닫는 동안은 닫기로 정한 XY와 잡는 높이를 지킨다. 측정 위치를 목표로 하면 처짐만큼 떠서
  큐브 윗부분을 잡아 빠졌다(같은 행동 규칙 스크립트 74 → 94/100).
- 놓은 뒤 물러나기·유지는 카메라 가림(#50) 때문에 규칙.

관측 25개: 단계 3, 잡을 점·놓을 점까지 오차(15 cm·1 cm 단위), 높이, 집게 상태·명령·잡힘·들림 이력,
접근 중 손목 정렬 오차, 직전 행동 3, 최근 0.25 s 높이 변화.

## 학습

1. `learning/train_full.py --gripper rule`: 같은 행동 3개 규칙 스크립트(`learning/full_expert.py`) 시연 400회
   → 행동 복제 → DAgger 3회 → critic 예열. 행동 복제 actor는 85/100.
   이 actor를 SAC로 그대로 이어 학습하면 0~18/100으로 무너졌다(`direct_sac_training_log.csv`,
   `checkpoint_select.csv` 아래쪽).
2. `learning/train_residual_full.py`: grasp_place_sac처럼 처음 actor는 동결하고, SAC actor가 더할 잔차만
   학습한다. 행동 = clip(동결 actor + 0.3 × SAC actor). SAC 100,000 스텝, 8 환경, 엔트로피 자동.
   두 actor는 `ResidualFullPolicy` 하나로 묶어 저장해서 실물 어댑터는 SAC.load와 predict만 쓴다.
3. 체크포인트 선택(seed 5000~5099, 잡음 없음): 동결 actor 85, 40k 95, 70k 98, 100k 95 → 70k.

시뮬 랜덤화: 관측 오차(descend_ftpc_n_s12와 같음), 마찰 0.7~1.3, 회차 절반에서 팔이 목표 높이보다
0~7 mm 위에서 멈춤.

## 비교 (seed 7000~7099, 같은 배치·마찰·관측)

`summary.csv`, `trials.csv`. 숫자는 성공 횟수.

| 조건 | 규칙 스크립트 | 행동 복제 | xyz_sac | grasp_place_sac |
|---|---|---|---|---|
| official (10) | 9 | 7 | 8 | 10 |
| clean (100) | 91 | 89 | 95 | 99 |
| edge (8) | 7 | 8 | 8 | 8 |
| bias1 (100) | 88 | 93 | 94 | 99 |
| friction 0.7 (100) | 67 | 68 | 74 | 78 |
| friction 1.3 (100) | 75 | 76 | 93 | 100 |
| 팔 멈춤 floor (100) | 79 | 82 | 86 | (해당 없음) |

xyz_sac 실패 60회는 모두 `grasp_lost`(잡은 뒤 빠짐)이고, 마찰 0.7에서 가장 많다.

## 가상 ROS 재생

`tests/test_ros_transport.py`의 `test_logged_pose_through_ready_to_xyz_policy`,
`test_seed9_through_ready_to_xyz_policy`: 준비 자세 → xyz_sac → 2 s 유지 성공.

## 실물 실행 (아직 하지 않음)

```
python -m robot.control --mode policy --from-current --check-start --model policies/xyz_sac/policy_final.zip
python -m robot.control --mode policy --from-current --real --model policies/xyz_sac/policy_final.zip --record runs/g15_xyz_sac
```

모델 옆 `config_resolved.yaml`이 full 관측이면 실행기가 이 제어로 바꾼다. 실물의
`controller_tolerance_overrides`(z 8 mm)는 닫기·열기 높이 허용에도 그대로 적용된다.

## 다시 만들기

```
python -m learning.train_full --gripper rule --output runs/xyz_train --steps 100000 --workers 8
python -m learning.train_residual_full --base runs/xyz_train/policy_bc.zip --output runs/xyz_res --steps 100000 --workers 8
python -m learning.train_residual_full --base runs/xyz_train/policy_bc.zip --package runs/xyz_res/residual_checkpoints/rl_model_70000_steps.zip --output policies/xyz_sac/policy_final.zip
python -m learning.evaluate_full --output runs/xyz_eval --seed-start 7000 --models script=script:rule bc=full:policies/xyz_sac/policy_base.zip xyz_sac=full:policies/xyz_sac/policy_final.zip grasp_place_sac=phase:policies/grasp_place_sac/policy_final.zip
```

집게 개폐 시점까지 SAC가 정하는 행동 4개 구성은 `--gripper policy`로 남아 있다(로컬 브랜치
`codex/arm-rl-full-sac`에 그 모델과 비교 기록).
