# full 정책 두 컴퓨터 학습 인수인계 (#73, 12/18 작성)

새 Claude Code 세션에서 이 파일부터 읽고 시작한다. 브랜치는 `feature/full-policy`.

## 1. 지금 상태 한눈에

- 실물용 최고 정책: `policies/full_n2/policy.zip` (관측 g15_full_v5, 32칸, 행동 6칸)
  - 실물형 시뮬(학습·선택에 안 쓴 seed 2000~2099, 3000~3099) **160/200**. 이전 실물 패키지 full_ft7_a3 147/200.
  - 실패 40건: 목표 밖 놓음 18, 큐브 위 멈춤 8, 놓침 7, 운반 중 멈춤 5 등.
- 실물 4회 시도(12/18 00:30~01:15, 별도 세션 요약)
  1. 몸통 가까운 시작(손목 x < 약 0.23 m)에서 정책 기울기(0.5~0.6)가 IK에 안 닿아 대체 기울기 탐색이 한 스텝 0.9 s → feedback_timeout 0.2 s 초과로 중단.
  2. 큐브를 실제로 잘 잡았으나 잡는 중심 오프셋이 실제와 달라 잡힘 판정(거리 18.5 mm > 15 mm) 실패 → 정책이 계속 아래로 눌러 Z_LIMIT 중단.
  - 아직 들어 옮긴 시도는 없음.
- 사용자 원칙: **상황별 규칙("이 상황이면 이렇게") 금지.** 실물 보정과 항상 같은 전역 보정, 학습·실행에 똑같이 쓰는 것만 허용. 나머지는 정책이 배우게 한다(보상·관측·학습 조건으로).

## 2. 두 컴퓨터 역할

| | PC1 (WSL g15, 11개 run) | PC2 (24코어, 실물과 랜선 연결) |
|---|---|---|
| 학습 | `configs/full_ft/w_start_pitch.yaml` (몸통 가까운 시작 + 대체 기울기 벌점) | `configs/full_ft/j_jitter4.yaml`, `j_jitter6.yaml` (잡는 중심 흔들기) |
| 그 외 | 실패 분석, 시뮬 기능 추가 | 실물 실행·로그, 실물 로그로 시뮬 보정값 확인 |

- run 이름이 겹치지 않게 PC2는 이름 앞에 `pc2_`, seed는 101부터 쓴다.
- 결과·정책 공유는 git(`policies/<이름>/` 패키지)과 세션 간 메시지로 한다. **`runs/`는 절대 git add 하지 않는다.**

## 3. PC2 준비

```bash
cd <저장소>        # 예: ~/term_project_wen-full
git fetch origin && git checkout feature/full-policy && git pull
source .venv/bin/activate          # 없으면 docs/g15_run.md 1절 또는 bash scripts/setup_wsl.sh
python -m pytest -q tests          # 361 passed 확인 (imageio 없으면 test_evaluate 제외)
```

## 4. PC2에서 바로 돌릴 학습 (24코어 기준 20개 + 평가용 4코어)

```bash
scripts/run_full_ft.sh configs/full_ft/j_jitter4.yaml   pc2_j4 101 8
scripts/run_full_ft.sh configs/full_ft/j_jitter6.yaml   pc2_j6 201 6
scripts/run_full_ft.sh configs/full_ft/w_start_pitch.yaml pc2_w 301 6
```

- 각 run: 100만 step, 1 스레드, `policies/full_n2/policy.zip`에서 이어 학습(엔트로피 계수도 이어받음 `init_keep_ent_coef`).
- 속도는 PC마다 다르니 `runs/<이름>.log`의 step 진행으로 확인한다. 25,000 step마다 100회 선택 평가 → `runs/<이름>/selection_log.csv`, 최고는 `runs/<이름>/policy_best.zip`, 체크포인트 `runs/<이름>/checkpoints/policy_<step>.zip`.
- 곡선 보기: `scripts/full_curves.sh pc2_`
- 멈추기: `pkill -f "run-name pc2_j4_101 "` (자기가 띄운 것만)

### 설정 차이 (모두 full_n2 학습 설정 기반)

- 공통: 시작 범위 x 0.15~0.28 m, z 0.01~0.09 m(큐브 8 cm 안에서는 z ≥ 0.06), `pitch_reach_weight 0.3`(정책 기울기로 IK가 안 닿아 대체 기울기를 쓴 틱마다 벌점), `drag_in_hold`(놓은 뒤 집게로 큐브 밀기 벌점), 시뮬 잡는 중심 `model.grasp_center_offset_m` x = -0.018.
- `j_jitter4/6`: `training.grasp_center_jitter_m` ±4 / ±6 mm. 회차마다 제어기·정책이 보는 잡는 중심만 어긋나고 물리·보상은 그대로 → 실물 잡는 중심 보정이 몇 mm 틀려도 버티게.
  - 기준선: full_n2를 다시 학습하지 않고 흔들기 환경에서 평가하면 ±4 mm 147/200, ±6 mm 133/200(흔들기 없음 158/200). 놓침·목표 밖 놓음이 는다. 학습 후 이 숫자가 오르는지 본다.

### 12/18 추가: 실물 작업영역 한계를 시뮬에도 (중요)

- 실물 `Arm.target`은 IK 해의 gripperframe이 `joints.yaml` pose_range_limit(X 0.05~0.42, Y ±0.20, Z -0.03~0.20, 반경 0.145~0.42)을 벗어나면 회차를 끝낸다. 시뮬은 이 검사가 없어(y ±0.22 등) 정책이 실물에서 멈출 목표를 냈다.
- full_n2를 이 검사를 켠 시뮬에서 평가하면 **147/200, 그중 21건이 한계 초과 종료**(대부분 X_LIMIT, 목표 0.39 근처에서 손목 기준점 x > 0.42). 실물에서도 약 10%가 이렇게 멈출 수 있다.
- `training.real_pose_limits`로 같은 검사를 켠다(실패 종료 `pose_limit:<KEY>`). `configs/full_ft/*.yaml` 세 개 모두 켜 두었다. 평가도 이 설정으로 한다.

## 5. 평가 기준 (두 PC 공통, 이것으로만 비교)

```bash
python scripts/eval_full.py configs/full_ft/w_start_pitch.yaml runs/<이름>/policy_best.zip 2000 100
python scripts/eval_full.py configs/full_ft/w_start_pitch.yaml runs/<이름>/policy_best.zip 3000 100
```

- 두 줄 합이 200회 성공 수. **학습 중 선택 평가(100회)는 ±5~10 흔들린다**(89점짜리가 200회에서 147). 반드시 200회로 다시 확인.
- 잡는 중심 흔들기 정책은 `configs/full_ft/j_jitter4.yaml`로도 평가해 견딤 정도를 본다.
- n2(160/200)를 넘으면 패키지로 만든다: `policies/<이름>/{policy.zip, config_resolved.yaml(=runs/<이름>/config_resolved.yaml), README.md}` + `config.yaml`의 `real.policy_control_overrides`에 full_n2와 같은 항목 추가. 실물 로더 확인:
  ```bash
  python - <<'PY'
  from pathlib import Path; import math
  from robot.adapter import read_yaml, policy_config, load_policy
  from robot.control import PhaseController, ControllerState
  cp = Path("config.yaml"); cfg = read_yaml(cp); m = "policies/<이름>/policy.zip"
  eff = policy_config(cfg, cp, m); pred = load_policy(m, cp, eff)
  st = ControllerState(eef_position_m=(0.25,0,0.08), cube_position_m=(0.30,0.02,0.0125), cube_yaw_rad=0.3, gripper_yaw_rad=math.pi/2, gripper_open=True)
  print(pred(PhaseController(eff), st))
  PY
  ```

## 6. 실물 보정 주의 (사용자 확인 후 적용)

- **잡는 중심**: 정책은 시뮬에서 기하 중심보다 8 mm 깊게(x -0.018, 기본 -0.010) 학습했다. 시뮬에서 4 mm만 얕게 해도 160→140, 놓침 7→30(집게 끝으로 집음).
  - 12/18 손으로 큐브 중앙에 씌운 실측 `[-0.0296, 0.0019, -0.0095]`는 기하 중심 → 12/16과 같은 "8 mm 깊게" 벡터 `[+0.0028, +0.0038, -0.0065]`를 더한 **`[-0.0268, 0.0057, -0.0160]`**이 학습 조건과 맞는다(제안, 미확정).
  - 그러면 잡힘 판정 거리가 약 8 mm 커지므로 실물 `grasp_xy_tolerance` 15 mm → 약 25 mm 검토(시뮬은 접촉으로 잡힘 판정).
- 몸통 가까운 시작: 실물 쪽 IK 대체 기울기 탐색을 직전 기울기부터 하는 수정(실물 세션 로컬 변경)은 유지. 새 정책(pitch_reach 학습)이 나오면 요청 자체가 줄어드는지 실물 로그로 확인.
- 실습 때 `ready_joint_positions_rad` 실측·기록, go_ready 확인.

## 7. 지금까지 결론 (숫자는 200회 평가)

- 실물 조건(비전 잡음·지연·가림, 마찰 0.5~1.2)을 다 꺼도 n2는 155/200 → 남은 실패는 환경 난이도가 아니라 정책 동작(비스듬히 잡기, 손안 큐브 추정 오차, 놓은 뒤 밀기, 목표 3~12 cm 앞 멈춤)에서 온다. 실물 조건은 낮추지 않는다.
- 잡기 직전 손목-큐브 어긋남: <10° 성공 91%, 20~30° 44%. 정렬 보상(grasp_align_weight 2) + 정렬 자기 모방 시연으로 어긋남 중앙 21° → 17°.
- 놓은 뒤 손안 추정이 손목을 따라 움직이던 버그 수정(놓은 자리 고정). 효과는 재학습 정책에서 목표 밖 놓음 18→12, 대신 운반 중 멈춤이 늘어 합계 개선은 아직 없음.
- 이어 학습 시 엔트로피 계수가 0.1로 초기화되면 다 배운 정책(0.009)이 처음 5만 step 무너짐 → `init_keep_ent_coef: true`로 해결.
- 학습 곡선은 25만~45만 step에서 최고 후 오르내림. 최고 체크포인트만 믿지 말고 상위 여러 개를 200회로 다시 평가.

## 8. 작업 규칙

- 보고는 한국어. 커밋 메시지는 이슈 번호(#73) 포함, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- push는 사용자에게 묻고 나서. `runs/`는 커밋하지 않는다.
- 팀원 언급은 핸들만: `@kwakdongheon03`(제어·실물), `@starwanya`(비전).
- 시험 12/21.
