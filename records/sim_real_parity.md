# 시뮬 ↔ 실물 어댑터 통합 검사 (#18)

2026-12-07에 main + #15(실물 판정 기준) + #17(고정 pitch 모드) + #7(관측 노이즈)을 로컬에서 합쳐 확인했다.

- 테스트 156개 모두 통과, 건너뛴 것 없음 (ROS `rclpy` 포함).
- 기존 학습 run 3개(`exp_bonus_*`)는 현재 설정과 `task`·`observation`·`control`이 같아서 실물 정책 로더(`robot.adapter.load_policy`)를 통과한다.

## 그림자 실행

시뮬 회차를 정책(`exp_bonus_smooth`, seed 100~119)으로 돌리면서, 틱마다 두 경로로 제어 상태를 만들었다.

- 시뮬 경로: `PickPlaceEnv` 측정 → `ControllerState`
- 실물 경로: 같은 관절값을 week06 `forward_matrix`에 넣고, 큐브 참값은 비전 패킷 형식으로 만들어 `robot.adapter.Arm.state()`에 넣는다.

두 상태를 각각 `PhaseController`에 넣고, 실물 쪽 행동은 `load_policy`의 `predict`로 따로 구했다. 단계·명령이 처음 어긋나는 틱을 기록했다.
- 스크립트: `records/shadow_real.py <run> <seed 수> <파지 XY 허용 m> [잡힘 각도 범위 lo,hi]`
- 회귀 테스트: `tests/test_sim_real_parity.py` (oracle 행동, seed 0·3)

## 결과

| 항목 | 결과 |
|---|---|
| week06 FK vs MuJoCo gripperframe 위치 (관절값 200개) | 차이 0.00 mm, 관절 한계 동일 |
| gripper frame 축 | 고정 회전 하나만큼 다름 (아래 변환) |
| 측정 지연 수정 전 잡는 중심 차이 | 최대 1.24 mm → 단계 전환이 한 틱 어긋남 |
| 측정 지연 수정 후 잡는 중심·손목 yaw 차이 | 0.00 mm, 0.000° |
| 파지 XY 허용 4 mm (#15 기본값) | **20/20회 LIFT 중 `grasp_lost`** (시뮬은 20/20 성공) |
| 파지 XY 허용 6 mm·10 mm | 실물 경로가 시뮬과 같은 단계로 끝까지 진행 (어긋남 0/20, 10 mm) |

### 측정 지연 (수정함)

- `mj_step` 뒤의 site 위치와 접촉은 마지막 물리 스텝을 시작할 때 값이라 2 ms 늦다.
- 실물은 현재 관절값의 FK를 쓰므로, 틱 끝에 `mj_forward`로 다시 계산하게 했다.
- 수정 후에도 스크립트 검증은 그대로 20/20, 경계 8/8이다.

### 파지 XY 허용 거리

- 4 mm에서 `grasp_lost`가 난 순간, 잡는 중심과 큐브 중심 거리는 4.2~5.4 mm였다.
- 닫으면 큐브가 고정 jaw 쪽으로 밀리기 때문이다 (#5에서 약 −5 mm로 측정).
- 비전이 보는 윗면 중심 기준으로는 운반 중 최대 8.2 mm까지 벌어진다 (#15 리뷰).
- 그래서 실측 전 시작값은 10 mm 정도가 안전하다.

### 시뮬 값을 실물 gripper frame으로 옮기면

| 실물 설정 키 | 시뮬과 같은 값 |
|---|---|
| `gripper_frame_to_grasp_center` | `[-0.0125, 0, -0.010]` |
| `wrist_yaw_mapping` | `[-1, 0, 0]` (90° 대칭이라 부호 무관) |
| `tool_pitch_rad` 수직 하강 | `π/2` (관절 합 정의가 같음) |

### 남은 차이 (단계 전환에는 영향 없음)

- `supported`
  - 시뮬은 작업면 접촉·기울기·높이를 모두 본다.
  - 실물은 높이 ±3 mm만 본다.
  - 회차마다 APPROACH·CLOSE에서 한두 틱 다르다.
- `gripper_open`
  - 시뮬은 열림각 −0.05 rad 이상이면 열림이다.
  - 실물은 열림각 ±`joint_tolerance_rad` 안이어야 열림이다.
- 잡힘 각도
  - 시뮬은 잡힌 각도(약 0.00 rad)가 빈 닫힘 명령(0.0)과 같아서, 실물처럼 각도 범위로 잡힘을 판정할 수 없다.
  - 검사에서는 범위를 직접 넣었다.
  - 실물에서는 `gripper_closed_rad`가 잡힌 각도보다 확실히 작아야 각도 범위 판정이 동작한다.
