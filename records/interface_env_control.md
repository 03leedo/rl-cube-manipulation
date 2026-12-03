# 환경 ↔ PhaseController 연결 메모 (이도헌 → 곽동헌)

작성 2026-12-02, #5 반영 갱신 2026-12-02. `learning/env.py`의 `PickPlaceEnv`가
`robot.control.PhaseController`를 어떻게 쓰는지와, 확인·합의가 필요한 항목을 정리한다 (README 4.4 "제어 → 환경").

## 1. 환경이 ControllerState를 만드는 방법 (시뮬레이션)

| 필드 | 시뮬레이션에서 계산하는 방법 |
|---|---|
| `eef_position_m` | gripperframe(손끝) + `model.grasp_center_offset_m` [-10, 0, +12.5] mm (그리퍼 좌표계) |
| `cube_position_m`, `cube_yaw_rad` | MuJoCo 큐브 자세를 base_link로 변환 |
| `gripper_yaw_rad` | jaw가 닫히는 축(gripperframe +Z)의 base 기준 yaw |
| `gripper_open` | 측정 그리퍼 각도 ≥ `gripper_open_rad − 0.05` |
| `grasped` | 고정·이동 jaw **둘 다** 큐브와 접촉하고 그리퍼가 열린 상태가 아님 (명령으로 판정하지 않음) |
| `lifted` | grasped이고 큐브 밑면이 작업면 위 `task.lift_min_height_m`(10 mm) 이상 |
| `released`, `supported`, `bottom_inside` | `SuccessTracker`가 실제 접촉·높이·기울기·4꼭짓점으로 계산 |
| `valid` | 시뮬레이션은 항상 True |
| `ik_valid` | IK가 20틱(1 s) 연속 실패하면 False |

명령 적용 순서 (한 틱 = 0.05 s):
1. `target_position_m`(잡는 중심)을 gripperframe 목표로 바꾼다.
2. 한 틱에 최대 `model.max_eef_step_m`(8 mm)까지만 이동한다.
3. IK: 위치 XYZ는 정확히 맞추고, 남는 자유도로 접근축을 가능하면 수직으로 둔다.
4. 관절 목표는 직전 목표에서 이어서 만들고 `max_joint_delta_rad`로 제한한다.
5. 그 목표를 0.05 s 동안 직선으로 옮긴다.

`grasp_yaw_rad`는 손목 관절값으로 직접 쓰지 않는다. 시뮬 기구학으로 jaw 축이 그 yaw(90도 대칭)가 되는
wrist_roll을 수치로 푼다. `gripper_open`은 `gripper_open_rad` / `gripper_closed_rad`로 바꾼다.

호출 순서는 practice.md 9.4 그대로다: 측정 → `update(state, action, dt)` → 명령 적용 → 물리 0.05 s → 측정.
첫 호출의 dt는 0이고, 이후 dt는 실제 `data.time` 차이다. `command.done`이면 물리를 더 진행하지 않는다.
SB3에는 정책 단계(APPROACH/TRANSPORT)의 전이만 보인다. 나머지 단계는 env 안에서 행동 0으로 계속 진행한다.

## 2. `robot/control.py` 변경 (커밋 참고, 확인 부탁)

스크립트 검증에서 목표 영역 안에 놓기가 0/20이었다. 아래 두 가지를 바꾸고 20/20 + 경계 8/8이 됐다
(`records/scripted_validation.json`). 두 변경 모두 기존 테스트 16개를 그대로 통과하고,
`place_offset_xy_m`가 없으면 예전 동작과 같다.

1. **운반 중 손목을 목표 사각형 축에 맞춘다.**
   - 잡을 때 `_place_yaw = 잡은 yaw − remainder(큐브 yaw, π/2)`를 계산한다.
   - LIFT부터는 grasp_yaw로 이 값을 보낸다. 큐브가 그리퍼와 같이 돌아서 큐브 변이 목표 축(0도)과 나란해진다.
   - 위치 여유가 45도일 때 ±7.3 mm에서 ±12.5 mm로 커진다.
   - TRANSPORT → LOWER_RELEASE 전이에 "손목이 `_place_yaw`에 `yaw_tolerance_rad` 이내" 조건을 추가했다.
2. **내려놓는 지점 보정 `control.place_offset_xy_m` (선택 키, 기본 [0, 0]).**
   - 목표 X=0.39에서는 관절 한계 때문에 접근축이 약 34도 기운다. 그래서 큐브도 기운 채 내려간다.
   - 놓으면 큐브가 아래 모서리를 축으로 평평해지면서 바깥(+X)으로 약 11 mm 밀린다.
   - 그래서 내려놓는 지점을 목표 중심 + offset으로 했다. 시뮬 값은 [-0.011, 0].
   - TRANSPORT 목표(관측·보상), LOWER_RELEASE·RETREAT 위치 판정이 모두 이 지점을 쓴다.
   - 실물에서도 같은 현상이 있는지 12/5에 같이 확인 부탁. 없으면 0으로 두면 된다.

## 3. 확인 부탁 / 제안

1. **`tests/test_phase_controller.py` 한 줄 수정 (커밋 5202d5c).**
   - `learning.env`는 numpy·PyYAML·gymnasium이 필요해서 `python -S`로는 import할 수 없다.
   - 원래 목적은 유지했다: import만으로 rclpy·mujoco·torch가 올라오지 않고, PhaseController를 그대로 다시 내보낸다.
2. **`config.yaml`의 control.\* 시뮬 잠정값.** 12/5 실물 점검 후 실측값으로 바꿔주면, 학습 전에 시뮬에서 다시 검증한다.
   - 높이는 모두 잡는 중심의 base_link z다 (안착한 큐브 중심 z = 0.0077).
   - 시뮬 값: `grasp_height_m` 0.010, `place_height_m` 0.016 (34도 기운 큐브의 아래 모서리가 작업면에 닿는 높이).
   - `gripper_closed_rad`는 0.0. −0.1이면 최대 토크로 jaw가 큐브를 파고들어 튕겨 나간다.
3. **목표 X=0.39의 접근 pitch.**
   - 시뮬 IK 기준 SO-101은 목표 지점에서 수직으로 내려갈 수 없고, 약 34도 기울어져야 도달한다.
   - 시작 영역은 대부분 0도, 먼 모서리는 10도다.
   - 실물 IK 도달성 점검(8.2) 때 같이 확인 부탁.

## 4. 시뮬에서 고친 것 (참고: 실물에도 비슷한 문제가 생길 수 있음)

| 증상 | 원인 | 조치 (env.py) |
|---|---|---|
| 운반 중 팔이 위아래로 ±20 mm 출렁이며 큐브 놓침 | pitch를 5도 단위로 골라 틱마다 관절이 0.15 rad씩 튐 | 남는 자유도로 접근축을 연속적으로 수직에 가깝게 |
| 같은 증상 | 측정 관절(목표보다 늦음)에서 IK를 풀어 목표가 흔들림 | 직전 관절 목표에서 이어서 풂 |
| 같은 증상 | 관절 목표를 한 번에 바꿔 서보 토크(±3.35 Nm) 포화 | 0.05 s 동안 목표를 직선 보간 |
| LIFT·놓기에서 큐브를 작업면에 박음 | 50 mm를 한 틱에 이동 | 잡는 중심 이동 8 mm/틱 제한 |
| 먼 모서리 yaw 0에서 큐브를 밀어냄 | 기운 고정 jaw가 큐브 옆면에 닿음 (여유 1 mm) | 잡는 중심 offset z 12.5 mm (여유 약 3 mm) |
