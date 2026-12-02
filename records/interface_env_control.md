# 환경 ↔ PhaseController 연결 메모 (이도헌 → 곽동헌)

작성 2026-12-02. `learning/env.py`의 `PickPlaceEnv`가 `robot.control.PhaseController`를 어떻게 쓰는지,
그리고 확인·합의가 필요한 항목을 정리한다. (README 4.4 "제어 → 환경")

## 1. 환경이 ControllerState를 만드는 방법 (시뮬레이션)

| 필드 | 시뮬레이션에서 계산하는 방법 |
|---|---|
| `eef_position_m` | gripperframe + `model.grasp_center_offset_m` (그리퍼 좌표계). 현재 offset 0, 캘리브레이션 예정(#5) |
| `cube_position_m`, `cube_yaw_rad` | MuJoCo 큐브 자세를 base_link로 변환 |
| `gripper_yaw_rad` | jaw가 닫히는 축(gripperframe +Z)의 base 기준 yaw |
| `gripper_open` | 측정 그리퍼 각도 ≥ `gripper_open_rad − 0.05` |
| `grasped` | 고정·이동 jaw **둘 다** 큐브와 접촉하고 그리퍼가 열린 상태가 아님 (명령으로 판정하지 않음) |
| `lifted` | grasped이고 큐브 밑면이 작업면 위 `task.lift_min_height_m`(10 mm) 이상 |
| `released`, `supported`, `bottom_inside` | `SuccessTracker`가 실제 접촉·높이·기울기·4꼭짓점으로 계산 |
| `valid` | 시뮬레이션은 항상 True |
| `ik_valid` | IK가 20틱(1 s) 연속 실패하면 False |

명령 적용: `target_position_m`(잡는 중심) → gripperframe 목표로 변환 → XYZ+pitch IK(축소 재시도 1/0.5/0.25/0.125,
관절 변화 `max_joint_delta_rad` 제한). `grasp_yaw_rad`는 손목 관절값으로 직접 쓰지 않고, 시뮬 기구학으로
jaw 축이 그 yaw(90도 대칭)가 되는 wrist_roll을 수치로 푼다. `gripper_open` → `gripper_open_rad / gripper_closed_rad`.

호출 순서는 practice.md 9.4 그대로: 측정 → `update(state, action, dt)` → 명령 적용 → 물리 0.05 s → 측정.
첫 호출 dt=0, 이후 dt는 실제 `data.time` 차이. `command.done`이면 물리를 더 진행하지 않는다.
SB3에는 정책 단계(APPROACH/TRANSPORT)의 전이만 보이고, 나머지 단계는 env 안에서 행동 0으로 계속 진행한다.

## 2. 확인 부탁 / 제안

1. **운반 중 손목을 목표 사각형 축에 맞추기 (제안).** 지금은 잡기 시작 때 `grasp_yaw`를 고정한다.
   그러면 큐브가 처음 놓였던 yaw 그대로 목표에 내려간다. 45도로 내려가면 위치 허용 오차가 ±7.3 mm,
   변이 목표와 평행하면 ±12.5 mm다. TRANSPORT/LOWER_RELEASE에서
   `grasp_yaw = 잡은 yaw + wrap(목표 사각형 yaw − 큐브 yaw, π/2)`로 돌리면 성공 여유가 커진다.
   물리 검증은 시뮬레이션(#5)에서 해서 결과를 공유하겠다.
2. **`tests/test_phase_controller.py` 한 줄 수정 (커밋 5202d5c).** `learning.env`는 numpy·PyYAML·gymnasium이
   필요해서 `python -S`로는 import할 수 없다. "import만으로 rclpy·mujoco·torch가 올라오지 않고
   PhaseController를 그대로 다시 내보낸다"는 원래 목적은 유지했다. 괜찮은지 확인 부탁.
3. **`config.yaml`의 control.* 시뮬 잠정값.** null이던 칸에 시뮬레이션 값을 넣고 주석으로 표시했다.
   12/5 실물 점검 후 실측값으로 바꿔주면, 학습 전에 시뮬레이션에서 같은 값으로 다시 검증한다.
4. **목표 X=0.39의 접근 pitch.** 시뮬 IK 기준 SO-101은 목표 지점에서 수직 하강이 안 되고 약 30도 기울여야
   도달한다 (시작 영역 대부분 0도, 먼 모서리 10도). 실물 IK의 도달성 점검(8.2) 때 같이 확인 부탁.
