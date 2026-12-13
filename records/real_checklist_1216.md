# 실물 실습 체크리스트 (12/16 수 또는 12/18 금)

## 0. 먼저 반영
- 실습 PC와 Jetson에서 `git pull`을 한다. #57~#60 수정이 들어 있어야 한다.

## 1. 준비 자세 실측·기록 ⚠️ 반드시 할 것
12/12에는 준비 자세 값이 비어 있었다. 시작 검사도 빡빡하고 이동 스크립트도 실패해서 팔이 전혀 움직이지 못했다.

1. 토크를 끈다: `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: false}"`
2. 팔을 손으로 접는다.
   - 그리퍼는 아래로 30~45°로 둔다. 열림·닫힘은 상관없다.
   - 다시 놓을 수 있게 위치를 표시한다.
3. `python3 -m robot.ready_pose --config config.yaml`을 실행한다. 출력된 줄을 `config.yaml`의 `real` 절에 붙이고 커밋한다.
   - 붙일 줄: `ready_joint_positions_rad: [...]`
   - 출력에 그리퍼 기울기와 하강 기울기(0.96 rad)의 차이도 나온다.
4. 토크를 켠다: `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: true}"`
5. 팔을 조금 옮긴 뒤 `python3 -m robot.go_ready --config config.yaml`을 실행한다. 준비 자세로 돌아와 `결과: reached`가 나오는지 확인한다.
   - 이 스크립트는 정책 실행기가 멈춰 있을 때만 쓴다. 필요하면 먼저 `/g15/stop`을 호출한다.
   - 실패하면 결과 줄(`stale_joint_states`, `diverged`, `timeout`)과 드라이버 터미널 로그를 남긴다.
6. 회차가 끝날 때마다 `go_ready`로 복귀한다.

## 2. 같은 날 실측할 값 (null이면 정책 시작 불가)
| 키 | 내용 |
|---|---|
| `real.gripper_frame_to_grasp_center` | gripperframe 기준 잡는 중심 [x, y, z] m |
| `real.wrist_yaw_mapping` | gripperframe 기준 잡는 방향 축 (부호 포함) |
| `real.surface_z_m` | base_link 기준 작업면 높이 |

## 3. 정책 시작 검사 (#59)
- 준비 자세가 아니어도 시작한다. `ready_warning` 이벤트에 관절별 차이만 남긴다.
- 그리퍼 상태는 보지 않는다. 큐브를 문 채 시작하는 경우만 막는다.
- 준비 자세에서 멀수록 첫 이동이 크므로, 가능하면 `go_ready`를 먼저 실행한다.

## 4. 정책 (#56)
- 기본 정책은 `policies/descend_ftpc_n_s12/policy.zip`이다. 정책이 하강 정렬도 맡는다(규칙 목표점 + 잔차 ±2 mm).
  `python3 -m robot.control --mode policy --config config.yaml --model policies/descend_ftpc_n_s12/policy.zip --real --record records/policy_01`
- 이상하면 이전 정책으로 되돌린다. 방법은 `policies/descend_ftpc_n_s12/README.md`의 "되돌리기"를 따른다.
  - config.yaml control에서 두 줄을 지운다.
  - `--model policies/policy_final.zip`으로 실행한다.
