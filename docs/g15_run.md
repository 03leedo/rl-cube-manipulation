# G15 실물 로봇팔 실행 순서

Jetson에서 카메라·모터·FK·IK를 실행하고 Ubuntu 실습 PC에서 SAC 정책을 실행한다. 이 안내서에서는 [팀원 PR #62](https://github.com/03leedo/rl-cube-manipulation/pull/62)의 모델을 선택한다. 기존 정책도 같은 절차로 실행할 수 있다. **실물 동작은 아직 검증하지 않았다.** 한 블록씩 실행하고 다음 단계의 확인 조건을 읽는다.

| 터미널 | 역할 |
|---|---|
| Jetson J1, J2, J3 | 드라이버, FK, IK |
| Jetson J4, J5 | 카메라, 큐브 관측 |
| Jetson J6 | 토크 요청 및 해제 |
| 실습 PC P1 | 준비 자세 측정, 미리보기, 준비 또는 정책 실행기 중 하나 |
| 실습 PC P2, P3 | 시작·정지 서비스, 상태 확인 |

## 0. 같은 소스 준비

현재 브랜치는 로컬 전용이다. PC와 Jetson에 같은 버전의 코드를 준비한다. 수업 환경이 이미 구성된 경우 아래 모든 터미널의 프로젝트 경로를 실제 경로로 맞춘다. 기본 경로는 `~/term_project_wen`이다. 설치는 [실습 안내서](../practice.md)의 1절을 참고한다.

선택 사항으로 Windows 저장소 루트의 PowerShell에서 커밋한 코드를 압축할 수 있다. GitHub에 올리지 않고 두 장치의 별도 빈 폴더에 같은 사본을 배치할 때 사용한다. 장비별 보정값은 따로 보존한다.

```powershell
git log -1 --oneline
git -c core.autocrlf=false archive --format=tar.gz --output="$env:USERPROFILE\Downloads\g15-$(git rev-parse --short HEAD).tar.gz" HEAD
```

## 1. 매 터미널의 공통 환경

**Jetson J1~J6**에서 각각 실행한다.

```bash
cd ~/term_project_wen
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

**실습 PC P1~P3**에서 각각 실행한다. PC의 가상환경은 ROS 2 Humble의 Python 패키지를 불러올 수 있어야 한다.

```bash
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -c 'import rclpy, torch, stable_baselines3, mujoco, yaml'
```

**PC P1**에서 정책을 선택한다. 이후 P1에서 실행기를 교체할 때 이 터미널을 유지한다. 새 터미널이면 공통 환경과 이 블록을 다시 적용한다.

```bash
MODEL=policies/descend_ftpc_n_s12/policy.zip
READY_ARGS=()
test -s "$MODEL" && test -s "$(dirname "$MODEL")/config_resolved.yaml" && echo "모델 확인 $MODEL"
```

- #62는 접근·하강 정렬·운반에서 SAC를 사용한다. 하강 XY는 기준점에서 축별 최대 ±2 mm를 보정한다.
- 기존 정책을 사용하려면 P1에서 `MODEL=policies/policy_final.zip`으로 바꾼다. 이 경우 접근·운반에 SAC를 사용한다.
- 선택한 파일의 경로에 맞춰 [config.yaml](../config.yaml)의 `real.policy_control_overrides`가 적용된다. 모델 이름이나 폴더를 바꾸지 않는다. 실행기가 모델 옆 학습 설정과 대조한다. `policy config mismatch`가 발생하면 파일 조합을 확인한다.

장비 없이 먼저 점검하려면 P1에서 다음을 실행한다. 첫 줄은 실제 정책 두 개의 MuJoCo 비교이며 두 번째 줄은 가상 서보 시험이다. ROS 토픽으로 명령을 발행하지 않는다.

```bash
python3 -m scripts.compare_g15_policies --seeds 0 1 2 3 4 5 6 7 8 9
python3 -m pytest -q -s tests/test_arm_hold.py tests/test_ready_pose.py tests/test_ready.py tests/test_ros_transport.py tests/test_robot_adapter.py
```

## 2. Jetson에서 빌드 및 노드 실행

소스를 바꾼 뒤 J1에서 한 번 빌드한다. 두 빌드가 성공하고 설치본의 관절 설정이 일치하는지 확인한다.

```bash
python3 -c 'import rclpy, scservo_sdk, vassar_feetech_servo_sdk'
test -r /dev/ttyACM0 && test -w /dev/ttyACM0 && echo '모터 포트 권한 확인'
(cd ros2_ws && colcon build --symlink-install --packages-select week06_ee_control)
(cd vision && source ~/week7/.venv/bin/activate && colcon build --base-paths week07_vision_control --symlink-install --packages-select week07_vision_control)
source ros2_ws/install/setup.bash
share=$(ros2 pkg prefix --share week06_ee_control) && echo "$share" && cmp ros2_ws/src/week06_ee_control/config/joints.yaml "$share/config/joints.yaml" && echo '관절 설정 일치'
```

**J1 드라이버** — 시작 시 토크가 해제된다. 팔이 내려오지 않게 지지한 상태에서 실행한다. 해당 장비의 모터 포트는 이 드라이버만 사용한다.

```bash
source ros2_ws/install/setup.bash
ros2 run week06_ee_control arm_driver
```

J1에 `Servo torque disabled on startup`이 나오고 관절 읽기 오류가 없어야 한다.

**J2 순기구학**

```bash
source ros2_ws/install/setup.bash
ros2 run week06_ee_control fk_solver
```

**J3 역기구학**

```bash
source ros2_ws/install/setup.bash
ros2 run week06_ee_control ik_solver
```

**J4 카메라**

```bash
source vision/install/setup.bash
source ~/week7/.venv/bin/activate
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

**J5 보라색 큐브 관측** — 카메라와 작업판 위치가 달라졌다면 [보정 절차](../practice.md#3-큐브-한-개의-좌표를-pc까지-보내기)를 먼저 수행한다.

```bash
source vision/install/setup.bash
source ~/week7/.venv/bin/activate
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

**PC P2 수신 확인** — 관절 6개, `base_link` 좌표, 실제 위치와 일치하는 `"valid": true` 큐브를 확인한다. 큐브를 가렸다가 다시 보이게 한 뒤 세 번째 명령을 반복해서 관측이 갱신되는지 확인한다. 준비 이동만 점검하면 J4·J5와 세 번째 명령을 생략할 수 있다.

```bash
ros2 topic echo /joint_states --once
ros2 topic echo /ee_pose --once
ros2 topic echo /g15/cube_observation --once
```

**PC P3 상태 관찰** — P1 실행기가 올라오면 상태를 볼 수 있다. P2와 J6는 언제든 중단할 수 있도록 남겨 둔다.

```bash
ros2 topic echo /g15/status std_msgs/msg/String
```

## 3. 준비 자세 기록과 경로 미리보기

P1에서 팔이 지지된 채 움직이지 않고 그리퍼가 비어 열린 상태인지 확인한다. 첫 명령은 읽기 전용이다. 6개 관절의 평균, 손목 위치, 기울기, 기존 목표 대비 5개 팔 관절 차이를 출력한다.

```bash
python3 -m robot.ready_pose --config config.yaml --seconds 2
```

**선택 사항** — 현장에서 확인한 자세를 새 준비 목표로 쓰고 싶을 때만 그 자세에서 아래 블록을 실행한다. 현재 팔이 놓인 임의의 위치를 그대로 준비 목표로 저장하지 않는다. 파일은 새로 생성하며 `config.yaml`은 그대로 유지된다.

```bash
POSE="records/ready_$(date +%Y%m%d_%H%M%S).yaml"
python3 -m robot.ready_pose --config config.yaml --seconds 2 --output "$POSE" && READY_ARGS=(--ready-pose "$POSE")
```

측정이 실패하면 다음 단계로 진행하지 않는다. 저장한 파일을 나중에 다시 쓰려면 P1에서 `READY_ARGS=(--ready-pose records/실제파일명.yaml)`로 선택한다. 기본 준비 자세로 돌아가려면 `READY_ARGS=()`를 사용한다.

**P1 준비 경로 미리보기** — 모터 명령을 발행하지 않는다.

```bash
python3 -m robot.control --mode ready --config config.yaml "${READY_ARGS[@]}" --dry-run
```

**P2 시작 요청**

```bash
ros2 service call /g15/ready/start std_srvs/srv/Trigger '{}'
```

P3의 `ready_plan`과 `ready_preview_complete`를 확인한다. 미리보기는 경로 계산까지만 수행한다. P1에서 Ctrl+C로 종료한다. 경로의 작업면·장애물 간격과 팔의 실제 도달성을 확인한다. 수업 모델에서 가져온 작업면 높이, 집게 방향, 파지 중심은 실물과 대조해야 한다.

## 4. 토크 유지와 준비 자세 단독 확인

**J6 토크 활성화** — 팔을 안전하게 지지하고 작업 반경을 비운다. 다른 정책·조이스틱·목표 발행기를 종료한다. J1~J3이 동작하는 상태에서 토크만 한 번 요청한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

J1의 `Servo torque enabled; current pose is the initial hold target`과 실제 자세 유지를 확인한다. 요청 명령이 끝나도 드라이버의 활성화 확인이 필요하다. 예상하지 못한 이동, 통신 오류 또는 해제 확인 실패가 있으면 실행을 중지한다. 토크 요청만으로 준비 이동이 시작되지는 않는다.

**P1 준비 이동 실행기** — 처음에는 이 단독 단계에서 목표를 확인한다.

```bash
python3 -m robot.control --mode ready --config config.yaml "${READY_ARGS[@]}" --real \
  --record "records/ready_move_$(date +%Y%m%d_%H%M%S)"
```

**P2 실제 준비 이동 시작**

```bash
ros2 service call /g15/ready/start std_srvs/srv/Trigger '{}'
```

P3의 `ready_reached`와 실제 도착을 확인한다. P1 실행기를 Ctrl+C로 종료한다. J1 드라이버는 계속 켜 둔다. 준비 이동은 그리퍼의 현재 개방각을 유지한다. 토크 활성화가 확인되지 않으면 이동을 시작하지 않는다.

## 5. SAC 정책 실행

P1에서는 항상 실행기 한 개만 띄운다. 아래 단계는 빈 그리퍼가 열린 준비 자세에서 진행한다. 큐브와 그리퍼가 접촉하지 않아야 한다. P2의 시작 요청이 승인되면 한 회차가 진행된다.

**P1 정책 미리보기**

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --dry-run --record "records/policy_preview_$(date +%Y%m%d_%H%M%S)"
```

**P2 미리보기 시작**

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

P3의 `started`에 선택한 모델과 `policy_phases`가 나오는지 확인한다. #62는 `ALIGN_DESCEND`가 포함된다. `planned`에서 첫 목표를 확인한 뒤 P1을 Ctrl+C로 종료한다. 정지한 실물 피드백으로는 미리보기가 전체 회차를 진행할 수 없다.

**P1 실제 정책 실행기** — 아래 A와 B 중 한 가지만 사용한다.

**A. 이미 준비 자세에 도착한 상태에서 출발**

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --real --record "records/policy_real_$(date +%Y%m%d_%H%M%S)"
```

**B. 검증한 준비 경로를 거쳐 정책까지 연속 실행** — 도착 후 새 큐브 관측이 0.30초 안에 필요하다. 이 방식은 준비 이동도 30초 제한에 포함된다.

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --prepare-first --real --record "records/policy_real_$(date +%Y%m%d_%H%M%S)"
```

**P2 실제 회차 시작** — 이 요청부터 목표가 발행될 수 있다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

P3에서 `APPROACH → ALIGN_DESCEND → CLOSE → LIFT → TRANSPORT → LOWER_RELEASE → RETREAT → HOLD`와 `finished`를 확인한다. `success: true`라는 서비스 응답은 시작 승인만 의미한다. 최종 결과는 `finished`의 `success`와 `reason`, 실제 큐브 위치와 해제 상태로 확인한다. P1에서 지정한 디렉터리의 `control.jsonl`에 상태가 남는다.

## 6. 중단과 종료

**P2 정책·준비 이동 중단** — 목표 발행이 중단된다. 기존에 받은 목표는 드라이버의 명령 제한 시간까지 유효할 수 있다. 토크 상태는 유지된다. 이 소프트웨어 서비스는 물리적 비상정지를 대신할 수 없다.

```bash
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

P1 실행기를 종료한다. **J6에서 팔을 지지한 뒤** 토크 해제를 요청한다. 토크가 풀리면 팔이 내려올 수 있다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

J1의 `Servo torque disabled`를 확인하고 나머지 노드를 종료한다. 통신 장애로 해제가 확인되지 않으면 토크 상태를 단정하지 않는다. 위험한 움직임이나 통신 불능 시 현장 장비의 비상정지 절차를 따른다.

## 7. 중단 로그 읽기

| 로그 | 확인할 내용 |
|---|---|
| `cube_stream_timeout` | 최신 영상 메시지를 PC에서 0.30초 넘게 받지 못했다. J4·J5와 네트워크를 확인한다. |
| `stale cube capture` 또는 `missing or stale cube` | 마지막 유효 관측의 시차·나이가 초과됐다. P3의 `cube_rx_age_s`와 `samples.cube.age_s`를 비교한다. |
| `camera_timeout`, `stale_after_inference`, `processing_error` | 카메라 또는 추론 오류다. 가림으로 연장되지 않는다. |
| `missing fresh cube after ready` | 준비 도착 후 새로 촬영한 유효 영상이 없었다. |
| `stale joints`, `stale fk` | 0.20초 안에 새 관절 또는 같은 시각으로 짝이 맞는 FK를 받지 못했다. |
| `IK feedback timeout` | IK 회신이 0.30초 넘게 지연됐다. J3과 네트워크를 확인한다. |

중단 후에는 원인을 확인하고 준비 자세와 관측을 다시 점검한다. 자동 재시작하지 않는다. 카메라·드라이버·IK는 같은 Jetson에서 실행한다. PC의 단조 시계로 수신 간격을 재고 Jetson에서 생성한 촬영 시각과 관절·FK 시각을 서로 비교한다. PC와 Jetson의 절대 시계 차이는 이 계산에 들어가지 않는다.

PC 실행기의 20 ms 타이머는 정책 계산과 목표 발행 타이머 사이에도 입력을 검사한다. 세 타이머가 같은 ROS 실행기를 사용하므로 실행기 자체가 멈추면 검사도 지연될 수 있다. 새 영상에서 `no_target` 또는 `unreliable_face`가 연속으로 올 때만 마지막 유효 좌표를 최대 2.80초까지 쓴다. 그 시간도 최종 2초 성공 판정에서 제외한다. [가상 드라이버와 MuJoCo 비교 결과](../records/g15_hold_ready.md)를 함께 확인한다.

명령 형식은 ROS 2 Humble의 [토픽 발행](https://github.com/ros2/ros2cli/blob/humble/ros2topic/ros2topic/verb/pub.py)과 [서비스 호출](https://github.com/ros2/ros2cli/blob/humble/ros2service/ros2service/verb/call.py) 구현을 따른다.
