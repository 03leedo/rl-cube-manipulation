# G15 실물 로봇팔 실행 순서

Jetson과 Ubuntu 실습 PC에서 **새 Bash 터미널**을 연 상태를 기준으로 한다. 두 장치는 같은 ROS 2 네트워크를 사용한다. 수업용 ROS와 Jetson의 7주차 카메라 환경은 설치되어 있어야 한다. Windows PowerShell에서 실행하는 명령은 없다.

**처음에는 1~6절 순서대로 진행한다.** 한 번에 한 블록만 입력하고 다음 확인 조건을 읽는다. J1~J5는 실행 상태로 두고, J6은 토크 요청과 해제에 사용한다. PC에서는 P1 실행기, P2 시작·정지, P3 상태 표시를 사용한다. 장치 이름이 바뀔 때만 다른 컴퓨터로 이동한다.

실물에서 검증하기 전이다. 작업 반경과 작업면을 확인하고 비상정지 수단을 확보한다. 드라이버 시작과 종료, 토크 해제 시 팔이 내려올 수 있어 팔을 지지한다. **[중단과 해제 명령](#6-중단과-토크-해제)을 먼저 확인한다.** 가상 시험과 달리 실물에서는 모터 동작, 기계적 간섭, 통신 지연을 직접 확인해야 한다.

## 1. 두 장비에 같은 코드 준비

### 1-1. Jetson과 PC에서 각각 한 번

기존 `~/term_project_wen`에 남은 현장 자료와 빌드 결과를 보존하기 위해 별도 경로 `~/g15-run`을 사용한다. 이미 같은 브랜치를 이 경로에 받았다면 바로 다음 블록으로 이동한다.

```bash
cd ~
git clone --single-branch --branch codex/g15-hold-and-ready \
  https://github.com/03leedo/rl-cube-manipulation.git "$HOME/g15-run"
```

두 장비에서 아래를 실행한다. 출력된 브랜치가 `codex/g15-hold-and-ready`이며 마지막 커밋이 양쪽에서 같아야 한다. 기존 사본에 로컬 수정이 있으면 보존한 후 차이를 확인한다. 업데이트는 해당 브랜치의 변경 없는 사본에서만 `git pull --ff-only`로 수행한다.

```bash
cd ~/g15-run && git status --short --branch && git log -1 --oneline
```

### 1-2. Jetson 빌드 터미널

소스를 새로 받거나 변경한 뒤 한 번씩 실행한다. 카메라용 가상환경을 켜지 않은 새 터미널에서 시작한다.

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
command -v ros2 && command -v colcon &&
python3 -c 'import rclpy, scservo_sdk, vassar_feetech_servo_sdk, yaml, numpy; from importlib.metadata import version; print("servo SDK", version("vassar-feetech-servo-sdk"))' &&
test -r /dev/ttyACM0 && test -w /dev/ttyACM0 && echo '모터 포트 접근 가능'
```

SDK 시험 버전은 1.5.0이다. 포트 접근 메시지가 나오지 않으면 장치 경로와 권한을 확인한다. `/dev/ttyACM0`를 쓰는 다른 드라이버나 단독 시험은 종료한다. 아래 빌드가 모두 성공해야 한다.

```bash
(cd ros2_ws && colcon build --base-paths src --packages-select week06_ee_control) &&
(cd vision && source ~/week7/.venv/bin/activate &&
 colcon build --base-paths week07_vision_control --packages-select week07_vision_control) &&
source ros2_ws/install/setup.bash &&
share=$(ros2 pkg prefix --share week06_ee_control) &&
echo "$share" &&
cmp ros2_ws/src/week06_ee_control/config/joints.yaml "$share/config/joints.yaml" &&
ros2 pkg executables week06_ee_control &&
echo '팔 제어 패키지와 관절 설정 확인 완료'
```

출력 경로가 `g15-run/ros2_ws/install` 아래이며 `arm_driver`, `fk_solver`, `ik_solver`가 모두 표시되는지 확인한다. 이어서 같은 빌드 터미널에서 비전 환경을 확인한다.

```bash
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
python3 -c 'import cv2, rclpy, torch, torchvision, ultralytics; from cv_bridge import CvBridge; from perception.calibration import load_calibration; from week07_vision_control.vision_common import load_config, load_model; assert torch.cuda.is_available(); torchvision.ops.nms(torch.zeros((1,4),device="cuda"),torch.ones(1,device="cuda"),0.5); load_calibration("calibration.yaml"); c=load_config("vision/week07_vision_control/config/vision.yaml"); load_model("vision/week07_vision_control/models/vision_pose_best.pt",c); print("비전 설정 확인 완료", c.names)'
```

`purple_cube`가 포함되어야 한다. 저장소의 보정 파일은 12월 12일 장비 배치용이다. 검사는 형식만 확인한다. 현장 배치가 달라졌다면 [보정 절차](../practice.md#3-큐브-한-개의-좌표를-pc까지-보내기)를 `~/g15-run` 경로에 맞춰 진행하고 J5에 실제 보정 파일을 지정한다. 설치가 필요한 경우 [실습 안내서 1.4절](../practice.md)을 참고한다. 카메라 모델을 다시 학습할 필요는 없다. 이 터미널은 닫아도 된다.

### 1-3. PC 가상환경 준비

`~/term_project_wen/.venv` 또는 `~/g15-run/.venv`에 수업용 정책 환경이 이미 있으면 2절로 이동한다. 두 경로에 모두 없을 때만 PC의 새 터미널에서 실행한다.

```bash
cd ~/g15-run &&
source /opt/ros/humble/setup.bash &&
python3.10 -m venv --system-site-packages .venv &&
source .venv/bin/activate &&
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu &&
python3 -m pip install -r requirements.txt
```

## 2. Jetson 노드 시작

위에서 빌드한 터미널과 별도로 다음 J1~J6을 순서대로 연다. 각 블록에 필요한 환경 설정을 넣었다. `source` 또는 `cd`가 실패하면 해당 터미널에서 원인을 먼저 해결한다.

### J1 · 드라이버

팔을 지지한 상태에서 실행한다. [Vassar SDK의 연결 함수](https://github.com/vassar-robotics/feetech-servo-sdk/blob/main/vassar_feetech_servo_sdk/controller.py#L125-L145)는 Phase가 0이 아닌 서보에 0 설정을 시도한다. 이 절차는 [기존 G15 장비](../records/hold_ece3_l72/after_open.log)처럼 6축 모두 Phase가 이미 0인 구성을 전제로 한다.

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control arm_driver
```

`Servo torque disabled on startup`과 6축 `STS` 로그를 확인한다. 위치 읽기 오류, 설정 변경, 토크 해제 확인 실패가 있으면 중지한다. 이 시점에는 토크를 요청하지 않는다.

### J2 · 순기구학

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control fk_solver
```

### J3 · 역기구학

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control ik_solver
```

### J4 · 카메라

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

`Publishing Topcam on /top_cam (640x480, bgr8)`과 카메라 읽기 오류가 없는지 확인한다.

### J5 · 보라색 큐브 관측

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

큐브가 그리퍼에 가려지지 않도록 놓는다. 첫 추론이 끝나고 실제 위치와 맞는 새 관측이 연속으로 수신된 뒤 점검한다.

### J6 · 토크 요청용 터미널 준비

```bash
cd ~/g15-run &&
source ~/ros2_base/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic info /safety/torque_enable
```

구독자 1개와 발행자 0개를 확인한다. 이 터미널은 4절과 6절에서 다시 사용한다.

## 3. PC 연결과 토크 전 점검

### P1 · 정책 환경과 모델 선택

```bash
cd ~/g15-run &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
{ if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source ~/term_project_wen/.venv/bin/activate; fi; } &&
python3 -c 'import sys, rclpy, torch, stable_baselines3, mujoco, yaml; from std_srvs.srv import Trigger; print(sys.executable)' &&
MODEL=policies/descend_ftpc_n_s12/policy.zip &&
READY_ARGS=() &&
test -s "$MODEL" && test -s "$(dirname "$MODEL")/config_resolved.yaml" && echo "정책 확인 $MODEL"
```

아래 명령은 모두 이 P1 터미널에서 실행한다. P1을 닫았다면 이 블록을 다시 실행하고 선택한 준비 자세 파일도 다시 지정한다. 기본 예시는 [#62](https://github.com/03leedo/rl-cube-manipulation/pull/62)의 접근·하강 정렬·운반 정책이다. 기존 모델은 `MODEL=policies/policy_final.zip`으로 선택할 수 있다. 모델을 바꾸면 사전 점검부터 다시 한다.

### P2 · 관측 확인과 시작·중지 서비스

```bash
cd ~/g15-run &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
timeout 10s ros2 topic echo /joint_states --once &&
timeout 10s ros2 topic echo /ee_pose --once &&
timeout 10s ros2 topic echo /g15/cube_observation --once
```

6개 관절, `base_link` 손목 좌표, `"valid": true`인 큐브 좌표를 순서대로 확인한다. X와 Y는 m 단위다. 큐브를 옮겼을 때 방향과 이동량이 실제와 맞는지 마지막 명령을 반복해 확인한다. 출력이 없으면 J1~J5 로그와 양쪽 네트워크·ROS 도메인을 확인한다. P2는 서비스 호출용으로 남겨 둔다.

### P3 · 실행 상태 관찰

```bash
cd ~/g15-run &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic echo /g15/status std_msgs/msg/String
```

P1의 실행기가 상태를 발행하기 전에는 출력이 없을 수 있다. 짧은 점검 결과는 P1에서도 확인할 수 있다.

### P1 · 준비 자세 확인

팔을 지지하고 그리퍼가 비어 열린 상태에서 실행한다. 현재 관절각, 손목 위치, 기울기, 설정 대비 차이를 표시한다. 준비 자세와의 차이가 있어도 준비 이동 경로를 계산할 수 있다. 움직이거나 관절 한계·작업 범위를 벗어난 경우에는 진행하지 않는다.

```bash
python3 -m robot.ready_pose --config config.yaml --seconds 2
```

**선택 사항** — 보통은 기본 준비 자세를 사용하므로 다음 블록을 건너뛴다. 담당자가 현장에서 확인한 다른 준비 자세를 등록할 때만 해당 자세에서 실행한다. 현재 놓인 임의의 위치를 목표로 저장하지 않는다.

```bash
POSE="records/ready_$(date +%Y%m%d_%H%M%S).yaml"
python3 -m robot.ready_pose --config config.yaml --seconds 2 --output "$POSE" &&
READY_ARGS=(--ready-pose "$POSE")
```

저장에 실패하면 중단한다. 저장한 파일은 `READY_ARGS=(--ready-pose records/실제파일명.yaml)`로 재선택한다. 기본 자세는 `READY_ARGS=()`이다.

### P1 · 첫 정책 목표까지 사전 점검

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --configured-ready --check-start
```

시작 서비스 호출 없이 결과를 출력하고 종료한다. 다른 실행기와 조이스틱은 종료해 둔다. **`G15 사전 점검 통과`가 뜨기 전에는 토크를 요청하지 않는다.**

- 10초 안에 필요한 ROS 발행·구독 관계와 최신 관절·FK·카메라 입력이 2초간 유지되는지 확인한다. 오래된 관측이 있으면 연속 시간 계산을 다시 시작한다.
- 준비 경로와 준비 도착을 가정한 첫 정책 목표를 PC에서 계산한다. `ready_points`, `cube_xy_m`, `first_wrist_xyz_m`를 확인한다. #62 모델이면 `policy_phases`에 `ALIGN_DESCEND`가 있다.
- 모터 목표·토크를 발행하지 않고 시작 서비스도 열지 않는다. 실제 서보 통신과 토크 유지, Jetson IK 응답, 충돌 여유, 도착 여부는 확인하지 못한다. 카메라 보정, 수업 모델 기반 작업면 높이·집게 방향·파지 중심과 준비 경로의 간섭 여부는 실물과 대조한다.

## 4. 토크 활성화와 준비 자세 이동

### J6 · 현재 자세 유지

팔을 지지하고 작업 반경을 비운 뒤 한 번만 실행한다. PC의 다른 제어기나 이전 목표가 발행되고 있지 않아야 한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

**J1**에서 `Servo torque enabled; current pose is the initial hold target`을 확인하고 팔이 현재 자세를 유지하는지 확인한다. J6의 발행 성공만으로 토크 활성화 여부를 알 수 없다. 예상하지 못한 움직임이나 오류가 있으면 중단한다. 토크 요청만으로 준비 이동이 시작되지는 않는다.

### P1 · 준비 이동 실행기 대기

```bash
python3 -m robot.control --mode ready --config config.yaml "${READY_ARGS[@]}" --real \
  --record "records/ready_move_$(date +%Y%m%d_%H%M%S)"
```

### P2 · 준비 이동 시작

P3에서 새 실행기의 `monitor`와 관절·FK 수신을 확인한다. 아래 요청부터 움직일 수 있다.

```bash
ros2 service call /g15/ready/start std_srvs/srv/Trigger '{}'
```

`success: false`이면 메시지를 확인하고 중지한다. P3에서 `ready_plan`과 `finished`의 `ready_reached`를 확인하고 실제로 도착했는지 본다. 열린 그리퍼 각도는 유지한다. **P1만 Ctrl+C로 종료**한다. J1~J5와 P3은 그대로 둔다.

### G15 어깨 복귀 범위

J2의 시작 자세 하한은 −103°다. −103°에서 −100° 사이에서는 드라이버가 직전 명령보다
더 작은 각도를 거부한다. 현재 각도를 유지하거나 기존 범위로 복귀하는 데만 사용한다.
준비 자세와 정책 목표는 기존 ±100° 안에 둔다. 서보 자체의 제한값은 변경하지 않는다.
설정 변경 후에는 드라이버와 IK 노드가 모두 새 설정을 읽어야 한다.

### 빈 집게 자동 개방 옵션

사전 검사(`--check-start`)와 준비 이동(`--mode ready`, 아래 B의 `--prepare-first`, `--from-current`)에서는
`--open-empty-gripper`가 기본으로 켜져 있다(12/18부터). 실행 전에 집게가 비어 있고 벌어지는 경로에 장애물이 없는지 확인한다.
집게를 그대로 두려면 `--no-open-empty-gripper`를 붙인다. 사전 검사와 `--dry-run`은 실제 명령을 보내지 않는다.

실행기를 켠 뒤 시작 서비스를 호출하면 팔 5축의 목표를 현재 각도로 유지하면서 집게를 단계적으로 연다.
이미 개방 기준 이상이면 각도를 유지한다. 시작 각도가 파지 범위 안이면 개방을 거부한다.
개방 목표에 도달했다는 측정값을 받은 후에만 팔 이동을 시작한다. 관절 한계와 추종 오차 검사는 그대로 적용한다.

## 4-1. 단계 없는 SAC 정책 (`policies/free_sac_56`, #73)

시작부터 놓기까지 정책이 이동·집게·손목을 정한다. 실행 중 단계 전환 규칙과 단계별 보정이 없다(`robot/free_control.py`).

- **다음 실물 모델은 `policies/free_sac_56_delay/policy_final.zip`이다**(기울기 0.56, `config.yaml` 값 그대로).
  실물의 명령 지연(약 150 ms)과 팔 처짐을 넣고 다시 학습했다. 이 모델은 실물 미검증이다.
- 첫 실물 회차(12/18)는 `policies/free_sac_56`으로 했다. 잡기·들기·옮기기 뒤 손목이 흔들려 칸 밖에 놓고 시간초과.
  `policies/free_sac_75`는 `tool_pitch_rad: 0.75`가 필요하고 그 기울기의 실물 보정값이 아직 없다.
- **드라이버를 이 브랜치 것으로 다시 빌드하고 켜야 한다.** 이전 드라이버는 관절마다 속도를 따로 제한해, 접힌 자세에서
  아래로 가라는 명령에도 손이 약 65 mm 올라갔다. 드라이버를 끄면 토크가 풀리므로 **먼저 팔을 받친다.**
- `--configured-ready --prepare-first`로 실행한다. 기울기가 맞지 않은 자세에서 바로 시작하면 멈춘다.
- 실물 회차는 큐브를 집게와 나란히(0도 근처) 두고 한 번씩 실행해 기록을 확인한다.

## 5. 학습한 정책 실행

### P1 · 정책 실행기 대기

준비 자세에 도착했고 그리퍼가 비어 있으며 큐브와 접촉하지 않는 상태에서 실행한다. 처음에는 아래 A를 사용한다. A와 B를 함께 실행하지 않는다.

12/18부터 정책 모드는 시작 옵션이 없으면 `--from-current`(현재 손목 위치에서 집게 기울기와 접근 높이만 맞추고 시작)로 동작하고,
빈 집게 자동 개방도 함께 켜진다. 아래 A·B처럼 설정된 준비 자세를 기준으로 하려면 `--configured-ready`를 붙인다
(`--ready-pose`를 주면 붙이지 않아도 된다).

**A. 4절에서 이미 준비 자세에 도착한 경우**

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --configured-ready --real --record "records/policy_real_$(date +%Y%m%d_%H%M%S)"
```

**B. 추후 검증한 준비 이동부터 정책까지 한 번에 실행할 경우**

별도 준비 이동 실행기는 종료하고 토크 유지 확인을 마친 상태에서 사용한다. 검증한 시작 자세 및 경로에서만 사용한다. 준비 이동도 30초에 포함된다. 도착 후 새로 촬영한 큐브 관측을 0.30초 안에 받아야 한다.

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --configured-ready --prepare-first --real --record "records/policy_real_$(date +%Y%m%d_%H%M%S)"
```

### P2 · 한 회차 시작

P3에 새 `monitor`가 뜨고 관절·FK·큐브가 업데이트되는 것을 확인한다. 아래 요청부터 목표가 발행될 수 있다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

`success: true`는 시작 승인이다. P3에서 `started`의 모델과 단계, `APPROACH → ALIGN_DESCEND → CLOSE → LIFT → TRANSPORT → LOWER_RELEASE → RETREAT → HOLD` 순서, 마지막 `finished`의 `success`와 `reason`을 확인한다. 실제 해제와 큐브 위치도 확인한다. PC의 `records/policy_real_날짜_시간/control.jsonl`에 로그가 남는다.

## 6. 중단과 토크 해제

**P2** — 준비·정책 실행기가 동작 중이면 다음 명령으로 새 목표 발행을 중지한다. 이미 받은 목표는 드라이버의 명령 제한 시간까지 유효할 수 있고 토크는 유지된다. 이 서비스는 물리적 비상정지를 대신하지 못한다. 위험한 움직임 또는 통신 불능 시 현장 비상정지 절차를 우선한다.

```bash
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

**P1** — 실행기를 Ctrl+C로 종료한다. P1이 이미 종료됐다면 정지 서비스가 없으므로 응답을 기다리지 않는다.

**J6** — 팔이 내려오지 않게 지지하고 토크를 해제한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

J1에 `Servo torque disabled`가 표시되는지 확인한다. 해제 여부가 불명확하면 팔 지지를 유지한다. 확인 후 나머지 노드를 Ctrl+C로 종료한다.

## 7. 시작이 안 될 때

| 로그 또는 증상 | 확인할 항목 |
|---|---|
| 패키지 검색 또는 실행 파일 오류 | 1-2절의 빌드와 설치 경로, 해당 터미널의 `source` 순서, 두 장비 커밋을 확인한다. |
| `publishers=0` 또는 `no subscriber` | 해당 노드가 실행 중인지, 양쪽의 ROS 도메인과 네트워크가 같은지 확인한다. |
| `publishers=2` 또는 `expected 0` | 다른 드라이버, 제어기, 조이스틱 등이 같은 토픽을 사용하고 있다. 중복 발행기를 확인한다. |
| `empty open gripper required` | 빈 그리퍼가 현재 설정의 0.58 rad 이상인지 확인한다. 12월 12일의 0.618194 rad는 통과한다. |
| `outside ready pose` | P1 측정값과 지정한 준비 자세 파일을 비교한다. 4절의 준비 이동 완료 여부를 확인한다. |
| `hold mismatch` 또는 `hold ... expired` | 실제 위치가 목표에서 3틱 넘게 달라졌거나 100 ms 내 검증을 끝내지 못했다. J1 로그에서 해제 여부를 확인한다. |
| `cube_stream_timeout` | PC가 0.30초 동안 새 카메라 메시지를 받지 못했다. J4·J5와 네트워크를 확인한다. |
| `stale cube capture` 또는 `missing or stale cube` | 촬영부터 경과 시간이 길거나 유효 좌표가 없다. P3의 `cube_rx_age_s`와 `samples.cube.age_s`를 비교한다. |
| `camera_timeout`, `stale_after_inference`, `processing_error` | 카메라와 GPU 추론 상태를 확인한다. 이 오류에는 가림 유예가 없다. |
| `missing fresh cube after ready` | 준비 도착 후 새 유효 영상이 없었다. 큐브가 가려졌는지 확인한다. |
| `stale joints`, `stale fk` | 0.20초 안에 관절과 같은 시각으로 짝지은 FK를 받지 못했다. |
| `ready waypoint timeout` | 1초 내에 경유점에 도달하지 못했다. control.jsonl의 ready_tracking, ik_target과 드라이버의 STS hold 기록에서 지령과 실측을 비교한다. [G15 실측 사례](../records/g15_elbow_20261216.md) |
| `IK feedback timeout` | J3에서 0.30초 이내에 IK 응답을 받지 못했다. |
| `policy config mismatch` | 모델과 옆의 `config_resolved.yaml`, `config.yaml`의 모델 경로별 제어 설정 조합을 확인한다. |

PC는 단조 시계로 수신 간격을 재고 같은 Jetson에서 나온 촬영 시각과 FK 시각을 비교한다. 20 ms 검사 타이머는 제어·발행 타이머와 같은 ROS 실행기를 쓴다. 실행기 전체가 멈추면 검사도 지연된다. 새 `no_target` 또는 `unreliable_face` 영상이 계속 들어올 때만 마지막 좌표를 최대 2.80초까지 사용하며 가려진 시간은 성공 유지 판정에서 제외한다.

## 선택 점검 · 모터 목표를 보내지 않는 미리보기

준비 경로의 중간 목표를 자세히 확인하려면 3절의 P1 점검 후 토크를 요청하기 전에 실행한다. 준비 자세만 점검할 때는 카메라가 없어도 된다. 실행기는 한 번에 하나만 사용한다.

```bash
python3 -m robot.control --mode ready --config config.yaml "${READY_ARGS[@]}" --dry-run
```

P2에서 `ros2 service call /g15/ready/start std_srvs/srv/Trigger '{}'`를 한 번 실행한다. P3에서 `ready_preview_complete`를 확인하고 P1을 Ctrl+C로 종료한다. 실제 도착으로 판정되지 않는다.

4절에서 실제 준비 자세에 도착하고 준비 실행기를 종료한 뒤 현재 측정값을 사용해 정책의 첫 목표를 확인하려면 아래를 P1에서 실행한다.

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${READY_ARGS[@]}" --dry-run
```

P2에서 `ros2 service call /g15/start std_srvs/srv/Trigger '{}'`를 한 번 실행한다. P3의 `planned`를 확인하고 P1을 Ctrl+C로 종료한다. 팔이 정지해 있어 전체 동작을 재생할 수는 없다. 실제 실행은 5절에서 별도로 요청한다.

[가상 검증 결과](../records/g15_hold_ready.md)와 ROS 2 Humble의 [토픽 확인](https://github.com/ros2/ros2cli/blob/humble/ros2topic/ros2topic/verb/echo.py), [발행](https://github.com/ros2/ros2cli/blob/humble/ros2topic/ros2topic/verb/pub.py), [서비스 호출](https://github.com/ros2/ros2cli/blob/humble/ros2service/ros2service/verb/call.py), [노드와 타이머](https://github.com/ros2/rclpy/blob/humble/rclpy/rclpy/node.py)를 참고할 수 있다.
