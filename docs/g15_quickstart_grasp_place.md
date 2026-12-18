# G15 실물 실행 · grasp_place_sac

[모델](../policies/grasp_place_sac/policy_final.zip)과 [정책 설정](../policies/grasp_place_sac/config_resolved.yaml)은 `codex/arm-rl-retrain` 브랜치에 있습니다. Jetson과 Ubuntu PC의 **새 Bash 터미널**에서 실행하세요. 두 장비 모두 `~/term_project_wen-retrain`을 기준으로 합니다.

- **시작 전에 집게가 비었는지 눈으로 확인하세요.** 기본 설정에서는 물체를 잡고 있어도 시작 요청 시 집게가 열려 물체가 떨어질 수 있습니다.
- 작업 반경을 비우고 물리적 비상정지 수단을 준비하세요. 드라이버를 켜거나 끌 때와 토크를 해제할 때는 팔이 떨어지지 않게 지지하세요. **`/g15/stop`은 즉시 정지나 토크 해제를 보장하지 않습니다.**
- 두 장비를 같은 네트워크와 ROS 도메인 15에 연결하세요. 이전 실행기와 다른 제어 노드는 종료하고 같은 노드를 중복 실행하지 마세요.
- 처음 준비할 때는 0절부터, 빌드가 끝난 장비는 1절부터 진행하세요. 첫 회차가 끝나면 [5절의 다음 회차 준비와 실행](#5-다음-회차-준비와-실행)을 따르세요.

## 0. 설치와 업데이트

### Jetson과 PC에서 각각 코드 준비

폴더가 없을 때만 새로 받으세요.

```bash
git clone --branch codex/arm-rl-retrain --single-branch \
  https://github.com/03leedo/rl-cube-manipulation.git ~/term_project_wen-retrain
```

기존 폴더에서는 현장 보정값과 수정 사항을 먼저 확인하고 보관하세요. 두 장비에서 아래 커밋이 같은지 확인하세요.

```bash
cd ~/term_project_wen-retrain &&
git status --short --branch &&
git fetch origin refs/heads/codex/arm-rl-retrain:refs/remotes/origin/codex/arm-rl-retrain &&
git switch codex/arm-rl-retrain &&
git merge --ff-only origin/codex/arm-rl-retrain &&
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/codex/arm-rl-retrain)" &&
git log -1 --oneline
```

### Jetson 빌드와 장치 확인

코드를 새로 받거나 업데이트한 뒤 카메라 가상환경을 켜지 않은 터미널에서 실행하세요. 모터 포트는 [joints.yaml](../ros2_ws/src/week06_ee_control/config/joints.yaml)의 `device`를 사용합니다.

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
python3 -c 'import rclpy, scservo_sdk, vassar_feetech_servo_sdk, numpy, yaml' &&
joints=ros2_ws/src/week06_ee_control/config/joints.yaml &&
port=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["device"])' "$joints") &&
ls -l "$port" && test -r "$port" && test -w "$port" &&
(cd ros2_ws && colcon build --base-paths src --packages-select week06_ee_control) &&
(cd vision && source ~/week7/.venv/bin/activate &&
 colcon build --base-paths week07_vision_control --packages-select week07_vision_control) &&
source ros2_ws/install/setup.bash &&
share=$(ros2 pkg prefix --share week06_ee_control) &&
echo "$share" && cmp "$joints" "$share/config/joints.yaml" &&
ros2 pkg executables week06_ee_control
```

설치 경로가 이 저장소의 `ros2_ws/install` 아래이고 `arm_driver`, `fk_solver`, `ik_solver`가 보여야 합니다. 이어서 같은 터미널에서 비전 환경을 검사하세요.

```bash
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
python3 - <<'PY'
import cv2, rclpy, torch, torchvision, ultralytics
from cv_bridge import CvBridge
from perception.calibration import load_calibration
from week07_vision_control.vision_common import load_config, load_model
assert torch.cuda.is_available()
torchvision.ops.nms(torch.zeros((1, 4), device="cuda"), torch.ones(1, device="cuda"), 0.5)
load_calibration("calibration.yaml")
cfg = load_config("vision/week07_vision_control/config/vision.yaml")
load_model("vision/week07_vision_control/models/vision_pose_best.pt", cfg)
assert "purple_cube" in cfg.names.values()
print("비전 설정 확인 완료", cfg.names)
PY
```

저장소의 `calibration.yaml`은 12월 12일 배치 기준입니다. 카메라·작업대 위치가 달라졌다면 [보정 절차](../practice.md#3-큐브-한-개의-좌표를-pc까지-보내기)를 따라 보정하고 J5에 해당 파일을 지정하세요.

### PC 가상환경

현재 폴더와 `~/term_project_wen`에 사용 가능한 정책 가상환경이 모두 없을 때만 실행하세요.

```bash
cd ~/term_project_wen-retrain &&
source /opt/ros/humble/setup.bash &&
python3.10 -m venv --system-site-packages .venv &&
source .venv/bin/activate &&
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu &&
python3 -m pip install -r requirements.txt
```

## 1. Jetson 터미널 (J1~J6)

### J1 · 드라이버 (팔을 받친 상태에서)

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control arm_driver
```

`Servo torque disabled on startup`과 6축 `STS` 로그가 나오는지 확인하세요.

### J2 · 순기구학(FK)

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control fk_solver
```

### J3 · 역기구학(IK)

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control ik_solver
```

### J4 · 카메라

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

### J5 · 큐브 인식

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

### J6 · 토크 켜기·끄기

```bash
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic info /safety/torque_enable
```

발행자가 0개이고 드라이버 구독자가 1개인지 확인하세요. 토크는 3절의 점검을 통과한 후에만 켭니다.

## 2. PC 터미널 (P1~P3)

PC 없이 Jetson에서 P1~P3를 실행할 때는 아래 블록의 `source /opt/ros/humble/setup.bash`를 `source ~/ros2_base/install/setup.bash`로 바꾸세요. Jetson에는 `/opt/ros/humble`과 정책용 `.venv`가 없습니다. P1은 다음 명령으로 환경을 준비하세요. 12월 18일 실물 회차는 이 구성으로 실행했습니다.

```bash
# Jetson에서 P1을 실행할 때
cd ~/term_project_wen-retrain &&
source ~/ros2_base/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -c 'import sys, rclpy, torch, stable_baselines3, mujoco, yaml; from std_srvs.srv import Trigger; print(sys.executable)' &&
MODEL=policies/grasp_place_sac/policy_final.zip &&
OPTIONS=() &&
test -s "$MODEL" && test -s "$(dirname "$MODEL")/config_resolved.yaml" && echo "정책 확인 $MODEL"
```

### P1 · 정책 실행기

```bash
cd ~/term_project_wen-retrain &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
{ if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source ~/term_project_wen/.venv/bin/activate; fi; } &&
python3 -c 'import sys, rclpy, torch, stable_baselines3, mujoco, yaml; from std_srvs.srv import Trigger; print(sys.executable)' &&
MODEL=policies/grasp_place_sac/policy_final.zip &&
OPTIONS=() &&
test -s "$MODEL" && test -s "$(dirname "$MODEL")/config_resolved.yaml" && echo "정책 확인 $MODEL"
```

### P2 · 시작·중지 요청

```bash
cd ~/term_project_wen-retrain &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
timeout 10s ros2 topic echo /joint_states --once &&
timeout 10s ros2 topic echo /ee_pose --once &&
timeout 10s ros2 topic echo /g15/cube_observation --once --full-length
```

관절 6개, `base_link` 기준 손목 위치와 `valid: true`인 보라색 큐브의 좌표를 확인하세요. 큐브를 옮겼을 때 XY 변화가 실측과 맞아야 합니다.

### P3 · 실행 상태 보기

```bash
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic echo /g15/status std_msgs/msg/String --full-length
```

## 3. 한 회차 실행 순서

### 3-1. P1 · 토크를 켜기 전 사전 점검

기본 옵션은 `OPTIONS=()`입니다. 아래 점검과 실행은 **같은 P1 터미널**에서 진행하세요. 다른 옵션을 쓸 때는 이 단계 전에 배열을 바꾸고 점검을 다시 하세요.

| P1 설정 | 동작 |
|---|---|
| `OPTIONS=()` | 파지 각도에서도 먼저 집게를 엽니다. 실측 개방을 확인한 뒤 현재 자세에서 준비 이동을 시작합니다. |
| `OPTIONS=(--no-open-empty-gripper)` | 집게가 이미 열린 경우만 준비 이동을 허용합니다. |
| `OPTIONS=(--start-here)` | 준비 이동과 자동 개방을 건너뜁니다. 열린 집게, 기울기 0.56±0.10 rad, 손목 높이 6±2 cm가 필요합니다. |

```bash
CHECK="runs/g15_check_$(date +%Y%m%d_%H%M%S)" &&
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${OPTIONS[@]}" --check-start --record "$CHECK" &&
cat "$CHECK/control.jsonl"
```

이 명령은 모터 목표나 토크를 발행하지 않습니다. **`G15 사전 점검 통과`가 없거나 아래 조건을 확인할 수 없으면 진행하지 마세요.**

- 점검은 최대 10초 동안 진행합니다. 최근 2초간 수신한 큐브 프레임 중 80% 이상이 유효하고 마지막 프레임도 유효해야 합니다. 결과의 `cube_valid_frames`와 `cube_total_frames`에서 유효 프레임 수와 전체 수를 확인하세요.
- `no_target`과 `unreliable_face`는 일시적으로 허용합니다. 마지막 유효 좌표의 유효 시간과 카메라 수신 제한은 각각 0.30초입니다. 시간이 지나거나 다른 입력 오류가 발생하면 점검 구간을 새로 시작합니다. 준비 이동 후에는 새 큐브 관측이 필요합니다.
- `policy_phases`에 `APPROACH`, `ALIGN_DESCEND`, `TRANSPORT`, `LOWER_RELEASE`가 모두 있어야 합니다.
- `gripper_rad`는 시작 전 실측값이고 `ready_gripper_rad`는 준비 이동 시 사용할 개방각입니다. 기본 실행에서 0.58 rad 미만이면 파지 범위(0.23~0.36 rad)에서도 팔 5축의 목표를 유지하며 집게를 0.63 rad까지 단계적으로 엽니다. 이미 0.58 rad 이상이면 준비 중 그 각도를 유지합니다.
- 기본 실행에서는 P2의 현재 손목 위치와 `from_current_goal.frame_xyz`(준비 목표), `first_wrist_xyz_m`(첫 정책 목표)를 비교하세요. 좌표 단위는 m입니다. 기본 `--from-current`는 기울기와 높이를 맞출 때 IK 결과에 따라 XY도 바꿉니다. 12월 16일 기록 자세를 재현했을 때 수평 이동량은 약 9.3 cm였습니다. 전체 경로의 간섭 여부는 현장에서 확인해야 합니다.
- 시작 요청 시 실측 자세로 다시 계획합니다. 점검 후 팔이나 큐브가 움직였다면 다시 점검하세요.

### 3-2. J6 · 토크 켜기

작업 반경을 비우고 팔이 안전하게 지지된 상태에서 한 번만 요청하세요.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

J1에서 `Servo torque enabled; current pose is the initial hold target` 로그와 실제 자세 유지를 확인하세요. 토크를 켜는 것만으로는 집게가 열리지 않습니다.

### 3-3. P1 · 실행기 대기

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${OPTIONS[@]}" --real --record "runs/g15_grasp_place_$(date +%Y%m%d_%H%M%S)"
```

P3의 `monitor`에서 최신 관절·FK·큐브 관측을 다시 확인하세요. 준비 이동은 큐브 관측 없이도 시작될 수 있습니다.

### 3-4. P2 · 한 회차 시작

**빈 집게와 작업 반경을 마지막으로 확인하세요.** 시작 요청부터 집게와 팔이 움직일 수 있습니다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

- 응답의 `success: true`는 시작 요청을 수락했다는 뜻입니다. 실패하면 메시지를 확인하고 P1을 종료한 뒤 4절의 토크 해제 절차를 거치세요. 원인을 해결한 후 3-1부터 다시 진행하세요.
- 기본 실행은 P3의 `ready_plan` → `ready_reached` → `policy_started` 순서입니다. 정책 제한 시간 30초는 `policy_started`부터 셉니다. `--start-here`는 `started`부터 바로 정책을 실행합니다.
- 카메라 수신이 끊기면 0.30초 제한이 적용됩니다. 영상은 들어오지만 `no_target` 또는 `unreliable_face`가 계속되면 최대 30초간 이전 좌표로 진행할 수 있습니다. 큐브를 놓치거나 위치가 어긋나면 계속 진행하지 마세요.
- P3에서 `finished`의 `success`와 `reason`, 현장에서 큐브가 놓인 위치를 확인하세요. **다음 회차를 진행하면 [5절](#5-다음-회차-준비와-실행)**, 실습을 마치거나 도중에 중단하면 4절을 따르세요.

## 4. 중단과 토크 해제

회차 도중 중단하려면 P1이 실행 중일 때 P2에서 아래 서비스를 호출하세요. 새 목표 발행이 멈춰도 드라이버는 마지막 목표를 최대 300 ms 동안 계속 추종할 수 있으며 토크는 유지됩니다. 비상 상황에서는 물리적 비상정지 수단을 사용하세요.

```bash
# P2 · 회차 중지
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

이미 `finished`가 나왔다면 중지 요청은 생략하세요. 팔이 멈췄는지 확인하고 P1에서 `Ctrl+C`로 실행기를 종료하세요. 팔이 떨어지지 않도록 지지한 뒤 J6에서 토크를 끄세요.

```bash
# J6 · 토크 끄기 (팔을 받친 상태에서)
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

J1에서 `Servo torque disabled`를 확인할 때까지 팔의 지지를 유지하세요. 실습을 마치면 나머지 노드를 종료하세요.

## 5. 다음 회차 준비와 실행

**J1~J5와 P3은 계속 실행하세요.** J6·P1·P2도 기존 터미널을 그대로 사용합니다. P1은 실행기만 종료해야 `MODEL`과 `OPTIONS`가 유지됩니다. 터미널을 새로 열었다면 1~2절에서 해당 터미널의 환경을 다시 설정하세요.

### 5-1. P3 → P1 → J6 · 이전 회차 종료

1. P3에서 `finished`와 종료 사유를 확인하고 실제로 팔이 멈췄는지 확인하세요. 이미 끝난 회차에는 `/g15/stop`을 다시 보낼 필요가 없습니다.
2. P1에서 `Ctrl+C`를 눌러 실행기를 종료하세요. **이때도 토크는 켜져 있습니다.**
3. 팔이 떨어지지 않게 지지한 상태에서 J6에 아래 명령을 입력하세요.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

### 5-2. 시작 자세와 큐브 배치 복원

**J1에 이번 요청의 `Servo torque disabled`가 출력된 뒤에만** 팔을 지지하면서 수동으로 시작 자세를 잡으세요. 집게를 비우고 큐브를 다음 회차의 지정 위치에 놓으세요. 팔과 집게가 큐브에 닿지 않아야 합니다. 기본 옵션에서는 시작 요청 시 집게가 자동으로 열립니다.

텀프로젝트 안내서 1.4절은 회차 사이에 초기 배치를 복원할 수 있도록 합니다. 평가 중에는 정책과 파라미터를 그대로 유지하세요. 회차 도중 사람이 개입하거나 정책을 재시작하면 해당 회차는 0점입니다.

### 5-3. P1 · 새 배치에서 사전 점검

`/g15/start`는 사전 점검을 실행하지 않습니다. **토크를 끈 상태에서** 매 회차 아래 명령을 다시 실행하세요.

```bash
CHECK="runs/g15_check_$(date +%Y%m%d_%H%M%S)" &&
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${OPTIONS[@]}" --check-start --record "$CHECK" &&
cat "$CHECK/control.jsonl"
```

`G15 사전 점검 통과`와 3-1절의 조건을 확인하세요. 준비 목표와 첫 정책 목표까지의 이동 경로에 간섭이 있거나 점검을 통과하지 못하면 토크를 켜지 마세요. 팔이나 큐브를 옮겼다면 다시 점검하세요.

### 5-4. J6 · 토크 켜기

작업 반경을 비우고 팔이 안전하게 지지된 상태에서 한 번만 요청하세요.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

J1에서 `Servo torque enabled; current pose is the initial hold target`이 출력되고 팔이 현재 자세를 유지하는지 확인하세요.

### 5-5. P1 · 새 기록 폴더로 실행기 대기

```bash
python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
  "${OPTIONS[@]}" --real --record "runs/g15_grasp_place_$(date +%Y%m%d_%H%M%S)"
```

P3의 `monitor`에서 최신 관절·손목 위치와 새 배치의 큐브 좌표를 확인하세요.

### 5-6. P2 · 다음 회차 시작

집게가 비어 있고 작업 반경에 사람이 없는지 확인한 후 시작 신호에 맞춰 한 번만 실행하세요.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

시작 요청이 거부되면 3-4절의 실패 절차를 따르세요. 회차가 끝나면 5-1부터 반복하고, 마지막 회차가 끝나면 4절에 따라 종료하세요.
