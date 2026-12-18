# G15 grasp_place_sac 실물 실행: 터미널별 시작 명령

브랜치는 `codex/arm-rl-retrain`(a51ed29 이후)이고, 모델은 `policies/grasp_place_sac/policy_final.zip`입니다.
자세한 설명과 점검 조건은 [G15 실물 로봇팔 실행 순서](g15_run.md)에 있습니다. 이 문서에는 **터미널을 새로 열 때 입력할 명령**만 모았습니다.

- 경로는 12/18 실물 작업 폴더인 `~/term_project_wen-retrain`을 기준으로 썼습니다. 폴더가 다르면 맨 앞 `cd` 경로만 바꾸세요.
- 모든 터미널은 같은 도메인(`ROS_DOMAIN_ID=15`)을 씁니다. 다른 세션이 띄운 노드가 이미 있으면 같은 노드를 또 띄우지 마세요.
- **비상정지 수단을 준비하세요.** 드라이버를 켜고 끌 때, 그리고 토크를 끌 때 팔이 처질 수 있으니 손으로 받치세요.

## 0. 코드 받기 (처음 또는 업데이트 때 한 번)

```bash
cd ~/term_project_wen-retrain &&
git fetch origin codex/arm-rl-retrain &&
git switch codex/arm-rl-retrain &&
git pull --ff-only &&
git log -1 --oneline
```

코드를 새로 받았다면 Jetson에서 [1-2절 빌드](g15_run.md#1-2-jetson-빌드-터미널)를 한 번 다시 실행하세요.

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

토크는 아래 3절의 사전 점검을 통과한 **뒤에** 켭니다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

## 2. PC 터미널 (P1~P3)

### P1 · 정책 실행기

```bash
cd ~/term_project_wen-retrain &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
{ if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source ~/term_project_wen/.venv/bin/activate; fi; } &&
MODEL=policies/grasp_place_sac/policy_final.zip &&
test -s "$MODEL" && test -s "$(dirname "$MODEL")/config_resolved.yaml" && echo "정책 확인 $MODEL"
```

### P2 · 시작·중지 요청

```bash
cd ~/term_project_wen-retrain &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
timeout 10s ros2 topic echo /g15/cube_observation --once
```

### P3 · 실행 상태 보기

```bash
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic echo /g15/status std_msgs/msg/String
```

## 3. 한 회차 실행 순서

1. **P1 · 사전 점검 (팔이 움직이지 않음)**
   ```bash
   python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" --check-start
   ```
   `G15 사전 점검 통과`가 나와야 다음 단계로 넘어가세요. 집게가 닫혀 있고 비어 있다면 끝에 `--open-empty-gripper`를 붙이세요.
2. **J6 · 토크 켜기** (위 J6의 `data: true` 명령). J1에 `Servo torque enabled`가 나오는지 확인하세요.
3. **P1 · 실행기 대기**
   ```bash
   python3 -m robot.control --mode policy --config config.yaml --model "$MODEL" \
     --real --record "runs/g15_grasp_place_$(date +%Y%m%d_%H%M%S)"
   ```
   기본 동작은 `--from-current`예요. 지금 손목 위치에서 집게 기울기(0.56 rad)와 접근 높이(6 cm)만 맞추고 정책을 시작합니다.
4. **P2 · 시작**
   ```bash
   ros2 service call /g15/start std_srvs/srv/Trigger '{}'
   ```
   P3에서 `policy_started`(준비 시간 `ready_s`)부터 `APPROACH → … → HOLD`, 마지막 `finished`의 `success`를 확인하세요. 30초는 `policy_started`부터 잽니다.
5. 회차가 끝나면 **P1을 Ctrl+C로 종료**하세요. 다음 회차는 1번 또는 3번부터 다시 하면 됩니다.

### 시작 자세 옵션

| 옵션 | 동작 |
|---|---|
| (없음) = `--from-current` | 현재 손목 위치에서 기울기와 높이만 맞춘 뒤 시작 (기본) |
| `--start-here` | 맞추는 이동 없이 바로 시작. 기울기가 0.56±0.1 rad, 손목 높이가 6±2 cm를 벗어나면 움직이지 않고 거부 |
| `--configured-ready --prepare-first` | 설정된 준비 자세로 이동한 뒤 시작 (예전 방식) |

`--start-here`는 1번 사전 점검에도 똑같이 붙여서 확인하세요. 이 옵션은 집게가 이미 열려 있어야 합니다.

## 4. 중단과 토크 해제

```bash
# P2 · 회차 중지
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

```bash
# J6 · 토크 끄기 (팔을 받친 상태에서)
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```
