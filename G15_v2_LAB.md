# 15조 실습실용 실행 순서 · P1~P5 v2

**Jetson은 팔과 카메라를 담당하고, 실습 PC는 모델을 실행하고 결과를 저장한다.** 아래의 PC-A, PC-B, PC-C는 실습 PC의 서로 다른 터미널이다. P1~P5는 모델 번호다. 이 문서의 명령은 한 블록씩 확인하며 실행한다. 자동으로 연속 실행하지 않는다.

## 1. 두 장비에 v2 준비

[12/18 실물 분석과 비교 순서](P5_FIELD.md)를 먼저 읽는다. 이전 v2 사본과 기록을 보존한다. 아래 명령은 두 장비로 나눈 예시다. 12/18처럼 Jetson 한 대에서 전부 실행한다면 PC-A/B/C도 Jetson의 별도 터미널에서 연다. 실제 설치된 ROS와 정책용 가상환경 경로를 사용하고, 다른 장비에서 동시에 실행기를 켜지 않는다. 현장 보정 파일은 따로 보관한 뒤 현재 배치와 대조한다. 다른 정책 실행기와 조이스틱을 종료하고 6절 중단 절차와 현장 비상정지 수단을 먼저 확인한다. 수정본의 실물 구동은 아직 검증되지 않았다.

### 1-1. 수정본 준비

처음 받는 경우에만 각 장비의 홈에 `G15_P5_field_1218.zip`을 복사한 뒤 아래처럼 빈 경로에 푼다. 이미 이 수정본을 받은 경우 프로젝트 폴더에서 파일 확인부터 진행한다. 기존 v2 사본과 섞지 않는다.

```bash
mkdir ~/g15-field && unzip ~/G15_P5_field_1218.zip -d ~/g15-field
```

```bash
cd ~/g15-field/g15 && ls config.yaml P5_FIELD.md runs/five_v2/P{1..5}/policy.zip runs/field_1218/P5/policy.zip
```

Jetson에 같은 버전의 노드가 이미 실행 중이면 중복 실행하지 말고 3절에서 수신을 확인한다. 노드가 꺼져 있고 현재 소스로 빌드를 마쳤다면 2절부터 진행한다.

### 1-2. Jetson 빌드 터미널

소스를 새로 받거나 변경한 뒤 한 번씩 실행한다. 카메라용 가상환경을 켜지 않은 새 터미널에서 시작한다.

```bash
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
command -v ros2 && command -v colcon &&
python3 -c 'import rclpy, scservo_sdk, vassar_feetech_servo_sdk, yaml, numpy; from importlib.metadata import version; print("servo SDK", version("vassar-feetech-servo-sdk"))' &&
device=$(python3 -c 'import yaml; print(yaml.safe_load(open("ros2_ws/src/week06_ee_control/config/joints.yaml"))["device"])') &&
echo "$device" && test -r "$device" && test -w "$device" && echo '모터 포트 접근 가능'
```

SDK 시험 버전은 1.5.0이다. 포트 접근 메시지가 나오지 않으면 `joints.yaml`의 장치 경로와 권한을 확인한다. 같은 포트를 쓰는 다른 드라이버나 단독 시험은 종료한다. 아래 빌드가 모두 성공해야 한다.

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

출력 경로가 `~/g15-field/g15/ros2_ws/install` 아래이며 `arm_driver`, `fk_solver`, `ik_solver`가 모두 표시되는지 확인한다. 이어서 같은 빌드 터미널에서 비전 환경을 확인한다.

```bash
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
python3 -c 'import cv2, rclpy, torch, torchvision, ultralytics; from cv_bridge import CvBridge; from perception.calibration import load_calibration; from week07_vision_control.vision_common import load_config, load_model; assert torch.cuda.is_available(); torchvision.ops.nms(torch.zeros((1,4),device="cuda"),torch.ones(1,device="cuda"),0.5); load_calibration("calibration.yaml"); c=load_config("vision/week07_vision_control/config/vision.yaml"); load_model("vision/week07_vision_control/models/vision_pose_best.pt",c); print("비전 설정 확인 완료", c.names)'
```

`purple_cube`가 포함되어야 한다. 저장소의 보정 파일은 12월 12일 장비 배치용이다. 검사는 형식만 확인한다. 현장 배치가 달라졌다면 [practice.md](practice.md) 3절을 `~/g15-field/g15` 경로에 맞춰 진행하고 J5에 실제 보정 파일을 지정한다. 설치가 필요한 경우 같은 문서의 1.4절을 참고한다. 카메라 모델을 다시 학습할 필요는 없다. 이 터미널은 닫아도 된다.


## 2. Jetson 노드 시작

위에서 빌드한 터미널과 별도로 다음 J1~J6을 순서대로 연다. 각 블록에 필요한 환경 설정을 넣었다. `source` 또는 `cd`가 실패하면 해당 터미널에서 원인을 먼저 해결한다.

### J1 · 드라이버

팔을 지지한 상태에서 실행한다. [Vassar SDK의 연결 함수](https://github.com/vassar-robotics/feetech-servo-sdk/blob/main/vassar_feetech_servo_sdk/controller.py#L125-L145)는 Phase가 0이 아닌 서보에 0 설정을 시도한다. 이 절차는 기존 G15 장비처럼 6축 모두 Phase가 이미 0인 구성을 전제로 한다.

```bash
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control arm_driver
```

`Servo torque disabled on startup`과 6축 `STS` 로그를 확인한다. 위치 읽기 오류, 설정 변경, 토크 해제 확인 실패가 있으면 중지한다. 이 시점에는 토크를 요청하지 않는다.

### J2 · 순기구학

```bash
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control fk_solver
```

### J3 · 역기구학

```bash
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
source ros2_ws/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 run week06_ee_control ik_solver
```

### J4 · 카메라

```bash
cd ~/g15-field/g15 &&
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
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
source vision/install/setup.bash &&
source ~/week7/.venv/bin/activate &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

큐브가 그리퍼에 가려지지 않도록 놓는다. 첫 추론이 끝나고 실제 위치와 맞는 새 관측이 연속으로 수신된 뒤 점검한다.

### J6 · 토크 요청용 터미널 준비

```bash
cd ~/g15-field/g15 &&
source ~/ros2_base/install/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic info /safety/torque_enable
```

구독자 1개와 발행자 0개를 확인한다. 이 터미널은 4절과 6절에서 다시 사용한다.


## 3. 실습 PC · 터미널 3개

큐브를 D 배치에 둔다. 기준은 `base_link`이며 중심 X 280 mm, Y +40 mm, yaw 0°이다. 기존 카메라 보정과 오늘의 좌표가 맞아야 한다.

### PC-A · 모델과 계획

수업용 가상환경이 다른 위치에 있다면 해당 경로로 바꾼다. 새 실험 계획은 한 번만 만든다. PC-A는 닫지 않는다.

```bash
cd ~/g15-field/g15
source /opt/ros/humble/setup.bash
source ~/term_project_wen/.venv/bin/activate
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -c 'import rclpy, mujoco, torch, stable_baselines3'
bash single_lab.sh check
```

오류가 없으면 아래를 실행한다. 같은 폴더의 기록은 덮어쓰지 않는다. 이미 계획을 만든 경우 변수만 다시 설정하고 `plan`은 생략한다.

```bash
LAB=records/lab_field_v2
READY=records/ready_field.yaml
MODELS=runs/five_v2
python3 scripts/lab_five.py plan "$LAB" --models "$MODELS" --policies P3 P2 P1 P4 P5 --placements D
```

### PC-B · 관측 확인과 시작·중지 서비스

```bash
cd ~/g15-field/g15 &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
timeout 10s ros2 topic echo /joint_states --once &&
timeout 10s ros2 topic echo /ee_pose --once &&
timeout 10s ros2 topic echo /g15/cube_observation --once
```

6개 관절, `base_link` 손목 좌표, `"valid": true`인 큐브 좌표를 순서대로 확인한다. X와 Y는 m 단위다. 큐브를 옮겼을 때 방향과 이동량이 실제와 맞는지 마지막 명령을 반복해 확인한다. 출력이 없으면 J1~J5 로그와 양쪽 네트워크·ROS 도메인을 확인한다. PC-B는 서비스 호출용으로 남겨 둔다.

### PC-C · 실행 상태 관찰

```bash
cd ~/g15-field/g15 &&
source /opt/ros/humble/setup.bash &&
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp &&
ros2 topic echo /g15/status std_msgs/msg/String
```

PC-A의 실행기가 상태를 발행하기 전에는 출력이 없을 수 있다. 짧은 점검 결과는 PC-A에서도 확인할 수 있다.


### PC-A · 오늘의 자세 측정과 첫 목표 확인

팔이 지지되고 검증된 준비 자세에서 정지한 상태로 빈 집게가 열려 있어야 한다. 기본 접힌 자세는 기울기가 맞지 않는다. 현장에서 측정한 값을 사용한다. 이 과정은 팔을 움직이지 않는다. 기울기 기준은 0.56 rad이다. 기존 파일이 있다면 새 경로로 측정한다.

```bash
python3 -m robot.ready_pose --config config.yaml --seconds 2 --output "$READY"
python3 scripts/five_first_step.py --models "$MODELS" --ready-pose "$READY" --placements D
```

5개 모델의 D 배치 첫 목표 계산을 확인한다. 여기서 확인한 P5는 기존 v2다. 수정 P5는 [별도 계획](P5_FIELD.md)으로만 비교한다. 거부되면 준비 자세와 보정을 확인한다. 한도를 늘리거나 이전 목표 각도를 복사하지 않는다. 통과해도 전체 경로나 파지가 검증되는 것은 아니다.

## 4. 매 회차 무구동 확인 후 실물 시험

### PC-A · 모델 선택

```bash
TRIAL=D-P3-r01
python3 scripts/lab_five.py next "$LAB" --models "$MODELS" --ready-pose "$READY" --trial "$TRIAL"
```

위 명령은 두 줄을 **표시만** 한다. 출력에서 `--single-policy`와 `runs/five_v2/P3/policy.zip`을 확인한다. 첫 줄 `--check-start`를 복사해 실행한다. `G15 사전 점검 통과`가 나오면 두 번째 줄 `--dry-run`을 실행한다. 오류가 나면 여기서 멈춘다.

### PC-B · 무구동 시작과 종료

PC-C에 최신 관절·FK·큐브 관측이 보이고 **무구동 실행기 하나만** 대기할 때 아래 시작 요청을 보낸다. 실물 실행기가 대기하면 같은 요청으로 팔이 움직인다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

PC-C에서 예측한 첫 이동 방향과 5개 행동, 집게 명령과 오류 여부를 확인한다. 무구동 중에는 팔이 정책을 따라 움직이지 않으므로 성공 여부를 판정하지 않는다. 정지 요청 후 PC-A의 실행기를 Ctrl+C로 종료한다.

```bash
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

### PC-A · 실물용 명령 표시

```bash
python3 scripts/lab_five.py next "$LAB" --models "$MODELS" --ready-pose "$READY" --trial "$TRIAL" --real
```

출력 중 첫 줄의 사전 점검을 다시 통과한 뒤에만 현장 담당자와 준비 자세, 작업 공간과 중단 수단을 확인한다. 아직 실물 실행기는 시작하지 않는다.

### J6 · 현재 자세 유지

팔을 지지하고 작업 반경을 비운 뒤 한 번만 실행한다. PC의 다른 제어기나 이전 목표가 발행되고 있지 않아야 한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
```

**J1**에서 `Servo torque enabled; current pose is the initial hold target`을 확인하고 팔이 현재 자세를 유지하는지 확인한다. J6의 발행 성공만으로 토크 활성화 여부를 알 수 없다. 예상하지 못한 움직임이나 오류가 있으면 중단한다. 토크 요청만으로 준비 이동이 시작되지는 않는다.


### PC-A · 실물 실행기 대기

실제로 기록한 준비 자세와 열린 빈 집게를 확인한다. 준비 자세에 있지 않으면 시작하지 않는다. 별도 준비 이동이 필요한 경우 검증된 현장 절차를 사용한다. PC-A에 표시됐던 두 번째 줄 `--real --record ...`를 복사해 실행한다. 다른 실행기는 종료되어 있어야 한다.

### PC-B · 실물 시작

PC-C에서 새 실행기와 실시간 관측값을 확인한 뒤 한 번만 시작한다. **아래 요청으로 실제 팔이 움직일 수 있다.** 응답의 `success: true`는 시작 승인이다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

관찰 중 문제가 있으면 6절을 따른다. 실행 종료 후 PC-A 실행기를 종료하고 5절에서 결과를 기록한다. 다음 회차 전에 6절에 따라 토크 상태를 확인한 뒤 현장 절차로 팔과 큐브를 복원한다. 사람이 팔을 만져야 할 때는 현장 절차에 따라 전원·토크 상태를 먼저 확인한다.

## 5. 결과 기록과 모델 교체

PC-A에서 기록 파일을 확인한다. 아래 review는 **잡고 들었지만 운반 중 떨어뜨린 경우의 예시**다. 실제 결과로 수정하고 불확실한 항목은 생략한다. 순서는 잡기, 들기, 운반, 놓기, 목표 안에서 2초 유지다.

```bash
ls "$LAB/$TRIAL/control.jsonl"
python3 scripts/lab_five.py review "$LAB" "$TRIAL" --pick yes --lift yes --carry no --place no --hold no
python3 scripts/lab_five.py report "$LAB"
```

다음에는 PC-A에서 4절의 `TRIAL` 값만 `D-P2-r01`, `D-P1-r01`, `D-P4-r01`, `D-P5-r01`로 바꿔 4~5절을 반복한다. `plan`은 다시 만들지 않는다. 실제 관측은 PC에 자동 저장되며 직접 확인한 항목만 review에 표시한다. 같은 회차의 기록 파일이 이미 있으면 다른 이름으로 새 실험을 만든다.

실험 종료 후 PC-A에서 다음을 실행한다. `g15_lab_field_v2.zip`을 노트북으로 가져오고 현장에서 바꾼 `config.yaml`도 따로 보관한다. 영상과 메모는 ZIP에서 제외된다. 구간 선택은 나중에 할 수 있다.

```bash
python3 scripts/lab_five.py bundle "$LAB" --out g15_lab_field_v2.zip
```

## 6. 중단과 토크 해제

**PC-B** — 준비·정책 실행기가 동작 중이면 다음 명령으로 새 목표 발행을 중지한다. 이미 받은 목표는 드라이버의 명령 제한 시간까지 유효할 수 있고 토크는 유지된다. 이 서비스는 물리적 비상정지를 대신하지 못한다. 위험한 움직임 또는 통신 불능 시 현장 비상정지 절차를 우선한다.

```bash
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

**PC-A** — 실행기를 Ctrl+C로 종료한다. 실행기가 이미 종료됐다면 정지 서비스가 없으므로 응답을 기다리지 않는다.

**J6** — 팔이 내려오지 않게 지지하고 토크를 해제한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

J1에 `Servo torque disabled`가 표시되는지 확인한다. 해제 여부가 불명확하면 팔 지지를 유지한다. 정상적으로 해제됐고 다음 회차가 남았다면 J1~J5와 PC-C는 유지한다. 모든 실험이 끝나면 나머지 노드를 Ctrl+C로 종료한다.
