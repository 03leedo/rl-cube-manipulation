> 당시 Jetson의 여러 작업 사본이 유지된 환경에서 사용한 기록입니다. USER와 JETSON_HOST를 실제 값으로 바꾸세요. 새 checkout의 파일 배치는 [최종 보고서](final.md)에서 확인합니다.

# Jetson에서 fine10 한 회차 실행하기

각 터미널은 별도의 SSH 창입니다. 현재 구동 중인 드라이버·카메라·인식·FK·IK는 유지합니다. 작업을 다른 세션과 동시에 시작하지 마세요. 명령을 한꺼번에 붙여넣지 말고 블록별로 확인하세요.

## 공통 준비

Windows PowerShell에서 각 창마다 아래 명령으로 접속합니다.

```powershell
ssh USER@JETSON_HOST
```

터미널 A, B, C 모두 로그인 후 아래 블록을 실행합니다.

```bash
cd ~/free-sac56 || exit 1
source ~/ros2_base/install/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
BASE=runs/codex_mix_01a28953
D="$BASE/fine10"
ARGS=(--mode policy --config "$D/config.yaml" --model "$D/policy_final.zip" --ready-pose "$BASE/ready_verified.yaml" --configured-ready)
```

## A · 제어기 확인과 사전 점검

```bash
ros2 node list
ros2 topic info /target_pose
ros2 service list | grep -E '^/g15/(ready/)?(start|stop)$'
```

/arm_driver, /fk_solver, /ik_solver, /top_camera_publisher, /g15_cube_vision이 각각 하나씩 있어야 합니다. 실행기 대기 전에는 /target_pose 발행자가 0이고 시작·정지 서비스 검색 결과가 비어 있어야 합니다. 중복이면 진행하지 마세요. 노드가 빠졌을 때는 아래 복구 절을 확인합니다.

토크가 꺼진 상태에서만 시작 자세를 잡습니다. 집게는 비우고 약 36도 열어 둡니다. 큐브는 정면 30cm 부근에서 격자와 나란히 배치합니다. 팔이 안정되면 손과 지지물을 치우고 작업 반경을 비웁니다. 비상정지를 사용할 수 있는 상태에서 진행합니다.

```bash
python3 "$D/check_only/check.py" "${ARGS[@]}" --check-start
```

'G15 사전 점검 통과'와 현재 큐브 위치가 일치하는지 확인합니다. 2초간 최소 30장, 75% 이상 유효, 끝 3장 유효, 위치 변동 4mm 이내 등의 조건을 검사합니다. 실패하거나 배치가 바뀌면 여기서부터 다시 확인하세요.

## C · 상태 감시와 정지 준비

```bash
ros2 topic echo /g15/status std_msgs/msg/String --full-length
```

실행기가 뜨기 전에는 출력이 없을 수 있습니다. 위험하면 즉시 현장 비상정지를 사용하세요. 정상적인 중단은 B에서 아래 정지 명령을 사용합니다. 소프트웨어 정지는 토크를 끄지 않습니다.

## B · 현재 자세 유지

사전 점검이 통과하고 작업 반경이 비었을 때만 진행합니다. 이미 토크가 켜져 있으면 다시 보내지 않습니다. 현재 구동한 드라이버 로그를 먼저 봅니다.

```bash
tail -n 12 "$BASE/driver.log"
```

토크가 꺼진 것이 확인되고 준비가 끝난 경우에만 다음 명령을 한 번 실행합니다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
tail -n 5 "$BASE/driver.log"
```

새로운 'Servo torque enabled; current pose is the initial hold target' 기록과 실제 자세 유지를 확인합니다. 드라이버를 별도로 재시작했다면 해당 드라이버 창을 기준으로 봅니다. 이전 로그만 보고 판단하지 마세요.

## A · 실행기 대기

```bash
REC="records/fine10_$(date +%Y%m%d_%H%M%S)"
echo "$REC"
python3 -m robot.control "${ARGS[@]}" --prepare-first --real --record "$REC"
```

이 창은 그대로 둡니다. C에서 monitor가 갱신되고 running=false인지, joints, fk, cube 모두 최신이며 큐브 위치가 사전 점검과 일치하는지 확인합니다.

## B · 실물 1회 시작

아래 명령을 보내는 즉시 팔이 움직일 수 있습니다. 현장 준비와 A, C의 상태를 확인하고 한 번만 실행합니다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
```

started는 시작 수락입니다. A에서 finished의 success와 reason을 확인하고 큐브가 실제로 목표 안에 있는지 확인합니다. 준비 위치에 도달한 후 0.30초 이내에 도착 이후 촬영한 유효 관측이 필요합니다. 접근 중에는 새 영상이 계속 들어오면서 일시적으로 가려질 때만 직전 좌표를 쓸 수 있습니다. 화면에서 기준점이 달라지면 보정을 검증하기 전까지 재시도하지 마세요.

## B · 중단과 종료

진행 중 정상 중단이 필요한 경우에만 다음 명령을 실행합니다.

```bash
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

완료 또는 중단 뒤 A의 실행기만 Ctrl+C로 종료합니다. 드라이버는 끄지 마세요. A에서 기록을 확인합니다.

```bash
grep -E '"event": "(started|ready_reached|policy_started|finished)"' "$REC/control.jsonl"
```

B에서 다음 명령으로 목표 발행자가 0인지 확인합니다.

```bash
ros2 topic info /target_pose
```

팔과 집게가 물고 있는 물체가 떨어질 수 있습니다. 팔을 안전하게 지지하고 손이 끼일 곳을 비운 뒤에만 아래 명령으로 토크를 해제합니다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
tail -n 5 "$BASE/driver.log"
```

드라이버의 새 'Servo torque disabled' 메시지를 확인한 뒤에만 재배치합니다. 다음 시험은 A의 점검부터 다시 진행합니다. C는 Ctrl+C로 모니터만 종료할 수 있습니다.

## 카메라 진단

```bash
ros2 topic info -v /top_cam
ros2 topic info -v /g15/cube_observation
ros2 topic echo --once --full-length /g15/cube_observation
ps -eo pid,ppid,stat,etime,args | grep -E '[t]op_camera_publisher|[p]erception.vision|[n]vargus-daemon'
```

각 토픽의 발행자는 1개입니다. top_view_only로 시작하는 구독자는 Windows에서 띄운 영상 창입니다. 창이 여러 개면 불필요한 창만 닫습니다. 부모 PID가 1이어도 백그라운드 발행기일 수 있으므로 PID만으로 종료하지 마세요.

## 복구용 · 해당 노드가 없는 경우에만

현재 구동 환경을 바탕으로 작성한 아래 명령은 전체 재부팅 후 재현 시험을 하지 않았습니다. 노드가 이미 있다면 다시 띄우지 않습니다. 각 블록은 별도의 SSH 터미널에서 공통 준비를 마친 다음 실행합니다. 드라이버 시작과 종료 모두 토크를 해제하므로 팔을 지지한 상태에서만 진행합니다.

### 드라이버 전용 창

```bash
ros2 run week06_ee_control arm_driver
```

### FK 전용 창

```bash
cd ~/term_project_wen-full
source ros2_ws/install/setup.bash
ros2 run week06_ee_control fk_solver
```

### IK 전용 창

```bash
cd ~/term_project_wen-full
source ros2_ws/install/setup.bash
ros2 run week06_ee_control ik_solver
```

### 카메라 전용 창

```bash
cd ~/term_project_wen-full
source ros2_ws/install/setup.bash
source vision/install/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/records/stable_fixed_ab93u4/camera_shm.xml"
python3 -m week07_vision_control.top_camera_publisher --ros-args -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

### 큐브 인식 전용 창

```bash
cd ~/term_project_wen-full
source vision/install/setup.bash
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

현재 Jetson에 설치된 프로젝트와 기존 빌드 파일이 필요합니다. fine10은 놓을 기준 오프셋이 X −14mm, Y +2mm입니다. 목표 영역과 성공 조건은 그대로입니다.

