# 15조 Advanced Pick and Place 실습 안내서

> 대상: 002분반 15조 · 이도헌, 박한별, 곽동헌
> 목표: 무작위 배치 큐브를 SAC 수평 이동과 단계별 로봇 제어로 집어 목표 영역에 놓는다.
> 순서: 환경 준비 → 관절 통신 → 카메라·좌표 → 집기 제어 → 환경 구현 → 학습·비교 → 실물 통합 → 제출.

## 0 이 문서를 사용하는 방법

Jetson 제어 패키지는 5.4절, 카메라 보정·정지 영상 검사·ROS 관측 발행은 7절, PC 실물 제어기는 8.3절부터 사용한다. 장비 실측과 팀원 간 연동 점검은 8.6절을 따른다. Gymnasium 환경과 실물 실행기가 공유하는 8단계 제어기의 입력·출력은 9.4절에 정리했다.

명령의 구분은 다음과 같다.

| 표시 | 의미 |
|---|---|
| `[준비]` | 폴더 생성, 환경·파일 확인 등 프로젝트 코드 작성 전 실행 가능 |
| `[기존]` | 제공 코드와 해당 주차 TODO·환경이 준비되어 있으면 실행 가능 |
| `[구현 후]` | 이 문서가 요구하는 새 파일·옵션을 먼저 구현한 뒤 실행 |
| `text` 코드 블록 | 예상 구조·명세·출력. 터미널에 붙여 넣는 명령이 아님 |

`[구현 후]` 명령의 모듈·클래스·옵션은 **새로 작성할 프로그램의 계약**이다. 기존 수업 코드에 같은 옵션이 있다고 가정하지 않는다. `ModuleNotFoundError`가 나면 설치부터 시도하지 말고 해당 파일을 작성했는지 확인한다.

이 문서의 Bash 명령은 WSL 또는 Jetson 터미널용이다. Windows PowerShell에 실행하지 않는다. 터미널마다 기기와 환경을 확인하며, 장시간 실행되는 노드·학습 명령은 별도 터미널에서 실행한다. `ros2 topic echo`는 관찰 후 `Ctrl+C`로 종료한다.

### 0.1 기기와 담당자

| 기기 | 담당 작업 | 주 담당 |
|---|---|---|
| Windows PC | 자료 압축 해제·WSL 준비·파일 이동·영상 확인 | 전원 |
| PC의 WSL2 | MuJoCo·Gymnasium·SAC·평가·PC 정책 실행 | 이도헌 |
| Jetson | 카메라·YOLO·좌표 변환 | 박한별 |
| Jetson과 로봇팔 | FK·IK·그리퍼·모터 구동 | 곽동헌 |
| 전체 장비 | 통합 시험·실물 예행·실패 원인 확인 | 전원 |

### 0.2 이번 과제의 고정 조건

| 항목 | 값 |
|---|---|
| 로봇 좌표계 | `base_link` |
| 위치·각도 단위 | 코드 내부 m·rad; 보고서에 mm·deg 병기 가능 |
| 큐브 | 배정된 색, 한 변 0.025 m, 1개 |
| 시작 중심 | X [0.270, 0.330], Y [−0.060, 0.060] m |
| 시작 yaw | [−π, π] |
| 목표 사각형 | 중심 [0.390, 0.000] m, 한 변 0.050 m |
| 성공 유지 시간 | 그리퍼 완전 해제·작업면 안착·밑면 전체 영역 내 상태로 연속 2초 |
| 전체 제한 | 시작 신호부터 유지 완료까지 30초 |
| 최종 시뮬레이션 | Seed 0~9, 10회, 같은 최종 정책·설정 |

실제 집어 들어 올린 이력이 있어야 한다. 밀어서 도착하거나 잡은 채 위치만 맞추면 성공이 아니다. 목표 중심 도착만 확인하지 말고 큐브 밑면 전체를 확인한다. 빨간 인쇄점은 (0.270, 0.000)이며 베이스 원점이 아니다. 체커 한 칸 60 mm와 목표 영역 50 mm를 혼동하지 않는다.

## 1 장비 연결과 작업 위치

### 1.1 장비 배치

1. 로봇팔을 수업 작업판의 고정 위치에 둔다.
2. 카메라를 수업 방식으로 Jetson에 연결하고 작업판·시작 영역·목표 영역을 모두 보이게 한다.
3. 로봇 USB Serial을 Jetson에 연결한다. 수업 기본 장치명은 `/dev/ttyACM0`이다.
4. PC와 Jetson을 Ethernet·USB Ethernet 어댑터로 연결한다.
5. 로봇의 전원과 통신 케이블을 이동 경로 밖에 둔다. 카메라와 작업판 위치는 보정 후 고정한다.

게임패드는 초기 조작 확인에만 선택적으로 사용한다. 최종 운용에는 카메라·정책·로봇 제어를 사용한다.

### 1.2 토크와 명령 확인

실물 시험에서는 다음 조건을 지킨다.

- 관절 상태 읽기와 목표 구동을 담당하는 드라이버는 하나만 실행한다.
- 토크 OFF 상태에서 관측·명령 내용을 먼저 확인한다.
- 시험자는 작업 반경 밖에 있고, 토크 해제 명령용 터미널을 준비한다.
- 토크 해제 시 팔이 내려갈 수 있으므로 필요하면 받칠 준비를 한다.
- 실물 시험 도중의 개입은 성공으로 기록하지 않는다. 필요한 중단은 수행하되 해당 회차를 중단·실패로 남긴다.

### 1.3 개발 폴더 생성

**기기: WSL 및 Jetson / `[준비]` / 각각 실행**

```bash
mkdir -p ~/term_project/imports
mkdir -p ~/term_project/{models,runs,records}
mkdir -p ~/term_project/{perception,learning,robot}
mkdir -p ~/term_project/ros2_ws/src
mkdir -p ~/term_project/vision
mkdir -p ~/term_project/delivery
```

기존 `week6`, `week7`, `week11`이나 다른 분반 자료를 삭제하지 않는다. 프로젝트용 사본을 수정하고 원본을 보관한다. 이미 같은 프로젝트 폴더가 있으면 새로 초기화하지 말고 현재 파일을 먼저 확인한다.

**완료 기준:** 두 기기에 프로젝트 폴더가 있고, 원본 자료를 별도로 보관했다.

## 2 수업 코드 사본 배치

### 2.1 Windows에서 압축 해제

Windows 탐색기 또는 기존 압축 도구에서 다음 파일을 각각 별도 폴더로 푼다. ZIP 내부의 ZIP도 한 번 더 푼다. 서로 다른 주차의 `source_code`를 한 폴더에 합치지 않는다.

| 다운로드 파일 | 사용할 내부 자료 | 보관할 경로 |
|---|---|---|
| `7주차 수업자료-20261202.zip` | 6주차 `source_code` | `imports/week06/source_code/` |
| `9주차 수업 자료-20261202.zip` | 내부 `7주차 제공파일.zip`의 `source_code` | `imports/week07/source_code/` |
| `10주차 수업 자료-20261202.zip` | 내부 `9주차 제공파일.zip`의 `source_code` | `imports/week09/source_code/` |
| `11주차 수업 자료-20261202.zip` | 내부 `10주차 제공 파일.zip`의 `source_code` | `imports/week10/source_code/` |
| `12주차 수업 자료-20261202.zip` | 내부 `11주차 제공 파일.zip`의 `source_code` | `imports/week11/source_code/` |

각 `lecture.md`, `practice.md`도 해당 `imports/weekNN/`에 함께 보관한다. 2~5주차는 ROS 구조·통신·제어 참고자료로 둔다.

WSL 탐색기 경로는 WSL 터미널에서 다음 명령으로 연다.

**기기: WSL / `[준비]`**

```bash
cd ~/term_project/imports
explorer.exe .
```

열린 폴더에 위 경로대로 복사한다. Jetson에는 팀이 사용하던 파일 전송 방법이나 USB 저장장치로 같은 원본 사본을 전달한다. PC용 Python 가상환경은 전달하지 않는다.

### 2.2 파일 누락 확인

**기기: WSL / `[준비]`**

```bash
test -f ~/term_project/imports/week06/source_code/ik_solver.py
test -f ~/term_project/imports/week07/source_code/yolo_finetune.py
test -f ~/term_project/imports/week11/source_code/week11_sac/env.py
test -f ~/term_project/imports/week11/source_code/models/push_scene.xml
```

`test` 성공은 별도 출력 없이 종료한다. 실패한 항목은 바로 뒤에 `echo $?`를 실행하면 0이 아닌 값이다. 파일을 찾지 못하면 압축 내부에 폴더가 한 단계 더 생겼는지 확인한다.

### 2.3 PC 프로젝트에 모델과 의존성 복사

**기기: WSL / `[준비]` / 최초 배치 때 실행**

저장소의 기존 `requirements.txt`는 유지한다. 아래 `cp -n`은 파일이 이미 있으면 덮어쓰지 않는다.

```bash
cp -an ~/term_project/imports/week11/source_code/models/. \
  ~/term_project/models/
cp -n ~/term_project/imports/week11/source_code/requirements.txt \
  ~/term_project/requirements.txt
touch ~/term_project/{perception,learning,robot}/__init__.py
```

`-n`은 이미 있는 파일을 덮어쓰지 않는다. 수정 후 원본을 다시 복사하는 대신 변경 내용을 직접 확인한다. XML과 함께 `assets`의 STL·PNG도 모두 있어야 한다.

**완료 기준:** 제어·비전·SAC 원본의 위치가 분리되어 있고, PC 모델에 참조 자산이 누락되지 않았다.

## 3 기기별 Python과 ROS 환경

### 3.1 WSL 환경 확인

**기기: WSL / `[준비]`**

```bash
uname -m
lsb_release -ds
/usr/bin/python3 --version
source /opt/ros/humble/setup.bash
python3 -c "import rclpy; print('ROS Python OK')"
```

수업 기준은 Ubuntu 22.04·ROS 2 Humble이다. 설치가 없다면 수업용 환경부터 준비한다. 기존 환경을 확인하기 전 새 배포판·ROS 버전을 임의로 섞지 않는다.

### 3.2 PC용 venv 생성

**기기: WSL / `[준비]`**

```bash
test -f ~/term_project/.venv/pyvenv.cfg || \
  /usr/bin/python3 -m venv --system-site-packages ~/term_project/.venv
source /opt/ros/humble/setup.bash
source ~/term_project/.venv/bin/activate
cd ~/term_project
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 -m pip check
python3 - <<'PY'
import sys
import rclpy, numpy, gymnasium, mujoco, stable_baselines3, torch, yaml
assert sys.prefix != sys.base_prefix
print('Python:', sys.executable)
print('MuJoCo:', mujoco.__version__)
print('SB3:', stable_baselines3.__version__)
print('Torch:', torch.__version__)
print('PC environment OK')
PY
```

버전은 제공된 11주차 자료를 기준으로 한다. 이 설치 명령은 **PC WSL 전용**이다. Jetson에서 실행하여 NVIDIA PyTorch를 덮어쓰지 않는다. `--system-site-packages`는 PC 정책 실행기가 시스템 ROS Python 모듈을 사용할 수 있게 하기 위한 선택이다. import 충돌이 있으면 사용한 Python·NumPy·ROS 환경을 먼저 확인한다.

`venv`나 그래픽 라이브러리가 없다면 수업용 PC 관리자·조교의 설치 절차를 따른다. `pip check` 실패 상태에서 학습으로 넘어가지 않는다.

### 3.3 PC 새 터미널 초기화

**기기: WSL / `[준비]` / 매 터미널 실행**

```bash
source /opt/ros/humble/setup.bash
source ~/term_project/.venv/bin/activate
export ROS_DOMAIN_ID=15
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
cd ~/term_project
```

### 3.4 Jetson 환경 확인

**기기: Jetson / `[준비]` / 수요일 분반의 실제 계정에서 실행**

```bash
whoami
uname -m
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=15
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -c "import rclpy, numpy, yaml; print('Jetson ROS OK')"
python3 -c "import vassar_feetech_servo_sdk; print('Servo SDK OK')"
ls -l /dev/ttyACM0
test -r /dev/ttyACM0 -a -w /dev/ttyACM0 && echo 'Serial access OK'
```

비전 터미널은 수업에서 정상 사용하던 YOLO venv를 추가로 활성화한다. 아래 경로는 7주차 안내서의 기본값이며 실제 사용 경로가 다르면 그 경로를 사용한다.

```bash
source ~/week7/.venv/bin/activate
python3 - <<'PY'
import torch, torchvision, cv2, ultralytics, rclpy
from cv_bridge import CvBridge
print('Torch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
print('Ultralytics:', ultralytics.__version__)
print('Jetson vision imports OK')
PY
```

해당 venv가 없거나 CUDA/NMS/cv_bridge가 실패하면 원본 7주차 `practice.md`의 환경 준비·GPU 검사 절차를 먼저 마친다. 카메라 추론은 PC 학습용 venv와 구분한다.

**완료 기준:** PC에서 MuJoCo·SB3·rclpy, Jetson에서 드라이버·ROS·비전 라이브러리를 각각 import할 수 있다.

## 4 PC와 Jetson 통신 확인

### 4.1 IP 확인

**기기: Jetson / `[준비]`**

```bash
ip -br addr
hostname -I
```

**기기: WSL / `[준비]`**

```bash
ip -br addr
```

같은 유선 대역의 실제 Jetson IP로 다음 명령의 주소 부분을 바꿔 실행한다. 아래는 형식 예시다.

```text
ping -c 3 실제_Jetson_IP
```

연결이 안 되면 케이블·IP·WSL 네트워크를 먼저 확인한다. 4주차에서 정상 설정한 mirrored networking은 재사용한다. 설정 변경 때문에 WSL을 재시작해야 한다면 학습·파일 작업을 저장한 뒤 수업의 설정 절차를 적용한다.

### 4.2 DDS 메시지 확인

두 기기에서 3절의 ROS 환경변수를 적용한다.

**기기: Jetson 터미널 J0 / `[기존]`**

```bash
ros2 topic pub --rate 1 /g15/connection_test std_msgs/msg/String "{data: 'g15_jetson'}"
```

**기기: WSL 터미널 P0 / `[기존]`**

```bash
ros2 topic echo /g15/connection_test
```

`g15_jetson`이 반복되면 양쪽 명령을 종료한다. 반대 방향도 Publisher와 Subscriber의 기기를 바꿔 확인한다.

노드가 안 보이면 양쪽 Domain·RMW·LOCALHOST 값을 확인한다. 설정을 바꾼 뒤 CLI 목록이 오래된 상태라면 현재 설정에서 `ros2 daemon stop`, `ros2 daemon start`로 다시 확인한다. Ping 응답만으로 ROS 연결 성공을 판단하지 않는다.

**완료 기준:** 양방향 문자열을 수신했다. 이 단계는 로봇 모터를 움직이지 않는다.

## 5 프로젝트용 관절 제어 패키지 준비

### 5.1 패키지 생성과 파일 배치

**기기: Jetson / `[준비]` / 아래 패키지가 없을 때 생성**

```bash
source ~/ros2_base/install/setup.bash
cd ~/term_project/ros2_ws/src
ros2 pkg create week06_ee_control --build-type ament_python \
  --dependencies ament_index_python geometry_msgs launch launch_ros rclpy sensor_msgs std_msgs
mkdir -p week06_ee_control/config week06_ee_control/launch
```

기존 패키지 이름을 유지하여 제공 `arm_driver.py`의 package share 경로를 재사용한다. 새 workspace overlay를 적용하고 기존 `~/week6`의 노드를 동시에 실행하지 않는다.

```bash
cp -n ~/term_project/imports/week06/source_code/arm_driver.py \
  ~/term_project/imports/week06/source_code/hardware_interface.py \
  ~/term_project/imports/week06/source_code/fk_solver.py \
  ~/term_project/imports/week06/source_code/ee_pose_listener.py \
  ~/term_project/imports/week06/source_code/ik_solver.py \
  ~/term_project/imports/week06/source_code/kinematics.py \
  ~/term_project/ros2_ws/src/week06_ee_control/week06_ee_control/
cp -n ~/term_project/imports/week06/source_code/joints.yaml \
  ~/term_project/ros2_ws/src/week06_ee_control/config/
```

### 5.2 C1 통신 연결

`ik_solver.py`의 TODO를 완성한다.

| 종류 | 타입 | Topic | 연결 |
|---|---|---|---|
| Subscriber | `JointState` | `/joint_states` | `_on_joint_state` |
| Subscriber | `PoseStamped` | `/target_pose` | `_on_target_pose` |
| Subscriber | `Bool` | `/gripper_open` | `_on_gripper` |
| Publisher | `JointState` | `/joint_targets` | `_publisher` |

기존 queue depth 10을 사용한다. 제공 `arm_driver`는 5개 arm joint와 gripper를 모두 포함한 목표를 받는다. 5주차 방식의 부분 관절 명령을 그대로 보내지 않는다.

### 5.3 setup 등록

`setup.py`에 `glob`, `os`를 import하고 기존 `data_files` 목록에 config·launch 설치 항목을 추가한다. 기존 resource/package.xml 설치 항목은 유지한다.

```python
# data_files 목록에 추가할 항목
(os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
(os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
```

`console_scripts`에는 다음 문자열을 등록한다.

```python
[
    'arm_driver = week06_ee_control.arm_driver:main',
    'ik_solver = week06_ee_control.ik_solver:main',
    'fk_solver = week06_ee_control.fk_solver:main',
    'ee_pose_listener = week06_ee_control.ee_pose_listener:main',
]
```

`install_requires`에 setuptools·numpy·PyYAML, `package.xml`에 필요한 NumPy·YAML 실행 의존성을 반영한다.

### 5.4 빌드와 읽기 전용 확인

**기기: Jetson / `[기존 코드 TODO 완료 후]`**

```bash
cd ~/term_project/ros2_ws
colcon build --symlink-install --packages-select week06_ee_control
source install/setup.bash
ros2 pkg prefix week06_ee_control
ros2 pkg executables week06_ee_control
```

패키지 경로가 현재 프로젝트 workspace를 가리켜야 한다. 이후 모든 Jetson 제어 터미널에서 ROS setup과 이 overlay, Domain 15를 적용한다.

**Jetson J1:**

```bash
ros2 run week06_ee_control arm_driver
```

시작 시 토크 OFF 로그를 확인한다. **Jetson J2:**

```bash
ros2 run week06_ee_control fk_solver
```

**WSL P0:**

```bash
ros2 topic echo /joint_states --once
ros2 topic echo /ee_pose --once
ros2 topic info /joint_states --verbose
```

관절 이름·값은 실제 측정값이어야 하고 EEF frame은 `base_link`여야 한다. 이 시점에는 IK 목표 발행이나 토크 ON을 하지 않는다.

**완료 기준:** 토크 OFF 상태에서 PC가 실제 6개 관절과 FK 위치를 수신한다.

## 6 카메라 검출 확인

### 6.1 비전 코드 배치

**기기: Jetson / `[준비]` / 최초 실행**

```bash
cp -an ~/term_project/imports/week07/source_code/. \
  ~/term_project/vision/
cd ~/term_project/vision
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
python3 yolo_pose_live.py --help
```

수업에서 학습한 팀별 `vision_pose_best.pt`와 대응 `.vision.json`이 있으면 `vision/week07_vision_control/models/`에 한 쌍으로 복사한다. 시작용 `yolo11n-pose.pt`는 팀 큐브 검출 학습 완료 모델이 아니다.

### 6.2 모델이 부족한 경우만 데이터 보완

**기기: Jetson·카메라 / `[기존]`**

```bash
cd ~/term_project/vision
python3 yolo_dataset_tool.py
```

배정 큐브의 시작 영역 중앙·가장자리, 여러 방향, 접근 중 가림, 빈 작업판을 포함한다. 클래스 이름·순서·점 기준은 기존 모델과 일치시킨다. cube2 클래스가 있어도 실제 Advanced 과제에 목표 큐브를 추가하지 않는다. 없는 객체는 라벨링 도구의 N으로 제외한다.

새 데이터로 학습해야 할 때만 다음을 실행한다. 재실행할 때는 실행 이름을 바꿔 이전 결과를 보관한다.

```bash
python3 yolo_finetune.py --epochs 1 --name g15_environment_check
python3 yolo_finetune.py --name g15_cube_v1
python3 yolo_pose_live.py
```

`--epochs 1`은 환경 검사이며 성능 검증이 아니다. 새 촬영 장면으로 위치·종류·방향별 검출을 확인한다. 라이브 창을 종료한 후 ROS 카메라를 실행한다.

### 6.3 경로 확인과 ROS 실행

비전 도구는 코드 루트, ROS 노드는 설치된 package share를 상대 경로 기준으로 쓸 수 있다. `vision.yaml`의 paths를 검토하고, 모델은 아래처럼 절대 경로로 넘긴다. `~`는 YAML 안에서 단순 문자열로 남을 수 있으므로 실제 절대 경로를 기록하거나 코드에서 확장한다.

**기기: Jetson / `[기존]`**

```bash
cd ~/term_project/vision
colcon build --base-paths week07_vision_control \
  --symlink-install --packages-select week07_vision_control
source install/setup.bash
export ROS_DOMAIN_ID=15
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 launch week07_vision_control object_detection.launch.py \
  python_executable:="$(command -v python3)" \
  config_path:="$HOME/term_project/vision/week07_vision_control/config/vision.yaml" \
  model_path:="$HOME/term_project/vision/week07_vision_control/models/vision_pose_best.pt"
```

다른 Jetson 또는 WSL 터미널에서 확인한다.

```bash
ros2 topic echo /vision/cube1/detected
```

조회 종료 후 다음을 확인한다. 배정 큐브가 cube2라면 이름을 바꾼다.

```bash
ros2 topic echo /vision/cube1/pixel
ros2 topic info /top_cam --verbose
```

pixel의 z=0은 깊이 측정이 아니다. 큐브를 가리면 detected=false여야 하며, 카메라 자체가 끊기면 false도 안 올 수 있으므로 관측 시각도 검사한다.

**완료 기준:** 배정 큐브를 다양한 배치에서 검출하고, 없는 큐브와 오래된 좌표를 현재 관측으로 쓰지 않는다.

## 7 좌표 보정과 방향 추정 구현

### 7.1 카메라와 좌표 보정

Jetson에서 6절의 7주차 패키지를 준비한다. 카메라 위치·줌을 고정하고 640×480 원본 영상을 사용한다. 작업판 위 여러 위치에 25 mm 큐브를 놓고, **큐브 윗면 중심 픽셀**과 그 위치의 **로봇 베이스 기준 XY(m)**를 `records/calibration_points.csv`에 적는다. 영상 모서리와 실제 집기·놓기 위치도 포함한다. 위치마다 고유한 `point_id`를 쓰고 보정용은 `fit`, 다른 위치에서 측정한 검증용은 `validation`으로 표시한다. 보정용은 평면 변환을 결정할 수 있는 분산된 점 4개 이상, 검증용은 1개 이상이 필요하다.

```bash
cd ~/term_project
python3 -m perception.calibration --points records/calibration_points.csv \
  --output calibration.yaml --errors records/calibration_errors.csv
```

오차표에는 각 검증점의 실제·추정 좌표와 거리 오차(mm)가 기록된다. 보정 YAML에는 검증점 개수, 평균 및 최대 오차가 들어간다. 운용 가능 여부는 작업 영역에서 측정한 이 오차와 실제 큐브 영상으로 판단한다. 카메라가 움직이거나 해상도가 바뀌면 다시 측정한다. 이 변환은 큐브를 작업판에 놓았을 때의 윗면 높이에 맞는다. 다른 높이에서 XY에는 시차 오차가 생길 수 있다.

### 7.2 팀 모델과 정지 영상 검사

`config.yaml`의 `vision.target_class`에 배정 큐브의 학습 클래스 이름을, `vision.model_path`에 팀의 Pose 모델 경로를 입력한다. 대응하는 `.vision.json`은 모델 옆에 둔다. `vision.detector_config`는 그 모델을 학습할 때의 7주차 YAML을 가리킨다. 프로젝트 상대 경로는 저장소 루트 기준이다. `confidence_threshold: null`은 7주차 추론 설정의 신뢰도 기준을 사용한다.

```bash
source ~/term_project/vision/install/setup.bash
source ~/week7/.venv/bin/activate
cd ~/term_project
python3 -m perception.vision --image records/cube.png
```

`records/cube.png`에는 현장에서 저장한 640×480 원본 컬러 영상을 지정한다. 이 명령은 ROS 노드를 띄우지 않고 같은 검출·좌표 코드를 실행한다. YOLO가 선택한 영역에서 사각형 모서리를 찾고 보정 평면에서 실제 변 길이와 직각을 검사한다. 유효한 윗면의 네 꼭짓점으로 중심과 90도 대칭 yaw(rad)를 계산한다. 여러 배치에서 자로 측정한 위치와 방향을 비교하고, 가림·빈 작업판에서도 검사한다. `side_tolerance_ratio`는 현장 영상으로 조정할 값이다.

### 7.3 Jetson ROS 관측 발행

PC와 Jetson의 ROS 시계를 동기화하고 카메라 메시지의 촬영 시각을 그대로 전달한다. PC는 관측이 도착했을 때 이미 경과한 촬영·추론·전송 시간을 계산하고, 이후에는 PC의 단조 시계로 경과 시간을 더한다. 촬영 시각이 미래이거나 촬영부터 제어에 쓰기까지 `real.observation_timeout_s`를 넘으면 해당 관측으로 시작하거나 계속 진행할 수 없다.

비전의 `max_frame_age_s`는 촬영부터 추론 완료까지 발행을 허용하는 한도다. 초기값 0.40초와 PC의 만료 시간은 실물에서 별도로 정한다. 같은 순번의 촬영·추론 완료·PC 수신 시각 및 연속한 유효 관측의 도착 간격을 기록해 두 한도를 조율한다.

6.3절의 검출 확인용 launch를 종료하고 카메라 발행기만 실행한다. 다음 명령은 7주차 패키지와 venv가 준비된 Jetson에서 실행한다. 두 터미널 모두 같은 ROS 설정과 도메인을 사용한다.

```bash
source /opt/ros/humble/setup.bash
source ~/term_project/vision/install/setup.bash
source ~/week7/.venv/bin/activate
export ROS_DOMAIN_ID=15
cd ~/term_project
# 터미널 1
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
# 터미널 2 (위 환경을 적용한 뒤)
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

발행기는 `/top_cam` 이미지를 받으면 해당 이미지에 7주차 YOLO 추론을 한 번 수행한다. 그 이미지의 ROI와 촬영 시각으로 `/g15/cube_observation`에 `std_msgs/String` JSON을 발행한다. 확인 명령은 `ros2 topic echo /g15/cube_observation`이다.

| 필드 | 의미 |
|---|---|
| `session_id`, `seq` | Jetson 인식 프로세스 시작 시 생성한 ID와 해당 세션 내의 발행 순번 |
| `capture_stamp_sec`, `processed_stamp_sec` | 카메라 영상 헤더 시각과 Jetson 처리 완료 시각(ROS 초). 카메라 단절 알림은 마지막 헤더 시각을 쓰며, 영상 처리를 거치지 않은 알림에는 완료 시각 필드가 없다 |
| `frame_id`, `valid` | `base_link`, 해당 관측의 유효성 |
| `x_m`, `y_m`, `yaw_rad` | 큐브 중심과 윗면 모서리 방향. 무효 시 모두 `null` |
| `confidence`, `top_face_area_px2` | 팀 모델 검출 신뢰도와 윗면 사각형의 영상 면적(px²). 무효 시 `null` |
| `reason` | `ok`, `no_target`, `unreliable_face`, `camera_timeout` 등 판정 근거 |

미검출·신뢰도 부족·불완전한 윗면·촬영 시각 역전·추론 지연·카메라 단절 시 무효 관측을 발행한다. PC는 무효 관측을 받으면 직전 좌표를 폐기한다. 윗면 면적은 실측한 두 높이의 기준 면적과 함께 제어 담당자가 해석한다.

PC는 인식 노드 재시작 후 새 세션의 첫 유효 관측부터 순번을 다시 받는다. 촬영 시각은 세션이 바뀌어도 직전 유효 관측보다 늦어야 한다. 같은 세션의 중복·역순과 이미 종료된 세션의 패킷은 거부한다. 세션 ID가 없는 기존 발행기는 기존 순번 규칙으로 사용할 수 있다. 새 발행기에서 구버전으로 되돌릴 때는 PC 수신기도 재시작한다. 실행 중 단절로 멈춘 회차는 작업자가 다시 시작한다.

### 7.4 PC에서 현장 관측 기록과 요약

Jetson과 PC의 ROS 시계를 동기화하고 7.3절 발행기를 실행한다. PC에 같은 ROS 도메인을 설정한 뒤 위치·각도·높이 조건 하나당 새 파일 하나를 기록한다. 다음 좌표와 각도는 예시이므로 실제로 측정한 기준값으로 바꾼다. 기준을 모르면 해당 옵션을 생략한다.

```bash
python3 -m perception.measure record records/center-flat.jsonl --label center-flat \
  --xy-m 0.300 0.000 --yaw-deg 0 --duration-s 15
python3 -m perception.measure record records/gripper-approach.jsonl --label gripper-approach
python3 -m perception.measure summary records/center-flat.jsonl records/gripper-approach.jsonl \
  --csv records/vision-summary.csv
```

두 번째 명령은 Ctrl+C로 끝낸다. PC 기록 노드는 `config.yaml`의 관측 토픽을 구독하며 수신 콜백의 ROS 시각과 기록 시작 후 단조 시계 경과 시간을 붙인다. 토픽을 바꿀 때는 `--topic`을 쓴다. 각 JSONL에는 조건·원본 패킷·측정 종료 시점이 남고, 요약은 ROS 없이 실행된다. 매 실행마다 새 파일명을 쓴다.

JSON에는 무효 사유별 횟수와 무효 관측부터 다음 유효 관측까지의 구간도 나온다. 마지막 구간의 `recovered=false`는 기록 종료까지 복구를 관측하지 못했다는 뜻이다. 메시지가 완전히 끊긴 경우에는 첫 유효 관측까지의 시간, 연속 유효 관측 도착 간격, 마지막 유효 관측 이후의 시간을 확인한다. 유효 관측이 한 번도 없으면 기록 시간과 수신 건수를 확인한다.

| 출력 | 해석 |
|---|---|
| 위치·방향 | 정지 위치별 평균 XY(m), 실제 위치 대비 축별 편향(mm), 프레임별 거리 오차(mm), X·Y 모집단 표준편차(mm). yaw는 90° 주기 평균과 그 평균에 대한 최소 각도 차의 RMS(°). 유효 표본이 2개 미만이면 흔들림은 비워 둔다. 이동 중 회차는 가림과 지연 분석에 사용한다. |
| 지연 | 영상 헤더 → Jetson 처리 완료, 영상 헤더 → PC 기록 콜백, 연속 유효 관측 도착 간격을 ms로 요약한다. 각 항목의 표본 수·평균·95백분위·최댓값은 JSON에 있다. PC의 시간이 앞뒤 관계에 맞지 않으면 해당 PC 지연을 제외하고 `clock_order_errors`에 센다. 카메라의 노출 시각과 헤더 생성 시각은 사용하는 드라이버에서 확인한다. |
| 유효율·면적 | 무효 패킷은 로그에 남기고 위치 통계에서 제외한다. 유효율은 중복 순번과 카메라 단절 알림을 제외한 수신 관측 기준이다. 세션 안 순번 누락은 `missing_seq`에 표시된다. 작업판·알려진 높이별로 별도 기록한 윗면 면적(px²)을 비교한다. |

## 8 학습 전에 실물 제어부터 검증

### 8.1 C2 손목 방향과 제어점

**기기: Jetson·로봇·카메라 / 담당: 곽동헌·박한별**

기존 IK는 pitch만 읽고 wrist roll은 기존 값을 유지한다. `/g15/wrist_roll_target` (`std_msgs/Float32`, rad) 입력을 추가해 검증한 손목 목표를 사용하도록 수정한다. 새 목표를 받은 경우 IK 목표 버전도 갱신하여 다시 계산한다. 관절 제한을 검사하고 유효하지 않은 값은 거부한다.

큐브의 base_link yaw를 wrist roll에 바로 대입하지 않는다. 손목 pitch·팔 자세를 포함해 실제 그리퍼의 잡는 방향과 대응시키는 함수를 작성하고, 방향별 시험으로 확인한다. 목표 자세와 손목·그리퍼 입력을 같은 제어 주기의 한 명령으로 취급하며, 새 목표 적용 전에 필요한 입력이 유효한지 확인한다.

그리퍼 중심과 기존 `gripperframe`, moving tip의 위치 차이를 측정·계산한다. 큐브 중심에 잡는 중심을 맞추도록 IK 목표를 변환한다. 열고 닫을 때 움직이는 날끝을 고정 제어점처럼 사용하지 않는다.

### 8.2 목표점 도달성

제공 `joints.yaml`의 `pose_range_limit.X_LIMIT`은 [0.05, 0.35]다. 공식 목표 중심 X=0.39 m와 다르다. 이 제한을 사용하는 새 명령 생성기·기존 입력 코드를 확인하고, 실제 제어점 변환·관절 제한·자세를 검토한다. 숫자만 0.39 이상으로 늘리거나 한계를 우회하지 않는다.

시뮬레이션 및 낮은 속도의 실물 점검에서 시작 영역 중앙·모서리, 목표 영역 중심을 확인한다. 어려운 시작 위치를 학습 reset에서 빼는 대신 원인을 수정한다.

### 8.3 C3 수동 점검 실행기

PC의 `robot/control.py`를 작성한다. 다음 기능만 먼저 구현한다.

- 관절/FK/큐브 관측 수신과 출력.
- 현재 측정 자세를 최초 목표로 사용.
- 검증한 작은 이동 목표를 지정하고 명시적 실행 전에는 발행하지 않음.
- 목표를 반복 발행하되 stale 관측·IK 오류·중단 요청 시 정지·유지.
- 기본 모드는 dry-run이고 토크를 자동으로 켜지 않음.

높이·관절각은 장비에서 확인한 값으로 설정한다. 문서에는 임의의 토크 ON 이동 좌표를 제공하지 않는다.

**기기: Jetson J3 / C1·C2 구현 후**

```bash
ros2 run week06_ee_control ik_solver
```

**기기: WSL / C3 구현 후**

```bash
python3 -m robot.control --mode manual --config config.yaml --dry-run
```

dry-run은 실제 `/target_pose`, `/joint_targets`, gripper·손목 명령을 발행하지 않고, 계획한 값을 화면·로그에만 남긴다.

기본 설정으로 실행하면 관절·FK·큐브 수신값과 수신 후 경과 시간이 표시된다. 보정 후 수동 목표는 `--delta DX DY DZ`(m), `--roll-delta RAD`, `--grip hold|open|close`로 지정한다. 생략하면 현재 자세와 그리퍼 각도를 유지한다. 각 회차는 `/g15/start`로 시작하고 `ros2 service call /g15/stop std_srvs/srv/Trigger "{}"`로 중단할 수 있다. 수동 실물 모드는 최초 유지 목표를 IK가 수락한 뒤 이동 목표를 적용한다. `--record records/실험이름`을 주면 해당 폴더에 새 `control.jsonl`을 만든다.

PC는 목표 pose의 시각, Float32 손목값, 개폐 상태, 실측 그리퍼 목표각을 `/g15/command_cycle`(String JSON)로 묶는다. Jetson은 같은 시각의 pose와 같은 손목·개폐 입력이 도착하면 관절 6개의 목표를 한 번 발행한다. 결과는 `/g15/ik_status`에서 같은 시각으로 회신한다. 이 두 Topic은 패키지 내부 계약이다.

### 8.4 토크 ON 시험 절차

`robot/control.py`의 manual 모드에서 값 검증과 수신 준비를 마친 뒤 실제 출력을 허용하여 실행한다. 별도 시작 요청 전에는 현재 자세를 유지해야 한다. `--dry-run`과 `--real`은 동시에 선택할 수 없도록 구현한다.

```bash
python3 -m robot.control --mode manual --config config.yaml --real
```

명령 검증과 작업 반경 확인 후 **Jetson의 별도 터미널**에서 토크를 활성화한다.

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: true}"
```

다음 순서로 하나씩 확인한다.

1. 토크 ON 직후 현재 자세 유지.
2. 물체가 없는 위치에서 작은 XYZ 이동과 정지.
3. 그리퍼 개방·닫힘과 손목 방향.
4. 큐브 위 정렬 → 하강 → 닫기 → 상승.
5. 목표 영역 위 이동 → 하강 → 열기 → 그리퍼 분리.

집기 높이·운반 높이·놓기 높이·그리퍼 개방값·닫힘값·허용 오차를 기록한다. 잡은 큐브가 실제로 올라갔는지 관찰하고, 닫기 명령 성공이나 FK 높이만으로 집기 성공이라 하지 않는다.

시험 종료 시:

```bash
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool "{data: false}"
```

토크 OFF를 확인한 후 실행기를 종료한다. 드라이버 종료도 토크를 해제하므로, 팔 상태를 확인하며 종료한다.

### 8.5 목표 발행 주기

기존 IK는 0.25초보다 오래된 목표를 사용하지 않고, 드라이버는 300 ms 명령 단절 시 마지막 명령 자세를 유지한다. 정책 추론 주기와 목표 재발행 주기를 분리한다. 초기 목표 재발행은 25 Hz로 설계하되, 실제 측정값·지연을 확인한다.

오래된 명령에 새 timestamp만 붙여 무한히 재발행하지 않는다. 상위 상태·관측이 무효하면 검증된 유지 동작으로 전환하거나 목표 발행을 중단한다. 목표 단절 시의 hold는 토크 OFF와 다르다.

**완료 기준:** 학습 정책 없이도 구성 요소별로 물리적인 집기·놓기가 가능하고, 제어점·손목·높이·범위·주기 설정을 기록했다. 이는 기능 점검이며 최종 평가의 RL 정책을 대신하지 않는다.

### 8.6 실물 시험 전에 한꺼번에 확인할 항목

| 확인할 내용 | 코드에 반영할 곳 |
|---|---|
| 준비 자세의 관절 6개와 허용 오차, 빈 그리퍼 개방·닫힘각, 큐브를 잡았을 때 관절각 범위는 얼마인가? | `ready_joint_positions_rad`는 joints.yaml 순서. `joint_tolerance_rad`, `gripper_open_rad`, `gripper_closed_rad`, `grasp_gripper_range_rad` |
| 큐브를 잡아 들어 올렸을 때 잡는 중심과 영상에서 본 큐브 중심 사이의 XY 거리는 얼마인가? | 시뮬과 실물 어댑터를 비교해 정한 초기값은 10 mm다. 여러 위치에서 실제 파지 거리를 기록해 `real.grasp_xy_tolerance_m`을 조정한다. 접근 정밀도는 `control.xy_tolerance_m`로 따로 정한다. |
| 들림과 안착을 어느 높이에서 판정하는가? | 실측 작업면 `real.surface_z_m`을 기준으로 큐브 밑면이 `task.lift_min_height_m` 이상이고 파지가 확인되면 들림이다. 안착의 높이 조건은 작업면에서 ±`task.resting_tolerance_m` 이내다. |
| gripperframe에서 잡는 중심까지의 XYZ(m), 잡는 방향의 로컬 축, 사용할 pitch와 작업면 높이는 얼마인가? | `gripper_frame_to_grasp_center`, `wrist_yaw_mapping`(3성분 방향 벡터), `tool_pitch_rad`, `surface_z_m` |
| 접근·집기·운반·놓기 높이, XYZ 허용 오차, 한 번의 수동 이동·회전량, 정책 XY 이동 크기, 관측 만료 시간은 얼마인가? | `control`·`real`의 해당 null 값. 공식 시작 영역 모서리와 목표 중심에서 **변환된 gripperframe**의 도달성을 확인한다. 강의 X 상한은 0.35 m다. |
| 비전에서 큐브가 실제로 들리고 안착했다는 근거를 같은 영상 프레임으로 전달할 수 있는가? | 기본 JSON에 보정된 `bottom_z_m`(base_link 큐브 밑면 높이) 또는 `top_face_area_px2`를 추가한다. 후자는 수직 카메라에서 수평인 큐브 윗면의 가림 없는 면적이다. 테이블·기지 높이에서 잰 면적 두 개와 높이차를 `top_face_height_calibration`에 넣고 작업 범위에서 오차를 확인한다. 회전하는 bbox 면적은 쓸 수 없다. 가림·기울기·높이에 따른 XY 편향은 비전 담당자와 확인한다. |
| 최종 SAC ZIP, 대응 `config_resolved.yaml`, XY 오차 정규화는 무엇인가? | 정책 파일과 설정 스냅샷을 같은 폴더에 둔다. 공통 관측 함수는 XY 오차를 `error_scale_m`(양의 수 또는 XY 쌍)로 나누고 [-1,1]로 제한한다. |

## 9 프로젝트 코드와 설정 작성

### 9.1 세 사람의 최종 코드 구조

**신규 핵심 코드 5개이며, 전원은 자기 담당 폴더를 중심으로 구현한다.** 구조·개인 질의·인수인계 기준은 [README.md](../README.md)의 4~7절을 함께 확인한다.

```text
rl-cube-manipulation/
├── perception/                  박한별 · 인식 (Jetson)
│   ├── __init__.py              빈 패키지 표시 파일
│   └── vision.py                좌표 보정·방향·유효성·관측 발행
├── learning/                    이도헌 · 학습·평가 (WSL)
│   ├── __init__.py              빈 패키지 표시 파일
│   ├── env.py                   환경·관측·보상·성공 판정
│   ├── train.py                 기본형/개선형 SAC 학습
│   └── evaluate.py              검사·평가·비교·화면·영상
├── robot/                       곽동헌 · 제어 (WSL → Jetson)
│   ├── __init__.py              빈 패키지 표시 파일
│   └── control.py               공통 단계 제어·수동 점검·정책 실행
├── config.yaml                  공통 설정 한 파일
├── calibration.yaml             보정으로 얻은 값 (박한별)
├── requirements.txt           강의 PC 의존성 기준
├── models/                      제공 XML·mesh를 재사용/수정
│   ├── pickplace_scene.xml
│   ├── physicai_arm.xml
│   ├── robot.xml
│   └── assets/
├── runs/                        학습 모델·평가·영상 자동 생성
└── records/                     보정·실물·실패 기록
```

`__init__.py` 3개는 빈 패키지 표시 파일이다. 제공 ROS·YOLO 파일과 모델은 기존 위치를 유지한다. 핵심 코드를 담을 빈 파일만 만든 상태는 구현 완료가 아니다.

| 담당 | 이 실습서에서 주로 수행할 단계 | 완료 증거 |
|---|---|---|
| 박한별 | 6절 카메라·7절 좌표/방향, 14절 인식 연결 | 검증점 오차표·방향 사례·invalid 메시지 |
| 이도헌 | 9~13절 환경/학습/평가, 16절 영상 | 판정 검사·정책 2개·동일 조건 비교·10회 영상 |
| 곽동헌 | 4~5절 통신/기구학, 8절 제어, 14~15절 실물 | 도달성·단계 전환·입력 단절 처리·실물 기록 |

각자 수행한 함수 수정과 검증 결과를 README의 기여 표에 기록한다. 공통 환경 준비와 최종 패키징은 함께 한다.

### 9.2 TODO P1 설정 로딩

`learning/env.py`에 PC용 `load_config()`를 둔다. 학습·평가는 이를 사용하고, 실제 정책 실행에서도 같은 관측·행동 설정을 읽는다. 인식 파일은 `vision` 항목과 보정 파일만 읽어 Jetson에 PC 의존성이 생기지 않게 한다. 모든 상대 경로는 저장소 루트 기준으로 해석하고 `~`는 명시적으로 확장한다. 실제 적용한 설정을 실행 폴더에 저장한다.

`config.yaml`의 시작 템플릿은 다음과 같다. `null`은 8절의 점검 결과로 채울 필수 값이다. 코드에서 null을 임의의 0으로 바꾸지 말고 실행 전에 오류를 낸다.

```yaml
task:
  frame_id: base_link
  cube_size_m: 0.025
  spawn_x_m: [0.270, 0.330]
  spawn_y_m: [-0.060, 0.060]
  spawn_yaw_rad: [-3.141592653589793, 3.141592653589793]
  goal_center_xy_m: [0.390, 0.000]
  goal_side_m: 0.050
  time_limit_s: 30.0
  hold_time_s: 2.0
model:
  scene: models/pickplace_scene.xml
control:
  policy_period_s: 0.05
  real_publish_hz: 25.0
  action_scale_xy_m: null
  approach_height_m: null
  grasp_height_m: null
  transport_height_m: null
  place_height_m: null
  xy_tolerance_m: null
  z_tolerance_m: null
  gripper_open_rad: null
  gripper_closed_rad: null
observation:
  error_scale_m: null
  version: g15_xy_phase8_prev2_v1
```

`policy_period_s=0.05`는 개발 시작안이며 실측 주기가 아니다. 실물에서 실행 가능한지 확인한 뒤 확정한다. 높이는 모두 같은 제어점의 base_link 기준으로 정의하고 큐브 밑면 높이와 혼동하지 않는다.

`config.yaml`의 `real` 항목에는 PC 모델·Topic·관측 유효 기간·준비 자세·제어점·손목 대응을, `vision` 항목에는 Jetson 모델·보정 경로·인식 설정을 기록한다. `training`에는 SAC 설정, `reward`에는 기본 보상과 개선형의 급변 패널티 계수를 둔다. 위 YAML은 공통 부분의 시작 템플릿이며 해당 항목을 구현하며 추가한다. 기본형은 패널티 계수 0, 개선형은 설정한 계수를 적용한다. 다른 조건은 동일하게 유지한다.

### 9.3 공통 인터페이스

다음은 구현할 Python 인터페이스의 명세다. 함수 본문은 각 TODO에서 작성한다.

```text
PickPlaceEnv(config_path, render_mode=None)
  reset(seed=None, options=None) -> observation, info
  step(action) -> observation, reward, terminated, truncated, info
  render() -> RGB 이미지 또는 Viewer 갱신
  close() -> 렌더링 자원 해제

build_observation(stage, goal_error_xy, previous_action_xy, config) -> float32[12]
controller.update(observation_state, action_xy, dt) -> control_command, stage
success_tracker.update(cube_pose, contacts, gripper_state, sim_time) -> status
```

실제 구현에서는 위 명세의 이름과 반환값을 통일한다. 12차원 관측은 이동·집기 8단계의 one-hot 8개, 정규화한 XY 오차 2개, 직전 XY 행동 2개다. 이는 이 실습서에서 구체화한 설계이며 수업 원본 15차원 관측과 다르다.

단계 8개는 `APPROACH`, `ALIGN_DESCEND`, `CLOSE`, `LIFT`, `TRANSPORT`, `LOWER_RELEASE`, `RETREAT`, `HOLD`로 둔다. 준비·완료·실패는 실행 관리 상태로 구분하고, 종료 관측에는 마지막 유효 단계 표현을 유지한다.


함수의 소유권도 파일 구조와 맞춘다. `PickPlaceEnv`, `build_observation`, `SuccessTracker`, 보상 함수는 이도헌의 `learning/env.py`; `PhaseController.update`와 실물 실행은 곽동헌의 `robot/control.py`; 인식 패킷은 박한별의 `perception/observation.py`가 구성하고 `perception/vision.py`가 발행한다.

환경은 `robot.control.PhaseController`를 import해 사용한다. `control.py`의 ROS import·노드 생성은 실물 실행 함수 안으로 제한한다. 정책 실행 함수에서 `learning.env.build_observation`을 지연 import하고, 양쪽 모듈 import 시 환경이나 모터를 자동 시작하지 않는다. `PhaseController`는 ROS와 분리된 데이터 처리 클래스여야 한다. `__init__.py`도 비워 둔다. 이렇게 학습·실물의 단계 로직과 관측 순서를 공유한다.

`learning/evaluate.py`는 모드별 함수를 나누고 필요한 함수를 `main()`에서 선택한다. 검사·비교·영상에 필요 없는 모델이나 인자를 일괄 요구하지 않는다. 평가·영상은 학습 실행 폴더의 확정 설정을 읽고, 실물 정책은 모델의 관측·행동·공통 제어 설정과 현재 설정이 일치하는지 확인한다. Topic·장치 경로처럼 기기별로 다른 값은 분리해 검사한다.

### 9.4 PhaseController 환경 연결 계약

`robot/control.py`의 `PhaseController`, `ControllerConfig`, `ControllerState`, `ControlCommand`, `Phase`는 Python 표준 라이브러리만 사용한다. ROS 노드나 시뮬레이터를 시작하지 않으며, `learning/env.py`에서 `PhaseController`와 `ControllerState`를 import한 상태다. 환경 자체의 `reset/step`은 별도 구현해야 한다.

```python
from robot.control import ControllerConfig, ControllerState, PhaseController

# 아래 수치는 API 확인용 합성 예제이며 실물 보정값이 아니다.
controller = PhaseController(ControllerConfig(
    action_scale_xy_m=0.01,
    approach_height_m=0.12,
    grasp_height_m=0.02,
    transport_height_m=0.18,
    place_height_m=0.02,
    xy_tolerance_m=0.003,
    z_tolerance_m=0.003,
))
state = ControllerState(
    eef_position_m=(0.20, 0.0, 0.12),
    cube_position_m=(0.30, 0.0, 0.0125),
    cube_yaw_rad=0.0,
    gripper_yaw_rad=0.0,
    gripper_open=True,
)
command, phase = controller.update(state, action_xy=(0.5, -0.2), dt=0.0)
assert abs(command.target_position_m[0] - 0.205) < 1e-9
assert command.target_position_m[1:] == (-0.002, 0.12)
assert phase.name == 'APPROACH'
```

실제 환경에서는 `ControllerConfig(...)`에 임시 값을 고정하지 말고 YAML을 읽은 전체 dict로 `PhaseController(config)`를 만든다. `control`의 행동 크기·네 높이·XY/Z 허용 오차가 필수이며 null·NaN·잘못된 높이 관계·다른 단계 순서는 오류로 거부한다. 시뮬레이션 모델에서 검증한 값과 실물 보정값을 구분한다. `gripper_open_rad/closed_rad`는 어댑터가 Bool 명령을 actuator 값으로 변환할 때 사용한다.

| 인터페이스 | 의미 |
|---|---|
| `reset()` | 회차마다 APPROACH, 모든 타이머·행동 이력·들림 이력·종료 상태 초기화 |
| `update(state, action_xy, dt)` | 현재 관측과 이전 관측 이후 경과 시간을 반영해 다음 명령과 Phase 반환 |
| `stage` / `phase` | 동일한 IntEnum; int 값 0~7을 관측 one-hot에 사용 |
| `goal_xy(state)` | 현재 단계의 수평 목표; 보상 계산 시 전이 전 목표를 저장 |
| `previous_action_xy` | 직전에 실제 채택한 XY 행동; 새 단계 진입 시 0 |
| `elapsed_s`, `phase_elapsed_s`, `hold_elapsed_s` | 전체·현재 단계·최종 조건 연속 유지 시간 |
| `done`, `success`, `reason` | 종료 상태; 종료 뒤 update는 같은 종료 명령을 반환하며 reset이 필요 |

`ControllerState`의 위치는 모두 base_link의 m 단위다. `eef_position_m`은 실제 잡는 중심이며, yaw 두 값은 큐브와 그리퍼 잡는 방향이다. `grasp_yaw_rad` 출력을 wrist roll 관절값으로 직접 대입하지 않는다. 기존 IK와 제어점·손목 변환 어댑터가 필요하다.

다음 상태 값은 물리 엔진 또는 검증된 실물 관측으로 계산한다. 명령만 보고 성공 플래그를 만들지 않는다. NumPy scalar bool은 Python `bool`로 변환한다.

| 상태 필드 | True의 의미 |
|---|---|
| `gripper_open` | 실제 그리퍼가 완전히 개방됨 |
| `grasped` | 물체가 실제로 잡혀 있음; 닫힘 명령만으로 판정하지 않음 |
| `lifted` | 현재 잡힌 큐브 밑면이 작업면에서 실제 분리됨 |
| `released` | 물체가 그리퍼와 완전히 분리됨 |
| `supported` | 큐브가 작업면에 실제 안착함 |
| `bottom_inside` | 회전된 큐브 밑면 네 꼭짓점 모두 목표 사각형 안에 있음 |
| `valid` | 위치·방향·관련 상태가 유효하고 오래되지 않음 |
| `ik_valid` | 직전 명령의 IK/제한 검사가 통과함 |

`grasped/lifted/released/supported/bottom_inside`의 기본값은 False다. `valid/ik_valid`는 True가 기본이지만 어댑터에서 매번 갱신한다. 큐브 가림이나 오래된 입력은 `valid=False`로 명시한다. 누락된 좌표에 임의의 정상값을 채우지 않는다. 비정상 수치·크기 입력은 `ValueError`, 잘못된 상태 타입은 `TypeError`로 알린다.

단계 전환은 다음과 같다. 한 update에서 최대 한 단계만 이동한다.

| 현재 단계 | 명령과 다음 단계 조건 |
|---|---|
| APPROACH | SAC XY·접근 높이·열린 그리퍼. 실제 XY/Z·방향·개방 확인 후 ALIGN_DESCEND |
| ALIGN_DESCEND | 큐브 XY·잡기 높이·열린 그리퍼. 실제 위치·방향 확인 후 CLOSE |
| CLOSE | 잡기 위치 유지·닫기. 실제 잡힘과 개방 해제 확인 후 LIFT |
| LIFT | 잡은 XY 유지·운반 높이. 실제 큐브 들림과 높이 도달 확인 후 TRANSPORT |
| TRANSPORT | SAC XY·운반 높이·닫힘 유지. 실제 목표 XY/Z 도달 후 LOWER_RELEASE |
| LOWER_RELEASE | 먼저 닫은 채 놓기 높이 도달 → 열기 → 실제 해제 확인 후 RETREAT |
| RETREAT | 목표 XY에서 운반 높이로 후퇴·개방 유지. 실제 후퇴 위치 도달 후 HOLD |
| HOLD | 후퇴 위치·개방 유지. 실제 들림 이력 + 완전 해제 + 안착 + 밑면 전체 내부 조건을 연속 2초 확인 |

정사각형의 90도 대칭을 고려하여 현재 그리퍼 잡는 방향에서 가까운 동등 yaw를 명령한다. 잡기가 시작되면 방향을 고정한다. 관절 제한·IK 가능성은 어댑터가 검증한다.

**물리 시간과 행동 적용:** reset 직후 첫 상태는 `dt=0`으로 처리한다. 이후에는 새 관측마다 실제 `data.time` 차이(실물은 monotonic 시간 차이)를 정확히 한 번 전달한다. 제어기 호출만으로 물리 시간을 진행했다고 간주하지 않는다. 한 번의 제어 호출에서 만든 명령을 물리에 적용하고, 물리를 진행한 뒤 얻은 다음 관측에서 다음 호출을 한다. 같은 시간 구간을 두 번 더하거나, 단계 전환 중 물리 실행을 건너뛰지 않는다. 회차 종료 관측도 update로 처리하되 `command.done`이면 더 이상 물리를 진행하지 않는다.

입력 행동은 update **전** 단계에서 계산된 값이다. 전환된 호출에서는 이전 단계의 행동을 버린다. 접근·운반에서도 그 진입 호출은 0 행동이며 다음 호출부터 SAC를 적용한다. `command.policy_used`와 `command.applied_action_xy`를 보상 기록에 사용한다. 급변 패널티 계산에 쓸 이전 행동은 update **전에** 저장한다. 전환 호출·규칙 제어 구간에는 XY 급변 패널티를 적용하지 않는다.

`ControlCommand`의 `target_position_m`, `grasp_yaw_rad`, `gripper_open`을 어댑터에 전달한다. `enabled=False`이면 새 이동 명령을 적용하지 않는다. 성공·실패 종료에서는 measured pose와 현재 개방 상태를 담은 disabled 명령을 반환한다. 실물의 hold/토크 해제 절차는 별도 어댑터가 담당하며 실패했다고 자동 개방하지 않는다.

유지 시간은 실제 해제 후 RETREAT/HOLD에서 조건을 관찰한 첫 샘플부터 센다. 첫 유효 샘플 이전의 dt는 소급해 인정하지 않고, 하나라도 깨지면 0으로 초기화한다. 전체 제한 시간 정확히 끝에 2초가 충족되면 성공, 그보다 늦으면 실패다. 환경의 `SuccessTracker`는 들림·안착·네 꼭짓점 등 물리 근거를 계산해 이 상태로 전달하고, 제어기와 다른 조건으로 조기 성공 처리하지 않는다.

종료 사유는 `success`, `time_limit`, `phase_timeout:<단계>`, `invalid_observation`, `ik_failure`, `grasp_lost`, `invalid_initial_grasp`다. 시작부터 큐브를 잡고 있으면 개방 명령을 내리지 않고 실패로 종료한다. 모든 종료는 새 회차 reset 전까지 유지된다. Gymnasium에서는 시간 제한 사유는 `truncated`, 성공·관측/IK/잡기 실패는 `terminated`로 연결하고 `info`에 사유·단계·시간을 기록한다.

저장소 루트에서 NumPy·PyYAML 환경으로 `python3 -m unittest discover -s tests -v`를 실행한다. 합성 관측, FK·IK 왕복, 수동 시작·중단, 정책 출력과 실물 목표의 연결을 검사한다. ROS 통신·실물 검증은 5·8·14절을 따른다.

## 10 Advanced 시뮬레이션 환경 구현

**기기: WSL / 담당: 이도헌 / 로봇 연결 불필요**

### 10.1 TODO E1 물리 모델 변경

`push_scene.xml` 사본을 `pickplace_scene.xml`로 만들어 수정한다.

- 조작 큐브 1개는 freejoint·충돌·마찰·질량을 갖는 실제 물체로 유지한다.
- 목표 큐브 body를 제거하고 목표 사각형을 시각적으로 표시한다. 영역 표시가 새로운 물리 장애물이 되지 않게 한다.
- 코드에서 `target_cube_free` 등 제거한 물체의 ID를 찾는 부분도 함께 제거한다.
- 손목과 gripper actuator가 실제로 구동되고 큐브와 양쪽 손가락의 충돌이 계산되는지 확인한다.
- 큐브를 로봇에 강제로 붙이거나 위치를 순간 이동시키는 방식으로 집기 성공을 만들지 않는다.
- 실물과 같은 그리퍼 제어점·방향·관절 범위를 사용한다. 양쪽 모델의 프레임이 다르면 명시적인 변환을 둔다.

**완료 기준:** 큐브가 자유 물체이며 실제 손가락 접촉으로 잡고 떨어뜨릴 수 있는 장면이다. 손가락 충돌 형상이 부족하면 이를 먼저 수정한다.

### 10.2 TODO E2 reset

`env.py`에 `PickPlaceEnv`를 작성한다. 제공 코드의 `_place_cube`, 좌표 변환, 렌더러를 참고한다.

1. `super().reset(seed=seed)`로 환경 난수를 초기화한다.
2. `self.np_random`을 사용해 공식 X·Y·yaw를 뽑는다.
3. 큐브를 작업면 위에 두고 속도·회전속도를 초기화한다.
4. 로봇을 물체와 접촉하지 않은 빈 그리퍼 준비 자세로 둔다.
5. 이전 행동, 들어 올림 이력, 유지 타이머, 총 시간과 종료 사유를 초기화한다.
6. 초기 관측과 시작 배치를 info로 반환한다.

같은 seed의 시작 배치가 기본형·개선형에서 동일해야 한다. RGB 이미지의 난수와 로봇 배치 난수가 섞여 모델에 따라 시작 배치가 달라지지 않게 한다. 물체가 불가능한 초기 침투 상태인지 확인하되, 제어하기 어려운 공식 배치를 반복 추출로 제외하지 않는다.

### 10.3 TODO E3 action과 단계 제어

`action_space`는 float32의 `Box(-1, 1, shape=(2,))`로 만든다. `APPROACH`, `TRANSPORT`에서만 SAC XY 행동을 이동량으로 사용한다. 다른 단계에서는 정책 XY를 무시하고 공통 단계 제어기가 높이·손목·그리퍼를 제어한다. 무시된 행동에는 급변 패널티를 부여하지 않는다.

기존 예제의 고정 wrist/gripper 대입, 밀기용 Z clipping, 앞의 3개 관절만 사용하는 IK를 확인해 새 동작에 맞게 변경한다. 실제 하강·상승·운반에 필요한 자세를 해결할 수 있어야 한다.

제어 단계는 실제 관측으로 전환한다. 목표 메시지를 발행했다는 사실만으로 도달했다고 판단하지 않는다. 단계별 최대 대기시간을 설정하고 전체 30초가 지나면 종료한다.

### 10.4 TODO E4 성공 판정

`learning/env.py`의 `SuccessTracker`에서 과제 이력과 최종 상태를 관리한다.

- 잡은 큐브 밑면이 실제로 작업면에서 분리되었는지 확인하고 `lifted` 이력을 기록한다. 부동소수점 오차 수준의 높이 흔들림을 들어 올림으로 인정하지 않는다.
- 잡기·상승 과정과 최종 해제 상태를 구분한다. 단순 밀기 뒤 gripper를 열었다고 성공 처리하지 않는다.
- 목표 범위 X [0.365, 0.415], Y [−0.025, 0.025] 안에 밑면 네 꼭짓점이 모두 있는지 실제 물체 자세로 계산한다.
- 큐브가 작업면에 놓였는지 높이·자세·접촉으로 확인한다. 공중에서 그리퍼만 연 순간을 성공으로 세지 않는다.
- gripper가 완전히 해제되고 큐브를 붙잡지 않은 상태를 확인한다.
- 위 조건이 연속 2초 유지되면 성공이다. 중간에 조건이 깨지면 유지 시간을 0으로 만든다.

회전된 큐브의 월드 꼭짓점을 계산한 뒤 base_link로 변환한다. 중심점 거리만으로 판정하지 않는다. 처음에는 탑뷰와 측면 영상에서 코드 결과를 직접 대조한다.

### 10.5 TODO E5 물리 시간과 종료

시뮬레이션의 기준 시각은 `data.time`이다. 렌더링 속도나 실제 PC 실행 시간으로 제한을 계산하지 않는다. 제어 단계가 몇 번 바뀌든 물리 시간을 실제로 진행한다.

| 상황 | 반환값 |
|---|---|
| 공식 전체 성공, 30초 이내 | terminated=True, truncated=False, success=True |
| 물체 이탈·복구 불가능한 실패 | terminated=True, truncated=False, success=False |
| 성공 없이 30초 도달 | terminated=False, truncated=True, success=False |
| 진행 중 | 두 종료값 False |

30초 이후의 성공은 인정하지 않는다. 경계 시각을 같은 규칙으로 처리한다. 성공·실패가 동시에 감지되면 물리 조건을 다시 검사해 실패와 성공의 우선순위를 명시한다.

원본의 180 Step을 유지하지 않는다. 예를 들어 물리 timestep 0.002초, frame_skip 25이면 한 제어 Step은 0.05초지만, 실제 진행한 `data.time`을 기준으로 한다. 원본처럼 접촉을 감지해 물리 substep을 조기에 끊는 코드는 Advanced 성공 조건에 맞게 변경한다.

### 10.6 TODO E6 info 기록

각 Step의 info에는 적어도 다음을 포함한다.

```text
stage, elapsed_s, success, termination_reason,
initial_x_m, initial_y_m, initial_yaw_rad,
cube_position_m, cube_yaw_rad, eef_position_m,
lifted, released, bottom_inside, supported, hold_elapsed_s,
action_xy, previous_action_xy, reward_terms, ik_rejected
```

`supported`는 실제 작업면 안착 여부다. 프레임·단위가 다른 위치를 같은 키로 사용하지 않는다.

## 11 환경과 성공 판정 검사

### 11.1 문법과 Gymnasium API

**기기: WSL / E1~E6 구현 후**

```bash
cd ~/term_project
python3 -m compileall -q perception learning robot
python3 - <<'PY'
import numpy as np
from stable_baselines3.common.env_checker import check_env
from learning.env import PickPlaceEnv
env = PickPlaceEnv(config_path='config.yaml')
try:
    check_env(env, warn=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (2,)
    result = env.step(np.zeros(2, dtype=np.float32))
    assert len(result) == 5
    print('API and shape OK', info)
finally:
    env.close()
PY
```

이 검사는 정책 성능이나 성공 판정의 정확성까지 보장하지 않는다.

### 11.2 판정 회귀 검사 작성

`learning/evaluate.py`의 check 모드에 `--check-success` 옵션을 구현한다. 아래 합성 사례와 실제 물리 재생 사례를 검사한다. 합성 상태를 사용하는 테스트는 판정 함수 확인용이며 제출 회차와 분리한다.

| 사례 | 기대 결과 |
|---|---|
| 중심은 영역 안, 한 꼭짓점은 밖 | 실패·진행 중, 전체 성공 아님 |
| 큐브가 영역 안이지만 아직 잡고 있음 | 전체 성공 아님 |
| 밀어서 목표에 왔고 들어 올림 이력 없음 | 전체 성공 아님 |
| 해제 후 공중에 떠 있음 | 전체 성공 아님 |
| 올바른 상태 1.9초 유지 | 아직 성공 아님 |
| 1초 유지 후 이탈, 다시 1.5초 유지 | 아직 성공 아님 |
| 정상 집기·운반·해제·안착 후 연속 2초, 총 30초 이내 | 성공 |
| 유지 완료 시각이 30초 초과 | 실패·시간 초과 |

### 11.3 랜덤 배치와 Viewer

**기기: WSL / 검사 모듈 구현 후**

```bash
python3 -m learning.evaluate --mode check --config config.yaml --check-success
python3 -m learning.evaluate --mode view --config config.yaml --seed 0
```

`visualize`의 모델 미지정 모드는 초기 장면 확인용으로 구현한다. 종료 키 Q·창 닫기 시 `close()`를 호출한다. 관측점과 그리퍼 제어점을 표시해 영상에서 구분한다.

**완료 기준:** 12차원/2차원 API, 재현되는 시작 배치, 거짓 성공 배제, 시간 규칙을 확인한 뒤 학습으로 넘어간다.

## 12 보상과 학습 코드

### 12.1 TODO R1 기본 보상

기본형은 현재 단계의 수평 목적지 접근과 전체 성공을 보상한다. 시작안은 다음과 같다.

```text
r_base = w_progress × (d_before − d_after)
         + success_bonus × I_success
         − failure_penalty × I_failure
```

거리 비교는 전이 시작 시 정한 **동일한 목적지**로 수행한다. 접근에서 운반으로 바뀔 때 목표점 변경 자체가 보상 증가·감소로 섞이지 않게 한다. 성공 보너스는 최종 유지 완료에만 한 번 부여한다. 실패·시간 초과에 어떤 항목을 적용하는지 기록한다.

### 12.2 TODO R2 급변 패널티

```text
r_smooth = r_base − lambda × sum((action_xy − previous_action_xy)²)
```

정책을 사용하는 이동 구간에서만 계산한다. 각 이동 구간 시작 시 previous_action을 0으로 초기화한다. 같은 규칙을 관측 구성과 비교 지표에 사용한다. 단계 제어기가 만든 높이·그리퍼 명령을 이 XY 패널티에 섞지 않는다.

기본형과 개선형은 관측·행동·네트워크·제어 제한·학습량이 같아야 한다. 보상 함수는 `(total_reward, reward_terms)`를 반환하고 total이 terms의 합인지 검사한다. λ는 개발용 배치에서 조정한다. 값의 변경은 두 모델의 최종 비교 전에 마친다.

### 12.3 TODO T1 학습 설정

`config.yaml`의 `training`, `reward` 항목을 읽고 `--variant baseline|smooth`로 보상 차이만 선택한다. 초기 학습 조건은 수업 예제를 참고해 다음으로 시작할 수 있다. Advanced에서 충분하다는 보장은 없으므로 실패 양상에 따라 학습량을 늘리되 두 모델의 예산은 맞춘다.

| 설정 | 시작값 |
|---|---:|
| 알고리즘 | SAC, MlpPolicy |
| learning_rate | 0.0003 |
| learning_starts | 5000 |
| buffer_size | 60000 |
| batch_size | 256 |
| gamma | 0.99 |
| tau | 0.005 |
| ent_coef | auto_0.1 |
| 네트워크 | [128, 128] |
| 초기 학습 예산 | 60000 Step |
| CPU threads | 1 |

비교용 본 학습에서는 조기 종료를 끄거나 두 모델의 실제 수행 Step이 같은 조건을 확보한다. policy zip뿐 아니라 환경 버전, 관측 순서, 정규화·행동 크기, task·보상 설정도 저장한다.

### 12.4 TODO T2 train 명령 계약

`train.py`에서 argparse로 다음 옵션을 구현한다.

```text
--config 설정경로
--variant baseline 또는 smooth
--run-name 결과폴더이름
--steps 전체Step
--seed 학습seed
--device cpu
--threads 1
```

SAC 생성 → learn → save를 연결한다. 저장 위치는 `runs/<run-name>/`으로 통일하고 기존 폴더가 있으면 자동 삭제하지 말고 중단한다. 새 이름으로 재실행한다.

학습 환경의 reset seed는 학습용으로 사용하고, 평가 seed 0~9를 reset마다 강제로 반복하지 않는다. 매회 reset에서 같은 seed를 다시 넣어 배치가 고정되지 않는지 확인한다.

각 실행의 최소 결과:

```text
runs/<run-name>/
├── policy_final.zip
├── config_resolved.yaml
├── metrics.json
└── training_log.csv
```

### 12.5 짧은 연결 확인 학습

**기기: WSL / 학습 코드 구현 후**

```bash
python3 -m learning.train --config config.yaml --variant baseline \
  --run-name smoke_v1 --steps 5200 --seed 12 --device cpu --threads 1
```

5,000 Step의 초기 탐색 이후 실제 gradient update가 일어났는지, 모델이 저장되는지 확인한다. 이 짧은 실행의 성공률을 최종 성능으로 평가하지 않는다. 수업 자료의 약 10분 학습 시간은 다른 과제 결과이므로 이번 환경의 소요 시간을 별도로 측정한다.

### 12.6 본 학습

**기기: WSL / 짧은 실행 정상 종료 후**

```bash
python3 -m learning.train --config config.yaml --variant baseline \
  --run-name baseline_v1 --steps 60000 --seed 12 --device cpu --threads 1
python3 -m learning.train --config config.yaml --variant smooth \
  --run-name smooth_v1 --steps 60000 --seed 12 --device cpu --threads 1
```

두 명령은 순차적으로 실행한다. 양쪽 task 설정의 차이가 없는지 확인한다. 높은 Return에도 접근만 하거나 목표에서 멈추면 단계 전환과 성공 보상을 점검한다.

**완료 기준:** 실제 학습된 모델 2개, 같은 학습 예산, 모델별 설정·로그가 있다.

## 13 동일 조건 평가와 비교

### 13.1 TODO Q1 evaluate

`learning/evaluate.py`에 `--mode check|view|evaluate|compare|video`를 구현한다. evaluate·video는 `--run`, `--seeds`, `--output`, compare는 `--baseline`, `--improved`, `--output`, check는 `--config`, `--check-success`, view는 `--config`, `--seed`를 받는다. 각 모드에서 필요한 인자만 검사한다. `--seeds`는 `nargs='+'` 정수 목록으로 받고 각 seed마다 한 회차를 수행한다. 저장 모델을 `SAC.load`로 로드하고 `predict(obs, deterministic=True)`의 첫 반환값을 step에 넣는다.

평가에서는 가중치를 갱신하지 않는다. 회차 종료 후 reset하고 시작 배치·성공·종료 사유·물리 시간·단계별 시간을 기록한다.

```text
trial,seed,initial_x_m,initial_y_m,initial_yaw_rad,
success,termination_reason,elapsed_s,last_stage,
mean_action_change,ik_reject_count
```

### 13.2 개발용 평가

**기기: WSL / 평가 구현 후**

```bash
python3 -m learning.evaluate --mode evaluate --run baseline_v1 \
  --seeds 100 101 102 103 104 105 106 107 108 109 \
  --output runs/baseline_v1/eval_dev
python3 -m learning.evaluate --mode evaluate --run smooth_v1 \
  --seeds 100 101 102 103 104 105 106 107 108 109 \
  --output runs/smooth_v1/eval_dev
```

출력 폴더에 `trials.csv`, `summary.json`, 필요한 Step 로그를 저장한다. 생성된 결과를 수기로 성공으로 바꾸지 않는다.

### 13.3 제안서의 10개 배치 비교

설정 조정을 마친 뒤 Seed 0~9에서 두 정책을 비교한다.

```bash
python3 -m learning.evaluate --mode evaluate --run baseline_v1 \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/baseline_v1/eval_compare
python3 -m learning.evaluate --mode evaluate --run smooth_v1 \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/smooth_v1/eval_compare
```

`learning/evaluate.py`의 compare 모드는 두 trials.csv를 읽고 seed별 초기 X·Y·yaw가 같은지 먼저 검사하도록 구현한다. 비교할 공통 task·제어 설정도 확인한다.

```bash
python3 -m learning.evaluate --mode compare \
  --baseline runs/baseline_v1/eval_compare/trials.csv \
  --improved runs/smooth_v1/eval_compare/trials.csv \
  --output records/comparison
```

최종 선택은 성공 횟수를 우선하고 같으면 평균 행동 변화량이 작은 모델을 선택한다. 동작 시간과 실물 수행도 함께 확인한다. 조기 실패나 정지 때문에 행동 변화량이 작아진 경우를 개선이라고 설명하지 않는다.

Seed 0~9가 모델 선택에 사용되었다면 보고서에 그 사실을 쓴다. 선택 후 설정을 고정하여 공식 제출용 10회 영상을 별도로 촬영한다. 최종 결과를 독립적인 미관측 배치 일반화 성능이라고 확대하지 않는다.

**완료 기준:** 같은 조건의 두 결과, 실제 측정 비교표, 선택 이유가 있다. 개선형이 더 나쁘면 기본형을 선택해도 된다.

## 14 PC 정책과 실제 로봇 연결

### 14.1 D1 control의 policy 모드

**기기: WSL / 담당: 이도헌·곽동헌**

`robot/control.py`의 policy 모드는 다음 연결을 구현한다.

| 입력·출력 | Topic 또는 파일 | 내용 |
|---|---|---|
| 입력 | `/joint_states` | 실측 관절값 |
| 입력 | `/ee_pose` | FK 그리퍼 프레임; 잡는 중심으로 변환 |
| 입력 | `/g15/cube_observation` | 유효성·시각·큐브 XY·방향 |
| 입력 | `policy_final.zip`와 대응 설정 | 최종 SAC 모델·관측 계약 |
| 출력 | `/target_pose` | base_link 기준 EEF 목표, 유효한 quaternion |
| 출력 | `/gripper_open` | 단계별 개방 여부 |
| 출력 | `/g15/wrist_roll_target` | 검증한 손목 목표 rad |
| 출력 | `/g15/status` | 단계·시간·유효성·종료 사유 |

실행 모드 `--mode manual|policy`를 구현하며 기본 출력은 dry-run이다. manual은 관측·작은 목표 점검, policy는 모델 추론을 실행한다. `--dry-run`과 `--real`은 상호 배타적이며 둘 다 생략하면 dry-run이다. policy의 `--model`은 필수다. `--config`, `--model`, `--dry-run`, `--real`, `--record` 옵션을 구현한다. 실제 실행도 별도의 `/g15/start` Trigger Service를 요청받은 후 시작하도록 한다. 시작 요청은 모델·관측·관절·준비 자세가 유효할 때만 성공 응답한다.

실물에서는 모든 대기·추론·통신 시간을 포함하는 monotonic 경과 시간으로 30초를 잰다. `use_sim_time`이나 PC 부하로 제한 시간이 멈추지 않게 한다. 최종 2초 유지도 그 안에 포함한다.

시뮬레이션과 같은 `learning/env.py`의 `build_observation()`, `robot/control.py`의 `PhaseController`, action scale을 사용한다. 실제 관측으로 제공할 수 없는 MuJoCo 내부 상태를 정책에 넣지 않는다. 새 관측이 없으면 유효 기간 뒤 유지·중단하고 이유를 남긴다.

### 14.2 잡기 확인의 실물 한계

상단 카메라의 2D 중심만으로 큐브의 정확한 높이를 측정했다고 주장하지 않는다. 제어기는 그리퍼 상태·상승 중 큐브 동반 움직임·가림 상태를 이용한 검증된 상태 추정을 사용한다. 근거가 부족하면 확인 불가 상태와 중단 규칙을 둔다. 실물 실제 성공은 현장 관찰로 판정한다.

초기 실물 시험에서 큐브가 들리는 모습과 상태 추정이 일치하는지 확인한다. 들림 판별이 어려우면 기존 카메라의 관측 위치나 확인 방식을 개선하고 해당 보정을 다시 수행한다. 자동으로 완벽한 3D 관측이 된다고 가정하지 않는다.

### 14.3 실행 터미널 배치

각 터미널에서 해당 기기의 ROS·venv·overlay·Domain 설정을 먼저 적용한다.

| 터미널 | 기기 | 실행할 작업 |
|---|---|---|
| J1 | Jetson | `arm_driver` |
| J2 | Jetson | `fk_solver` |
| J3 | Jetson | 수정한 `ik_solver` |
| J4 | Jetson 비전 venv | 카메라·YOLO Launch |
| J5 | Jetson 비전 환경 | `python3 -m perception.vision` |
| J6 | Jetson | 상태 확인·토크 해제 대기 |
| P1 | WSL PC venv | `python3 -m robot.control --mode policy` |
| P2 | WSL | Topic 상태·시작 서비스 호출 |

처음에는 개별 터미널로 오류 위치를 확인한다. 정상 연결 후 필요하면 같은 노드 구성의 Launch로 묶는다. 노드를 중복 실행하지 않는다.

### 14.4 dry-run

**기기: WSL / D1 구현 후 / 아래 모델은 실제 선택 결과에 맞게 변경**

```bash
python3 -m robot.control --mode policy --config config.yaml \
  --model runs/baseline_v1/policy_final.zip --dry-run \
  --record records/dryrun_01
```

큐브를 움직였을 때 목적지와 단계 입력, 정책 행동 방향이 맞는지 확인한다. dry-run은 모터 목표를 발행하지 않는다. 실제 움직임이 없으므로 전체 과제 성공이 나오는 검사가 아니다.

### 14.5 실제 한 회차

dry-run을 종료한 뒤 실제 모드로 실행한다.

```bash
python3 -m robot.control --mode policy --config config.yaml \
  --model runs/baseline_v1/policy_final.zip --real \
  --record records/real_01
```

초기에는 빈 그리퍼 준비 자세를 확인하고 토크 ON 후 현재 자세를 유지한다. 관측과 모든 입력이 정상인지 확인한 다음 시작 신호를 보낸다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger "{}"
```

`/g15/start`는 새로 구현한 Service다. 생성 전에는 호출해도 동작하지 않는다. 서비스 수신 시각을 회차 시작으로 삼고 외부 검사 시작 신호와 일치하도록 운용한다.

종료·시간 초과 시 결과를 저장한다. 회차 중 모델이나 파라미터를 바꾸거나 사람이 큐브를 보정하지 않는다. Trial 사이의 초기 배치 복원만 수행한다.

**완료 기준:** 로드한 정책의 출력이 실제 수평 명령에 연결되고, 처음부터 해제까지 자율 수행된다. 단순히 시뮬레이션 정책 파일만 저장되어 있는 상태는 완료가 아니다.

## 15 실물 4회 예행과 최종 설정 고정

**기기: 전체 장비 / 담당: 전원**

팀원 한 명이 시작 영역 안의 위치·방향을 지정하고, 제어 담당자가 유리한 배치를 고르지 않게 한다. 최종 정책·설정을 고정한 채 4회 수행한다.

| 내부 기록 | 내용 |
|---|---|
| trial·시작 배치 | 회차와 X·Y·yaw |
| 도달 단계·성공 | 실제 집기·상승·운반·해제·유지 확인 |
| 완성도 /5 | 공식 전체 조건 충족 여부 |
| 안정성 /3 | 진동·재접근·반복 충돌·물체 이탈 |
| 관측 대응 /2 | 위치·방향·접촉 후 변화 대응 |
| 근거 | 영상·관절·단계·오류 로그 |

내부 점수는 연습용이며 실제 점수는 평가자가 결정한다. 상위 3회의 합계를 보되 낮은 1회도 삭제하지 않는다. 실물 결과표·영상은 별도 필수 제출물이 아니다.

문제 수정 후에는 새로운 버전의 정책·설정과 영향을 받은 검증을 남긴다. 테스트되지 않은 수정본을 최종본으로 이름만 바꾸지 않는다.

### 실패 기록 양식

```text
날짜 / 담당자 / 코드·정책 버전:
발생 단계와 현상:
관측한 로그·영상:
원인 가설과 확인 방법:
수정한 내용:
동일 조건의 수정 전후 결과:
남은 한계:
```

## 16 시뮬레이션 영상 작성

### 16.1 TODO S1 evaluate의 video 모드

**기기: WSL / 담당: 이도헌**

`learning/evaluate.py`의 video 모드는 최종 정책·설정을 불러와 Seed 0~9의 모든 회차를 실행하고 영상 하나로 저장한다. 탑뷰·측면을 함께 사용하거나 장면이 충분히 보이는 시점을 사용한다.

- 회차 시작부터 종료까지 성공·실패를 모두 포함한다.
- 회차 번호, Seed, 물리 경과 시간, 현재 단계, 종료 결과를 표시한다.
- 마지막에 10개 회차의 성공 여부와 전체 성공률을 표시한다.
- 회차 내부 편집·배속은 하지 않는다. 회차 사이 초기화 구간만 줄인다.
- 성공 판정 로그와 영상의 실제 집기·들어 올림·안착·해제를 대조한다.

학습 시뮬레이션을 빠르게 계산하는 것과 제출 영상 배속은 다르다. 오프라인으로 빠르게 렌더링해도 영상 재생 시간은 물리 시간과 1:1이 되게 프레임·FPS를 구성한다. 0.05초마다 프레임을 기록한다면 기본 20 FPS이며, 조기 종료 substep 등 가변 간격은 시간에 맞춰 처리한다.

**영상 구현 후 실행 예시:**

```bash
python3 -m learning.evaluate --mode video --run baseline_v1 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --output runs/baseline_v1/submission_simulation.mp4
```

`baseline_v1`은 실제 최종 선택 모델로 바꾼다. 영상 인코딩이 실패하거나 큐브가 가려진 회차가 있으면 성공률을 바꾸지 말고 동일 설정으로 기록 과정을 고친다.

**완료 기준:** 한 개의 영상에서 10회 전체와 결과를 확인할 수 있고, 물리 시간·재생 시간이 일치한다.

## 17 제출물 패키징과 재실행

### 17.1 제출 폴더 구성

**기기: WSL·Jetson → Windows / 담당: 전원**

최종본은 다음 구조로 모은다. 두 기기의 코드·설정이 다르면 각각 포함한다. 원본 자료 전체나 venv를 무작정 압축하지 않는다.

```text
delivery/g15_submission/
├── README.md
├── docs/practice.md
├── perception/
├── learning/
├── robot/
├── config.yaml
├── calibration.yaml
├── requirements.txt
├── models/
├── policies/                    최종 정책과 확정 설정
├── ros2_ws/src/                 Jetson 제어 패키지
├── vision/                      Jetson 인식 코드·모델·설정
├── results/                     평가·비교·환경 버전
└── MANIFEST.sha256
```

최종 README에는 실제 완성된 실행 명령과 최종 모델·설정 경로를 적는다. 이 문서의 ‘구현 예정’ 표시를 단순 삭제하는 대신 코드와 맞춰 갱신한다. 본 학습을 다시 해야만 실행할 수 있게 만들지 않는다.

PC 환경 버전 기록:

```bash
python3 -m pip freeze > records/pc_environment_versions.txt
```

Jetson 비전 터미널에서도 별도 버전 파일을 남긴다. PC용 freeze 파일을 Jetson에 그대로 설치하지 않는다.

### 17.2 사본에서 해시와 ZIP 생성

아래 명령은 `delivery/g15_submission`에 최종 파일을 직접 모은 **후에만** 실행한다. 비어 있는 폴더를 제출하지 않는다. 기존 압축파일이 있으면 생성에 실패하도록 하여 덮어쓰지 않는다.

```bash
cd ~/term_project
python3 - <<'PY'
from pathlib import Path
import hashlib, zipfile
root = Path('delivery/g15_submission').resolve()
assert (root / 'README.md').is_file(), '최종 README 필요'
assert (root / 'policy/policy_final.zip').is_file(), '최종 정책 필요'
files = sorted(p for p in root.rglob('*') if p.is_file()
               and p.name != 'MANIFEST.sha256')
rows = []
for path in files:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows.append(f'{digest}  {path.relative_to(root).as_posix()}')
(root / 'MANIFEST.sha256').write_text('\n'.join(rows) + '\n', encoding='utf-8')
archive = root.parent / 'g15_source_v1.zip'
with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
    for path in sorted(root.rglob('*')):
        if path.is_file():
            z.write(path, path.relative_to(root.parent))
print(archive)
PY
```

이 스크립트는 기본 파일 존재와 압축 생성만 확인한다. 재실행 가능성은 다음 단계에서 별도로 검증한다.

### 17.3 다른 팀원이 재실행

1. 새로운 폴더에 제출용 ZIP을 푼다.
2. README에 적힌 환경과 경로로 최종 정책을 불러온다.
3. 최소 한 회차 실행 후 최종 10회 평가도 재현되는지 확인한다.
4. 코드의 개인 PC 절대 경로, 누락된 STL·모델·보정값·설정을 확인한다.
5. 최종 영상·보고서의 정책 버전과 제출 ZIP의 버전이 같은지 확인한다.

공식 제출물은 **소스코드 ZIP, 보고서 PDF, 시뮬레이션 영상 1개**다. 보고서에는 Task·설계, 10회 시험, 비교실험, 문제 해결·한계, 팀원별 기여표를 포함한다.

## 18 종료와 백업

**실물 종료 순서:** 회차 종료 또는 중단 → 상태 기록 → 안전한 자세 확인 → 토크 OFF 확인 → 정책·IK·FK·드라이버 종료 → 카메라·비전 종료.

토크 OFF 확인 없이 드라이버를 먼저 종료하지 않는다. 단, 위험 상황에서는 준비한 중단 수단을 즉시 사용하고 회차를 중단으로 기록한다.

공용 장비를 떠나기 전에 코드·정책·보정값·설정·실험 결과를 개인 저장소에 복사하고, 복사본의 파일 개수·주요 모델 해시를 확인한다. 이 프로젝트 안내서에는 자료 자동 삭제 명령을 넣지 않는다. 공용 장비 정리는 조교의 해당 프로젝트 지침에 맞춰 백업 후 수행한다.

## 19 증상별 문제 해결

| 증상 | 먼저 확인할 것 | 다음 조치 |
|---|---|---|
| PC에서 rclpy import 실패 | ROS setup, 시스템 Python과 venv | 올바른 Python으로 환경 재확인 |
| Jetson CUDA가 사라짐 | PC용 torch 설치 여부·활성 venv | 기존 Jetson NVIDIA 환경 복구 절차 확인 |
| Ping은 되지만 Topic이 안 보임 | Domain·RMW·LOCALHOST·DDS 네트워크 | 양방향 문자열 테스트부터 재확인 |
| Topic은 보이지만 데이터 없음 | Publisher/Subscriber QoS | `ros2 topic info --verbose`로 호환성 확인 |
| Package 경로가 이전 week6 | source한 overlay 순서 | 프로젝트 install/setup을 마지막에 적용 |
| 시리얼 포트 사용 실패 | 중복 드라이버·장치·권한 | 중복 실행 제거, 실제 장치 확인 |
| 카메라가 열리지 않음 | 수집 도구·라이브·ROS 중복 점유 | 카메라 사용자 하나만 유지 |
| 모델 파일 없음 | 팀 학습 모델과 기본 가중치 혼동 | .pt와 대응 .vision.json 경로 확인 |
| 큐브 옆을 집음 | 픽셀/로봇 좌표·높이 편향·제어점 | 오차표로 보정 원인 분리 |
| 큐브 회전에 대응 못함 | yaw→손목 변환·IK roll 유지 | C2 구현과 방향별 실물 시험 |
| 목표점으로 가지 못함 | X=0.35 제한·제어점·IK 도달성 | 제한 사용 위치·자세·프레임 확인 |
| 목표 한 번 발행 후 멈춤 | IK 0.25초·driver 300 ms timeout | 유효 관측 아래 목표 재발행 구조 확인 |
| 두 큐브 ID 오류 | 모델 삭제 후 기존 env 참조 | target cube 관련 ID·관측·보상 제거 |
| 큐브가 안 잡힘 | 손가락 충돌·마찰·개방폭·집기 높이 | 학습보다 물리 집기 기능부터 점검 |
| 성공이 너무 빨리 나옴 | 원본 contact 종료·중심만 판정 | 들어 올림·해제·안착·4꼭짓점·2초 검사 |
| 움직임이 없어도 Return 높음 | 보상 항목·단계 변화·종료 보너스 | 실제 성공·영상과 함께 분석 |
| 급변 패널티 모델이 너무 느림 | λ·이동량·단계 대기 시간 | 개발 조건에서 조정 후 동일 예산 재비교 |
| 정책 로딩 시 shape 불일치 | 원본 15/3 모델과 새 12/2 환경 | 새 환경에서 학습한 대응 정책 사용 |
| `[구현 후]` 모듈 없음 | 해당 TODO 파일·CLI 작성 여부 | 새 모듈 구현 후 다시 실행 |
| 영상 시간이 너무 짧음 | frame 간격과 FPS | 물리 시간과 재생 시간 1:1 검증 |
| 보고서 성공률과 영상이 다름 | 최종 정책·설정·회차 누락 | 같은 버전의 전체 결과로 정리 |

## 20 완료 체크리스트

### 장비와 환경

- [ ] Windows·WSL·Jetson 명령을 구분해 실행했다.
- [ ] 원본 강의 코드와 프로젝트 수정본을 분리했다.
- [ ] PC 학습 venv와 Jetson CUDA 환경을 구분했다.
- [ ] Domain 15에서 PC–Jetson 양방향 통신을 확인했다.
- [ ] 토크 OFF 상태에서 실제 관절값과 FK 위치를 수신했다.

### 인식과 제어

- [ ] 배정 큐브의 검출·미검출·시각을 확인했다.
- [ ] 영상→로봇 좌표 검증 오차를 기록했다.
- [ ] 큐브 방향과 손목 목표를 연결했다.
- [ ] 그리퍼 프레임과 잡는 중심의 차이를 보정했다.
- [ ] 시작 영역과 목표 영역에서 집기·놓기의 도달성을 확인했다.
- [ ] 오래된 관측·IK 실패·명령 단절 처리를 확인했다.

### 환경과 학습

- [ ] 무작위 시작 배치와 빈 그리퍼 시작 조건을 적용했다.
- [ ] 12차원 관측·2차원 행동의 정의를 실물과 공유한다.
- [ ] 실제 들어 올림·완전 해제·안착·밑면 전체·2초 유지·총 30초를 검사한다.
- [ ] 짧은 학습에서 갱신·저장·로드를 확인했다.
- [ ] 동일 학습량과 배치로 기본형·개선형을 비교했다.
- [ ] 성공 횟수와 평균 행동 변화량을 실제 결과로 기록했다.

### 실물과 제출

- [ ] SAC 출력이 실제 로봇 명령에 연결된다.
- [ ] 최종 정책·설정으로 실물 4회를 예행했다.
- [ ] 성공·실패를 포함한 Seed 0~9의 전체 영상을 만들었다.
- [ ] 회차 내부 편집·배속 없이 시간을 표시했다.
- [ ] 보고서에 설계·비교·원인/수정/전후 결과·기여표가 있다.
- [ ] 다른 팀원이 최종 ZIP으로 실행해 보았다.
- [ ] 원본·코드·모델·보정값·결과를 백업했다.

## 21 일정과 원본 근거

| 기한 | 우선 완료할 실습 |
|---|---|
| 12월 2~4일 | 1~5절 환경·자료·통신, 환경 코드 초안 |
| 12월 5일 | 6~8절 실물 인식·보정·집기·높이·도달성 |
| 12월 6~9일 | 9~12절 환경 판정·기본형 학습 |
| 12월 10일 | 14절 초기 정책 실물 연결·실패 기록 |
| 12월 11~17일 | 12~14절 개선형·비교·통합 수정 |
| 12월 18일 | 15절 실물 4회 예행·최종 후보 확정 |
| 12월 19~20일 | 16~17절 촬영·보고서·재실행 |
| 12월 21일 | 실물 검사와 개인 질의응답 |

날짜는 2026년 기준이다. 평가안에 기재된 수요일 분반 실습실 배정일은 12월 5·10·18일 낮 12시부터다. 사용 전 대표의 조교 보고, 종료 시간·검사 시간의 별도 안내를 따른다.

원본 기준:

- `TERM_PROJECT.pdf` 1~4쪽: 시작·성공·시험 조건, 4~6쪽: 채점, 6~8쪽: 제출·일정.
- `임베디드_텀프로젝트_계획서_002분반_15조.pdf` 1쪽: SAC 수평 이동·단계 제어·급변 패널티 비교·역할.
- 4주차 `practice.md`: PC–Jetson 분산 통신.
- 실제 6주차 `practice.md`, `ik_solver.py`, `arm_driver.py`, `fk_solver.py`, `joints.yaml`: 제어·타임아웃·제어점.
- 실제 7주차 `practice.md`, detector·launch·vision 설정: 카메라·YOLO·경로·미검출.
- 실제 10~11주차 환경·설정·학습·평가 코드: Gymnasium·SAC 구조.

원본 파일은 팀이 제공한 다운로드 자료를 기준으로 확인했다. 이 문서의 새 모듈 이름·Topic·옵션·12차원 관측은 프로젝트 구현을 위한 설계 계약이며 원본 강의에 완성되어 있는 기능이 아니다.
