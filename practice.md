# 15조 실습실 실행 안내서

작성일 · 2026년 12월 9일

코드 대조 기준 · 원격 `main`의 `99cfafa` (실물 파지 판정, 시뮬·실물 비교 검사, 비전 수신 복구와 실측 도구 병합 후)

**첫 실습 목표는 카메라가 알려 준 위치에서 실제 큐브 하나를 집어 들어 올리는 것이다.** 처음 방문하면 1절에서 PC와 Jetson에 각각 프로젝트를 설치한다. 둘 다 준비된 다음 2절부터 장비를 연결한다.

| 담당 | 현장에서 할 일 | 팀원에게 넘길 결과 |
|---|---|---|
| 박한별 · Jetson 카메라 | 작업판 좌표를 보정하고, 그리퍼가 접근할 때 큐브를 얼마나 오래 볼 수 있는지 측정 | 위치 오차(mm), 가림 시작 단계와 지속 시간, 작업면·들림 기준 높이에서의 윗면 면적 |
| 곽동헌 · PC 제어와 Jetson 로봇팔 | 준비 자세, 파지 중심, 그리퍼 각도, 고정 pitch를 실측하고 목표 도달성 확인 | 실측 설정, 마지막으로 성공한 단계, 제어 로그와 실제 동작의 차이 |
| 이도헌 · 시뮬레이션과 정책 | 같은 설정에서 정책을 평가하고 실물 결과와 비교 | 사용할 모델과 학습 당시 설정 한 쌍, 최종 10회 결과와 영상 |

## 1. 처음 한 번 · 두 기기에 프로젝트 설치

PC와 Jetson의 설치 상태를 각각 확인한다. 이전 실습에서 `~/term_project_wen`에 clone했다면 1.2절의 **기존 사본 갱신**부터 진행한다. 두 실습 계정의 `sudo` 권한은 미확인이다. 기본 절차는 각 로그인 계정의 홈에서 일반 권한으로 진행한다.

### 1.1 PC · 어떤 Ubuntu를 열지 확인

Windows **PowerShell**에서 설치된 배포판을 확인한다.

```powershell
wsl --list --verbose
```

수업용 Ubuntu가 있으면 표시된 이름으로 연다(예: `wsl -d Ubuntu-22.04`). 열린 **Ubuntu 터미널**에서 `cat /etc/os-release`로 22.04인지 확인한다. 목록이 비어 있거나 버전이 다르면 조교에게 수업용 배포판 이름과 접속 방법을 확인한다. 이후 PC 명령은 해당 Ubuntu 터미널에서 실행한다.

### 1.2 PC와 Jetson · 각각 같은 코드 받기

**기존 사본 갱신.** 병합 전에 `codex/real-grasp-thresholds`를 받은 PC·Jetson에서는 아래 블록을 실행한다. 이미 `main`인 사본에도 같은 명령을 쓸 수 있다. 설정 수정이나 미추적 파일이 있으면 목록을 출력하고 중지한다. 그때는 실측 설정·기록을 먼저 보관한다.

```bash
(
  set -e
  cd ~/term_project_wen
  git status -sb
  if [ -n "$(git status --porcelain)" ]; then
    echo '로컬 변경이 있어 중지했습니다. 표시된 파일을 먼저 확인하세요.'
    exit 1
  fi
  git fetch origin refs/heads/main:refs/remotes/origin/main
  if git show-ref --verify --quiet refs/heads/main; then
    git switch main
  else
    git switch --no-track -c main origin/main
  fi
  git merge --ff-only origin/main
  git log -1 --oneline
  if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    echo '로컬 main에 별도 커밋이 있습니다. git log origin/main..HEAD로 확인하세요.'
    exit 1
  fi
)
```

**처음 받는 기기.** PC의 Ubuntu와 Jetson에서 각각 `command -v git`을 실행한다. 경로가 나오고 프로젝트 폴더가 없으면 아래 명령으로 팀 `main`을 받는다. Git이 없는 기기는 아래 ZIP 절차를 따른다.

```bash
git clone --branch main \
  https://github.com/03leedo/rl-cube-manipulation.git "$HOME/term_project_wen"
cd "$HOME/term_project_wen"
git branch --show-current
git rev-parse --short HEAD
ls config.yaml perception/measure.py tests/test_sim_real_parity.py policies/policy_final.zip
```

**ZIP으로 받는 경우.** 다음 예시는 동헌의 Windows PC에서 프로젝트 ZIP을 만들고, 실습용 PC와 Jetson의 로그인 계정 홈에 설치하는 순서다. ZIP을 푸는 두 기기에는 Git이나 sudo가 필요하지 않다.

**① 동헌의 Windows PowerShell — ZIP 만들기.** 원격 `main`을 갱신하고 방금 받은 커밋을 압축한다. 로컬에서 어느 브랜치를 열고 있든 같은 방식이다. 출력된 커밋을 기록하고 같은 ZIP을 두 기기에 복사한다.

```powershell
$repo = 'C:\Users\KWAKDONGHEON\Desktop\3학년2학기\.임베디드시스템설계및실험\임베실 텀프'
$zip = Join-Path $env:USERPROFILE 'Downloads\term_project_wen-main.zip'
git -C $repo fetch origin main
if ($LASTEXITCODE -ne 0) { throw '원격 main을 받지 못했습니다.' }
$commit = git -C $repo rev-parse --verify FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw '받은 커밋을 확인하지 못했습니다.' }
Write-Output "ZIP 기준 커밋: $commit"
git -C $repo archive --format=zip --prefix=term_project_wen/ -o $zip $commit
if ($LASTEXITCODE -eq 0) { Get-Item -LiteralPath $zip | Select-Object FullName, Length }
```

실습실에 가져가려면 USB를 꽂고 같은 PowerShell에서 아래를 실행한다. 입력 예시는 `E:`이며 실제 USB 드라이브 문자는 첫 명령의 목록에서 확인한다.

```powershell
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Root, Description
$usbDrive = Read-Host 'USB 드라이브 문자 입력 (예 E:)'
Copy-Item -LiteralPath $zip -Destination (Join-Path ($usbDrive.TrimEnd('\') + '\') 'term_project_wen-main.zip')
```

**② 설치할 기기 — ZIP을 홈에 복사.** 아래에서 해당 기기의 명령 한 가지만 실행한다.

| 기기와 ZIP 위치 | 실행할 명령 |
|---|---|
| 동헌 PC의 WSL · 방금 만든 다운로드 파일 | `cp -i "/mnt/c/Users/KWAKDONGHEON/Downloads/term_project_wen-main.zip" "$HOME/"` |
| 실습용 PC의 WSL · USB로 가져온 파일 | **PowerShell**에서 아래 ‘실습 PC의 USB 복사’ 명령을 실행한다. 출력된 Windows 경로를 복사한다. **WSL**에서 `read -rp '방금 복사한 Windows 경로: ' zip_win`을 실행하고 경로를 붙여넣은 다음, `cp -i "$(wslpath -u "$zip_win")" "$HOME/"`을 실행한다. |
| Jetson · PC에서 SSH로 전송 | Jetson에서 `whoami`와 `hostname -I`를 실행한다. ZIP이 홈에 있는 **PC의 WSL**에서 `read -rp 'Jetson 계정@IP: ' jetson_host`로 접속 주소를 입력한 뒤 `scp "$HOME/term_project_wen-main.zip" "${jetson_host}:~/"`을 실행한다. |
| Jetson · USB를 직접 꽂은 경우 | Jetson 파일 관리자에서 USB를 연다. **Jetson 터미널**에서 `find "/media/$(id -un)" /mnt -maxdepth 4 -name term_project_wen-main.zip -print 2>/dev/null`로 경로를 찾는다. `read -rp 'USB ZIP의 전체 경로: ' zip_usb`에 출력된 경로를 입력하고 `cp -i "$zip_usb" "$HOME/"`을 실행한다. |

**실습 PC의 USB 복사 · PowerShell**

```powershell
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Root, Description
$usbDrive = Read-Host '이 PC에서 보이는 USB 드라이브 문자 (예 E:)'
$usbZip = Join-Path ($usbDrive.TrimEnd('\') + '\') 'term_project_wen-main.zip'
$localZip = Join-Path $env:USERPROFILE 'Downloads\term_project_wen-main.zip'
Copy-Item -LiteralPath $usbZip -Destination $localZip -ErrorAction Stop
(Get-Item -LiteralPath $localZip).FullName
```

**③ PC의 WSL과 Jetson에서 각각 — 압축을 풀고 정확한 위치에 설치.** 아래 블록을 각 기기 터미널에 통째로 붙여넣는다. ZIP 안의 바깥 폴더를 한 겹 벗겨 복사하므로 `term_project_wen/term_project_wen/config.yaml`처럼 중첩되지 않는다. 이미 작업 파일이 들어 있는 폴더를 만나면 중지한다.

```bash
(
  set -e
  zip_path="$HOME/term_project_wen-main.zip"
  dest="$HOME/term_project_wen"
  ls -lh "$zip_path"
  if [ -e "$dest" ] && [ -n "$(ls -A "$dest")" ]; then
    echo "설치 중지: 기존 작업 확인 → $dest"
    exit 1
  fi
  stage=$(mktemp -d)
  python3 -m zipfile -e "$zip_path" "$stage"
  cfg=$(find "$stage" -mindepth 2 -maxdepth 2 -type f -name config.yaml -print -quit)
  if [ -z "$cfg" ]; then echo '프로젝트 최상위 config.yaml을 찾지 못했습니다.'; exit 1; fi
  src=$(dirname "$cfg")
  ls "$src/perception/measure.py" "$src/tests/test_sim_real_parity.py" "$src/practice.md" \
     "$src/policies/policy_final.zip" "$src/policies/config_resolved.yaml"
  mkdir -p "$dest"
  cp -a "$src/." "$dest/"
  cd "$dest"
  pwd
  ls -l config.yaml perception/measure.py tests/test_sim_real_parity.py policies/policy_final.zip policies/config_resolved.yaml
)
```

마지막에 `/home/계정명/term_project_wen`과 파일 5개가 표시되면 설치 완료다. 같은 터미널에서 `cd ~/term_project_wen`을 실행한다. PC는 1.3절, Jetson은 1.4절로 간다. Git으로 받은 두 기기는 `git rev-parse HEAD`가 같아야 한다.

### 1.3 PC · 프로젝트용 Python 환경 만들기

먼저 PC에서 수업용 ROS와 Python 위치를 확인한다.

```bash
ls /opt/ros/humble/setup.bash
command -v python3.10
```

두 경로가 보이면 아래 명령을 순서대로 실행한다. ROS가 다른 곳에 설치돼 있으면 수업에서 사용한 실제 경로를 `source`한다. ROS나 Python이 확인되지 않으면 조교에게 기존 실행 환경 경로를 먼저 확인한다. [전체 설치 스크립트](scripts/setup_wsl.sh)는 시스템 패키지까지 업그레이드하므로, 새 WSL 환경에 관리자 설치를 진행하기로 한 경우에 사용한다.

```bash
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
python3.10 -m venv --system-site-packages .venv &&
  source .venv/bin/activate &&
  touch .venv/COLCON_IGNORE &&
  python3 -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu &&
  python3 -m pip install -r requirements.txt
```

`ensurepip` 오류가 나면 조교에게 수업용 venv 경로 또는 `python3.10-venv` 제공 여부를 확인한다. 기존 수업 venv를 안내받으면 아래와 1.5절의 활성화 경로를 그 경로로 바꾼다. 가상환경을 활성화한 뒤 아래 출력을 확인한다.

```bash
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
source .venv/bin/activate
python3 -m pip check
python3 -c "import sys, rclpy, mujoco, stable_baselines3, torch; print(sys.executable)"
python3 -m learning.evaluate --mode check --config config.yaml --check-success
```

Python 경로가 선택한 venv 안에 있고 마지막 줄이 `성공 판정 8/8 통과`면 PC 소프트웨어 준비가 끝난다. 이 검사는 로봇 연결 없이 실행한다.

### 1.4 Jetson · 수업용 환경 확인과 비전 패키지 설치

**Jetson 터미널**에서 6·7주차에 사용한 계정으로 로그인한다. 수업 이미지의 ROS·서보 SDK·NVIDIA 드라이버를 사용한다. 아래 명령으로 ROS 환경과 시리얼 장치의 현재 계정 접근 권한을 확인한다.

```bash
cd ~/term_project_wen
source ~/ros2_base/install/setup.bash
command -v ros2 colcon
python3 -c "import rclpy, vassar_feetech_servo_sdk; print('Jetson ROS / servo SDK OK')"
ls -l /dev/ttyACM0
test -r /dev/ttyACM0 && test -w /dev/ttyACM0 && echo '시리얼 읽기·쓰기 가능'
```

`setup.bash`나 SDK가 없으면 6주차 때 사용한 계정·ROS 설치 경로부터 확인한다. 시리얼 확인 메시지가 없으면 USB 연결과 실제 장치명을 확인한다. 장치가 보이는데 권한이 없으면 계정명과 `ls -l` 결과를 조교에게 전달한다. 그동안 카메라 패키지 준비는 진행할 수 있다.

**7주차 자료 전송.** 아래는 동헌 PC의 **WSL 터미널**에서 실행하는 예다. Jetson에서 `whoami`와 `hostname -I`로 확인한 실제 계정과 실습망 IP를 입력한다. PC에 수업 자료가 다른 위치에 있으면 첫 줄만 바꾼다. 이 명령은 Jetson에서 1.2절을 마친 뒤 실행한다.

```bash
week7_dir='/mnt/c/Users/KWAKDONGHEON/Desktop/3학년2학기/.임베디드시스템설계및실험/7주차 제공파일/7주차 제공파일'
read -rp 'Jetson 접속 주소 (계정@IP): ' jetson_host
ssh "$jetson_host" 'mkdir -p ~/term_project_wen/imports/week07'
scp -r "$week7_dir/practice.md" "$week7_dir/source_code" "${jetson_host}:~/term_project_wen/imports/week07/"
```

전송은 최초 1회 기준이다. USB를 쓴다면 같은 자료를 Jetson에 옮겨 `~/term_project_wen/imports/week07/practice.md`와 `~/term_project_wen/imports/week07/source_code/week07_vision_control/package.xml`이 보이게 한다.

**이제 Jetson 터미널**에서 자료를 배치한다. 수업용 비전 venv가 이미 있으면 그대로 활성화한다. 없으면 아래 명령이 계정 홈에 새로 만든다.

```bash
cd ~/term_project_wen
test -f imports/week07/source_code/week07_vision_control/package.xml && \
  cp -an imports/week07/source_code/. vision/
mkdir -p ~/week7
test -f ~/week7/.venv/pyvenv.cfg || python3 -m venv --system-site-packages ~/week7/.venv
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
python3 -c "import cv2, rclpy, torch, torchvision, ultralytics; from cv_bridge import CvBridge; assert torch.cuda.is_available(); torchvision.ops.nms(torch.zeros((1,4),device='cuda'),torch.ones(1,device='cuda'),0.5); print('Jetson CUDA NMS OK')"
```

새 venv에서 import 또는 CUDA NMS 검사가 실패하면 **방금 복사한 `~/term_project_wen/imports/week07/practice.md`의 1.1~1.2절**을 적용한다. 해당 자료는 수업 Jetson의 NVIDIA Torch 2.4·CUDA 12.2를 기준으로 torchvision과 Ultralytics를 설치한다. GPU 검사 통과 후 카메라 패키지를 빌드한다.

```bash
cd ~/term_project_wen/vision
colcon build --base-paths week07_vision_control --symlink-install --packages-select week07_vision_control
source install/setup.bash
ros2 pkg prefix week07_vision_control
python3 -c "from week07_vision_control.vision_common import load_model; from cv_bridge import CvBridge; print('vision package OK')"
```

마지막으로 박한별의 **팀 학습 결과**인 `vision_pose_best.pt`와 같은 파일명의 `vision_pose_best.vision.json`을 Jetson의 `~/term_project_wen/vision/week07_vision_control/models/`에 함께 둔다. 3절에서 `vision.model_path`는 `vision/week07_vision_control/models/vision_pose_best.pt`, `vision.target_class`는 실제 배정 클래스 이름으로 설정한다. 제공 자료의 `yolo11n-pose.pt`는 학습 시작용 가중치다.

### 1.5 실습 당일 · 새 터미널 열 때마다

**PC의 새 터미널마다** 아래 환경을 적용한다.

```bash
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

**Jetson의 새 터미널마다** 수업에서 사용한 ROS 환경을 적용한다. 아래는 수업의 기본 경로다.

```bash
cd ~/term_project_wen
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

양쪽 기기를 같은 실습망에 연결하고 시스템 시계를 맞춘다. PC 제어기는 카메라가 찍은 시각과 PC의 현재 ROS 시각을 비교한다. 미래 시각이나 큰 시계 차이는 정상 프레임도 거부하게 만든다.

## 2. 로봇팔의 현재 자세부터 읽기 · 곽동헌

Jetson에서 [6주차 제어 패키지](ros2_ws/src/week06_ee_control)를 처음 배치했거나 수정했다면 빌드한다.

```bash
cd ~/term_project_wen/ros2_ws
colcon build --symlink-install --packages-select week06_ee_control
source install/setup.bash
ros2 pkg executables week06_ee_control
```

아래 세 노드는 **서로 다른 Jetson 터미널**에서 실행한다. 각 터미널에서 1절의 Jetson 환경과 `source ~/term_project_wen/ros2_ws/install/setup.bash`를 적용한다.

| 터미널 | 명령 | 확인할 것 |
|---|---|---|
| J1 | `ros2 run week06_ee_control arm_driver` | 시작 로그 `Servo torque disabled on startup`, 관절값 발행 |
| J2 | `ros2 run week06_ee_control fk_solver` | 관절값으로 계산한 손목 프레임의 위치 발행 |
| J3 | `ros2 run week06_ee_control ik_solver` | 이후 수동·정책 시험의 목표를 관절 명령으로 변환 |

PC에서 아래 명령을 실행한다. `/joint_states`에서 관절 6개, `/ee_pose`에서 `frame_id: base_link`와 위치가 보여야 한다. 두 토픽이 모두 보이면 센서 수신 확인 단계로 넘어간다.

```bash
ros2 topic echo /joint_states --once
ros2 topic echo /ee_pose --once
```

## 3. 큐브 한 개의 좌표를 PC까지 보내기 · 박한별

1. Jetson에 수업의 `week07_vision_control` 패키지와 팀이 학습한 Pose 모델 및 짝이 맞는 `.vision.json`을 준비한다. [설정](config.yaml)의 `vision.detector_config`, `vision.model_path`, `vision.target_class`가 실제 파일과 배정된 큐브 클래스를 가리키게 한다.
2. 카메라를 고정하고 **640×480 원본 영상의 큐브 윗면 중심**을 사용한다. [보정점 CSV](records/calibration_points.csv)에 서로 다른 위치의 픽셀 좌표와 실제 `base_link` XY(m)를 쓴다. 작업 영역에 분산된 `fit` 4점 이상과 별도로 측정한 `validation` 1점 이상이 필요하다.
3. Jetson 비전 터미널에서 다음을 실행한다. 보정 명령은 지정한 YAML과 오차 CSV를 다시 쓰므로 이전 실험을 보관할 때는 다른 출력 이름을 사용한다.

```bash
cd ~/term_project_wen
source vision/install/setup.bash
source ~/week7/.venv/bin/activate
python3 -m perception.calibration --points records/calibration_points.csv \
  --output calibration.yaml --errors records/calibration_errors.csv
```

검증점의 평균·최대 오차(mm)를 기록한다. **J4와 J5 각각**에서 같은 비전 환경을 적용한 뒤 다음 프로세스를 하나씩 실행한다.

```bash
# J4 · 카메라 영상 발행
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

```bash
# J5 · 배정 큐브 검출 및 로봇 기준 좌표 발행
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

PC에서 `ros2 topic echo /g15/cube_observation`을 실행한다. 큐브를 옮겼을 때 `valid: true`인 JSON에서 `x_m`, `y_m`, `yaw_rad`가 실제 배치와 맞는지 확인한다. 큐브를 가리면 `valid: false`와 `reason`을 기록한다. 현재 비전 코드는 유효 검출에서 `top_face_area_px2`를 발행한다. **들림을 판정하려면** 큐브가 작업면에 있을 때와 알려진 높이만큼 올렸을 때 윗면 면적을 각각 측정해야 한다. [비전 출력](perception/observation.py) · [높이 환산](robot/adapter.py)

## 4. 실측값 채우기 · 곽동헌 + 박한별

**비전 관측 기록 · PC WSL.** 1.5절의 PC 환경을 연 터미널에서 실행한다. 첫 번째 기록은 큐브가 정지한 위치의 오차를 측정한다. 아래 예시는 큐브를 실제로 (0.300, 0.000) m, yaw 0°에 놓았을 때의 값이다. 다른 배치에서는 자로 확인한 기준값을 입력한다. 두 번째 기록은 그리퍼가 내려가며 큐브를 가리는 구간이 대상이다. 접근 준비가 끝났을 때 별도 PC 터미널에서 제어기를 실행하고, 가림 관찰을 마치면 기록 터미널에서 Ctrl+C를 누른다.

```bash
cd ~/term_project_wen
capture_dir="records/vision_$(date +%Y%m%d_%H%M%S)"
python3 -m perception.measure record "$capture_dir/center.jsonl" --label center-flat \
  --xy-m 0.300 0.000 --yaw-deg 0 --duration-s 15
python3 -m perception.measure record "$capture_dir/approach.jsonl" --label gripper-approach
python3 -m perception.measure summary "$capture_dir/center.jsonl" "$capture_dir/approach.jsonl" \
  --csv "$capture_dir/summary.csv"
```

정지 기록에서는 `xy_bias_mm`, `yaw_jitter_deg`, `capture_to_pc_ms`를 본다. 가림 기록에서는 JSON 요약의 `invalid_intervals`와 `reasons`를 본다. `clock_order_errors`가 있으면 PC·Jetson 시각을 먼저 확인한 뒤 지연을 해석한다. `summary`는 저장된 파일만 있으면 ROS 없이도 실행할 수 있다.

PC에서 먼저 아래 실행기를 켜면 토크를 켜지 않고도 제어기가 실제로 수신한 값을 볼 수 있다. 별도 PC 터미널에서 `ros2 topic echo /g15/status`를 열어 `monitor.samples`의 `joints`, `fk`, `cube`와 각각의 `age_s`를 본다. **이 단계에서는 시작 서비스를 호출할 필요가 없다.**

```bash
python3 -m robot.control --mode manual --config config.yaml --dry-run \
  --record "records/monitor_$(date +%Y%m%d_%H%M%S)"
```

실측값은 PC 실행기가 읽는 [config.yaml](config.yaml)에 입력한다. 길이는 m, 각도는 rad, 시간은 s다. 저장한 설정은 실행기를 다시 띄울 때 읽힌다.

| 무엇을 측정하나 | 설정 키 | 판정에 쓰이는 방식 |
|---|---|---|
| 빈 그리퍼 준비 자세의 관절 6개, 반복했을 때의 각도 편차 | `real.ready_joint_positions_rad`, `real.joint_tolerance_rad` | 순서는 shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper. 현재 자세가 허용 범위에 들어야 시작한다. |
| 빈 그리퍼를 열고 닫은 각도, 큐브를 실제로 물었을 때의 각도 범위 | `control.gripper_open_rad`, `control.gripper_closed_rad`, `real.grasp_gripper_range_rad` | 물체가 끼었을 때의 범위가 개방·빈 닫힘과 구별돼야 한다. |
| 손목 프레임 원점에서 실제 파지 중심까지의 XYZ, 잡는 방향의 로컬 축, 사용할 고정 pitch | `real.gripper_frame_to_grasp_center`, `real.wrist_yaw_mapping`, `real.tool_pitch_rad` | IK가 파지 중심의 목표를 손목 프레임의 목표로 바꾼다. |
| 작업면의 실제 Z, 작업면·상승 상태의 큐브 윗면 면적과 높이 차이 | `real.surface_z_m`, `real.top_face_height_calibration`의 `table_area_px2`, `raised_area_px2`, `raise_m` | 같은 카메라에서 수평인 윗면을 측정한다. 상승 면적이 작업면 면적보다 커야 현재 환산식을 쓸 수 있다. |
| 촬영부터 PC 사용까지 지연, 수동 이동·손목 회전 허용량 | `real.observation_timeout_s`, `real.manual_step_limit_m`, `real.manual_roll_limit_rad` | 전자는 관측 만료, 나머지 둘은 수동 명령 한 번의 크기를 제한한다. |
| 들어 올린 물체 중심과 실제 파지 중심의 수평 편차 | `real.grasp_xy_tolerance_m` | **10 mm는 시뮬 비교로 정한 초기값**이다. 접근 정밀도 `control.xy_tolerance_m`의 초기값은 4 mm다. |

**도달성은 물체를 들기 전에 확인한다.** 시작 영역 네 모서리와 목표 중심 (0.390, 0.000) m에서 접근·집기·운반·놓기 높이를 확인한다. [드라이버 설정](ros2_ws/src/week06_ee_control/config/joints.yaml)의 X 상한 0.350 m는 **손목 프레임 기준**이다. 큐브 목표 X와 손목 X는 오프셋·자세에 따라 달라진다. 측정한 오프셋과 pitch로 IK가 실패한 위치·높이는 기록하고, 자세와 배치를 재검토한다.

## 5. 예상 명령 확인 → 실물 한 회차 · 세 사람

**수동 점검.** 4절 실행기를 종료한 뒤, 필요한 경우 `--mode manual --dry-run`에 측정 범위 안의 `--delta DX DY DZ`(m), `--roll-delta`(rad), `--grip open` 또는 `--grip close`를 지정한다. 시작은 아래의 `/g15/start` 서비스로 한다. 수동 모드도 새 관절·FK·큐브 관측, 준비 자세와 timeout이 필요하다. 공중의 빈 위치에서 예상 목표를 확인한 후 같은 인자를 `--real`로 점검한다. 실행기는 한 번에 하나만 켠다.

**정책 점검.** PC에서 먼저 다음 명령을 실행한다. 이 모드에서는 단계와 예상 목표를 로그로 확인한다. 팔이 정지해 있으면 다음 단계에 필요한 물리 피드백도 바뀌지 않는다.

```bash
python3 -m robot.control --mode policy --config config.yaml \
  --model policies/policy_final.zip --dry-run \
  --record "records/policy_dry_$(date +%Y%m%d_%H%M%S)"
```

별도 PC 터미널에서 `ros2 service call /g15/start std_srvs/srv/Trigger '{}'`를 실행한다. 응답의 `success`와 `message`, 로그의 `planned`를 본다. `policy config mismatch: control`이 뜨면 이도헌에게 실측 설정을 전달한다. 로더는 모델 옆 `config_resolved.yaml`의 `task`, `observation`, `control`을 현재 설정과 비교한다. 해당 설정으로 학습한 모델과 설정을 함께 사용한다.

**실물 회차.** dry-run 실행기를 종료하고, PC에서 아래 명령으로 실물 실행기를 띄운다. 그리퍼가 비어 있고 열린 준비 자세이며 큐브가 작업면에 놓였는지 확인한다. 토크를 켜기 전 팔을 지지하고 주변을 비운다.

```bash
python3 -m robot.control --mode policy --config config.yaml \
  --model policies/policy_final.zip --real \
  --record "records/real_$(date +%Y%m%d_%H%M%S)"
```

| 순서 | 담당 터미널과 명령 | 현장에서 볼 것 |
|---|---|---|
| 1 | Jetson 별도 터미널 · `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'` | 드라이버가 토크 활성화를 알리고 현재 자세를 유지한다. |
| 2 | PC 별도 터미널 · `ros2 service call /g15/start std_srvs/srv/Trigger '{}'` | `success: true`와 `started`. 거부되면 응답 메시지를 기록한다. |
| 3 | PC · `ros2 topic echo /g15/status` | `step.phase`에 대응하는 실제 동작을 대조한다. `CLOSE`는 닫기, `LIFT`는 들기, `HOLD`는 놓은 뒤 유지다. |
| 4 | 중단 시 PC · `ros2 service call /g15/stop std_srvs/srv/Trigger '{}'` | 실행기가 목표 발행을 멈춘다. 토크 해제는 별도 명령이다. |
| 5 | 종료 시 Jetson · `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'` | 낙하하지 않도록 팔을 지지한 뒤 토크 해제 로그를 확인한다. |

파지 후 큐브 밑면이 작업면보다 **10 mm 이상** 올라야 코드에서 들림으로 판정한다. 처음에는 여기까지 확인하고, 이후 운반·놓기까지 시험한다. 최종 성공은 **시작 후 30초 안에 그리퍼가 완전히 해제되고 큐브 밑면 전체가 50 × 50 mm 목표 영역 안에서 2초간 유지**되는 것이다. 실물 4회 예행은 같은 정책·설정으로 진행하고 매회 시작 위치·방향을 기록한다.

## 6. 멈춘 원인 찾기와 인계

| 증상 또는 로그 | 바로 확인할 곳 |
|---|---|
| `missing or stale fk` | 관절과 FK 토픽의 원본 시각이 짝을 이루는지, 최근 값의 `age_s`가 만료 시간을 넘었는지 확인한다. |
| `missing or stale cube` / `invalid cube` | 원본 JSON의 `valid`, `reason`, `session_id`, `seq`, `capture_stamp_sec`와 PC·Jetson 시계를 확인한다. 비전 노드 재시작으로 세션이 바뀌면 PC는 이전보다 새로 촬영된 유효 프레임부터 다시 받는다. PC 실행기는 그대로 둔다. 단절로 정지한 회차는 자동 재개되지 않으므로 준비 자세와 입력을 확인한 뒤 `/g15/start`로 새 회차를 시작한다. |
| `initial cube support unconfirmed` / `missing cube height evidence` | 큐브 윗면이 가려졌는지, 면적과 두 기준 높이가 유효한지 확인한다. 그리퍼 위치만으로 큐브가 들렸다고 판단할 수 없다. |
| `grasp_lost` | 같은 시각의 그리퍼 각도, 관측된 큐브와 파지 중심의 XY 거리, 실제 미끄러짐·가림을 비교한다. |
| `IK feedback timeout` 또는 도달 불가 | J3의 `/g15/ik_status`, 변환 후 손목 XYZ, 고정 pitch와 작업 범위를 확인한다. |

각 실행 폴더의 **`control.jsonl`**에 상태가 쌓인다. `step`의 `cube_session`·`cube_seq`를 비전 기록의 `session_id`·`seq`와 맞추면 그 단계에서 사용한 프레임을 찾을 수 있다. `HOLD`에서는 같은 촬영 시각의 프레임을 한 번만 반영한다. 세 사람은 같은 회차에 대해 아래 한 줄을 채운다. 파지 중 미끄러짐이 보이면 접촉면에서 큐브가 미끄러지기 시작하는 기울기도 3회 측정해 이도헌에게 전달한다.

| 회차·커밋·정책 | 시작 XY·yaw | 마지막 성공 단계 | 실제로 본 동작 / 로그 종료 사유 | 바꾼 값과 재시험 결과 |
|---|---|---|---|---|
| | | | | |

## 7. 최종 시뮬레이션과 제출 · 이도헌 + 전원

실물 시험 전 PC에서 `python3 -m pytest -q tests/test_sim_real_parity.py`를 실행하면 같은 시뮬 관절·큐브 상태를 시뮬 제어기와 실물 어댑터에 넣어 단계와 명령을 비교한다. 실측 전 파지 XY 허용 거리 10 mm를 택한 근거는 [비교 실험 기록](records/sim_real_parity.md)에 있다.

WSL에서 최종 선택한 모델과 그 설정을 `policies/`에 한 쌍으로 둔다. 아래 명령은 해당 폴더의 모델로 평가와 영상을 실행한다. 출력 위치는 매번 새로 지정한다.

```bash
cd ~/term_project_wen
out="records/evaluation_$(date +%Y%m%d_%H%M%S)"
python3 -m learning.evaluate --mode check --config config.yaml --check-success
python3 -m learning.evaluate --mode evaluate --run "$PWD/policies" \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output "$out"
python3 -m learning.evaluate --mode video --run "$PWD/policies" \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output "$out/seed_0_9.mp4"
```

`trials.csv`에서 회차별 시작 배치·종료 원인을, `summary.json`에서 성공 횟수를 확인한다. 영상에는 성공·실패 10회 전체와 마지막 집계가 보여야 한다. 제출물은 **코드·모델·설정·실행법 ZIP, 보고서 PDF, 시뮬 영상 1개**다. 보고서에는 같은 조건의 기본·개선 방법 비교, 실제로 확인한 문제와 조정 결과, 팀원별 수행 근거를 넣는다. [정책 선택 기록](records/policy_selection.md) · [패키징 절차](docs/practice.md)
