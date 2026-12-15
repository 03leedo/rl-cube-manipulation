# 15조 실습실 실행 안내서

> `codex/g15-hold-and-ready`에서 실물 팔을 실행할 때는 [Jetson·PC별 최신 셸 명령](docs/g15_run.md)을 따른다. 새 터미널 설정, 토크 전 사전 점검, 준비 자세 기록, #62 정책 선택, 정지·토크 해제까지 포함한다.

작성일 · 2026년 12월 11일

두 장비에서 GitHub와 강의자료를 열 수 있고, 카메라·로봇팔·큐브는 실습 시간에 사용할 수 있다고 가정한다. **당일 목표는 임의 위치의 배정 큐브를 집어 목표 영역에 놓는 실물 예행과 최종 제출물 3종의 재실행 확인까지 마치는 것이다.** 실습 PC는 Git에서 받은 제어 정책(`policies/policy_final.zip`)을 실행한다. Jetson은 `vision/`에서 7주차 촬영·학습 소스, ROS 패키지, 시작 가중치(`yolo11n-pose.pt`)를 사용한다. Git 수록 여부에 따른 배치 방법은 1.4절 B에 있다. 팀 큐브 검출 모델은 현장 영상으로 학습하거나 이전 실습에서 검증한 모델을 복구한다.

## 하루에 처음부터 끝까지 진행하는 순서

**15조 실습일은 2026년 12월 12일(토)이다.** 조 대표는 사용 전 PLATO로 분반·조 번호·대표 이름·날짜·예정 시간을 알린다. 이 문서가 원격에 반영되기 전이라면 실습 PC에서 이 안내서 사본을 열 수 있도록 준비한다.

위에서 아래로 진행한다. 각 행의 완료 기준을 확인한 뒤 다음 행의 절로 이동한다. 오류가 나면 6절의 증상 표에서 원인을 확인한 뒤 같은 단계부터 재개한다.

| 순서 | 실행 장비와 할 일 | 다음으로 넘어가는 기준 |
|---|---|---|
| 1. 환경 준비 · 1.1~1.4절 C | **실습 PC·Jetson**에서 같은 프로젝트 커밋을 받는다. **실습 PC**는 ROS·정책 환경을, **Jetson**은 시리얼·카메라·GPU와 7주차 소스를 확인한다. | PC에서 성공 판정 검사 8/8, Jetson에서 시리얼 읽기·쓰기와 CUDA NMS 검사 통과. |
| 2. 큐브 검출 · 1.4절 D~E | **Jetson**에서 팀 모델이 없으면 촬영 → 라벨링 → 분할 → 본 학습을 진행한다. 기존 모델이 있으면 현 설정과 맞는 모델·JSON을 복구한다. 새 장면에서 검증한 뒤 카메라를 해제하고 비전 패키지를 빌드한다. | 배정 큐브를 옮기면 검출 박스가 따라가고, 패키지 import가 성공한다. 이후 새 터미널마다 1.5절의 장비별 환경을 적용한다. |
| 3. 팔 통신 · 2절 | **Jetson**에서 토크를 끈 채 J1~J3을 실행한다. **실습 PC**에서 관절·손목 토픽을 읽는다. | PC에 관절 6개와 `base_link` 기준 손목 위치가 들어온다. |
| 4. 카메라 좌표 보정 · 3절 | **Jetson**에서 고정 카메라로 보정점 4개 이상과 별도 검증점 1개 이상을 실측한다. J4·J5를 실행하고 **실습 PC**에서 큐브 관측을 확인한다. | 큐브를 옮기면 유효한 XY가 실제 위치를 따라가고, 가리면 무효 사유가 나온다. |
| 5. 실측 설정 · 4절 | **실제 팔·카메라**에서 준비 자세, 그리퍼 각도, 파지 중심·축, 높이별 윗면 면적을 측정한다. **실습 PC**의 제어 설정에 입력하고 모니터를 확인한다. | 관절·손목·큐브 관측이 모두 최신이고 파지·들림 판정에 필요한 실측값이 채워졌다. |
| 6. 예상 동작 → 실물 예행 · 5절 | **실습 PC**에서 dry-run의 목표를 확인한 뒤 **Jetson·실습 PC**에서 토크와 정책을 제어한다. 빈 그리퍼로 시작해 집기 → 들기 → 운반 → 놓기를 점검한다. | 최종 정책·설정을 고정해 4회 예행하고 매회 결과나 실패 단계를 기록했다. 팔을 지지하고 토크 해제를 확인했다. |
| 7. 제출용 파일 모으기 · 6절 | **실습 PC**에 Jetson의 팀 모델·메타데이터·설정·보정값과 PC의 회차 로그를 모은다. | 최종 시험에 쓴 파일을 확인하고 바로 7절의 시뮬 평가로 넘어간다. |
| 8. 최종 평가와 제출물 검증 · 7절 | **실습 PC**에서 같은 최종 정책·설정으로 seed 0~9를 평가해 영상 1개를 만든다. 비교·분석을 담은 보고서 PDF와 코드·모델·설정·실행법 ZIP을 준비한다. | 영상에 성공·실패를 포함한 10회와 집계가 보이고, PDF가 열리며, ZIP을 새 폴더에 풀어 재실행할 수 있다. |

Jetson이 본 학습 중일 때는 실시간 추론을 종료해 둔다. 기다리는 동안 3단계의 팔 통신이나 실습 PC에서 시뮬 평가를 미리 점검해도 된다. 최종 정책이나 설정이 바뀌면 8단계 결과는 최종본으로 다시 생성한다. 보고서에서 기본·개선 방법을 비교할 때는 [정책 비교 기록](records/filter_retrain.md)과 실제 사용 모델을 대조한다.

### 터미널 표기

| 실행 위치 | 여기서 하는 일 | 사용하는 파일 |
|---|---|---|
| **실습 PC · PowerShell** | 수업용 Ubuntu(WSL) 열기. 실습 PC가 Ubuntu로 직접 부팅되면 이 단계는 건너뛴다. | PowerShell에서는 수업용 배포판 이름만 확인한다. |
| **실습 PC · Ubuntu** | Git, 제어 정책 실행, ROS 관측 수신, 실측 기록·시뮬 평가 | `~/term_project_wen/config.yaml`의 제어 설정, `policies/`, `records/` |
| **Jetson · Ubuntu** | 7주차 소스 확인, 카메라 촬영·라벨링·YOLO 학습, 좌표 보정, 로봇팔 드라이버 실행 | `~/term_project_wen/vision/`, Jetson의 `config.yaml` 비전 설정과 `calibration.yaml` |

두 장비의 `~/term_project_wen`은 각 장비 홈에 있는 별도 사본이다.

## 1. 실습 시작 · 두 기기의 코드와 환경 확인

모든 설치·실행 예시는 일반 수업 계정 기준이다. 실습 PC와 Jetson을 4주차 실습망에 연결하고, 6·7주차 수업 이미지와 계정을 사용한다.

### 1.1 실습 PC · Ubuntu 터미널 열기

Windows 실습 PC에서는 PowerShell에서 목록을 확인하고, 표시된 수업용 배포판 이름을 입력한다.

```powershell
# 실습 PC · PowerShell
wsl --list --verbose
$distro = Read-Host '목록에 표시된 수업용 Ubuntu 이름'
wsl -d $distro
```

Ubuntu로 직접 부팅한 실습 PC에서는 터미널을 연다. 이후 **실습 PC · Ubuntu**는 이 터미널을 뜻한다. `cat /etc/os-release`로 수업 기준인 Ubuntu 22.04인지 확인한다. WSL 목록이 비어 있거나 ROS 환경이 다르면 조교에게 준비된 배포판이나 계정을 확인한다.

### 1.2 실습 PC · Ubuntu와 Jetson · Ubuntu에서 각각 저장소 준비

두 장비가 같은 원격 `main`을 받는다. 7주차 소스가 병합돼 있으면 Jetson에서 파일 확인만 한다. 아직 병합 전이면 1.4절 B에서 강의자료를 Jetson에 배치한다. 실습 PC의 제어·시뮬 준비는 어느 경우든 바로 진행할 수 있다.

**양쪽에서 한 번씩.** 처음이면 아래 명령이 원격 `main`을 받는다. 기존 폴더가 있으면 그대로 사용한다. 기본 이름으로 clone한 사본이 홈에 있다면 안내서 경로에 연결한다.

```bash
# 실습 PC · Ubuntu / Jetson · Ubuntu에서 각각
if [ -d "$HOME/term_project_wen/.git" ]; then
  git -C "$HOME/term_project_wen" remote -v
elif [ ! -e "$HOME/term_project_wen" ] && [ -d "$HOME/rl-cube-manipulation/.git" ]; then
  ln -s "$HOME/rl-cube-manipulation" "$HOME/term_project_wen"
else
  git clone --branch main https://github.com/03leedo/rl-cube-manipulation.git "$HOME/term_project_wen"
fi
```

**양쪽에서 매 실습 시작 시.** 기존 사본의 `origin`이 위 팀 저장소인지 확인한다. 실측값을 바꿨다면 먼저 6절의 사본을 보관한다. 아래 블록은 이미 최신이면 실측값을 그대로 둔다. 새 커밋이 있으면 로컬 수정본이 있는 장비에서 중지한다.

```bash
# 실습 PC · Ubuntu / Jetson · Ubuntu에서 각각
(
  set -e
  cd ~/term_project_wen
  git fetch origin refs/heads/main:refs/remotes/origin/main
  if ! git cat-file -e origin/main:vision/yolo_finetune.py 2>/dev/null; then
    echo '7주차 소스는 Jetson에서 1.4절 B의 강의자료 경로로 준비하세요.'
  fi
  if [ "$(git branch --show-current)" != main ]; then
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo '작업 브랜치에 수정본이 있습니다. 6절에 보관한 뒤 전환하세요.'; exit 1
    fi
    if git show-ref --verify --quiet refs/heads/main; then git switch main
    else git switch --no-track -c main origin/main; fi
  fi
  if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo '추적 파일 수정본이 있습니다. 아래의 실측값 보존 절차를 사용하세요.'; exit 1
    fi
    git merge --ff-only origin/main
  fi
  test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
  git log -1 --oneline
  ls config.yaml perception/measure.py policies/policy_final.zip policies/config_resolved.yaml
)
```

**양쪽 중 실측 파일 때문에 중지된 장비에서만.** `git status --short`로 수정 파일을 확인한다. 아래 명령은 실측용 추적 파일만 임시 보관한다. 성공하면 수정값이 새 코드 위에 다시 적용된다. 충돌 시 `git status`와 `git diff`로 양쪽 값을 비교하고 6절에 보관한 사본과 대조한다. 다른 소스 수정이나 독자적인 커밋이 있으면 먼저 팀과 변경 내용을 확인한다.

```bash
# 실습 PC · Ubuntu / Jetson · Ubuntu에서 각각
(
  set -e
  cd ~/term_project_wen
  files=(config.yaml calibration.yaml records/calibration_points.csv)
  camera_config=vision/week07_vision_control/config/vision.yaml
  if git ls-files --error-unmatch -- "$camera_config" >/dev/null 2>&1; then files+=("$camera_config"); fi
  if [ -z "$(git status --porcelain -- "${files[@]}")" ]; then
    echo '보관할 실측 파일 변경이 없습니다.'; exit 1
  fi
  git stash push -m "lab measurements $(date +%F-%H%M%S)" -- "${files[@]}"
  saved=$(git rev-parse refs/stash)
  echo "실측값 보관 ID: $saved"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo '다른 추적 파일도 수정되었습니다. 보관 ID와 git status를 확인하세요.'; exit 1
  fi
  if git show-ref --verify --quiet refs/heads/main; then git switch main
  else git switch --no-track -c main origin/main; fi
  git merge --ff-only origin/main
  git stash apply "$saved"
)
```

두 장비의 `git branch --show-current`가 `main`이고 `git rev-parse --short HEAD`가 같은지 비교한다. 배포판·저장소 준비가 끝나면 **실습 PC는 1.3절**, **Jetson은 1.4절**을 진행한다.

### 1.3 실습 PC · Ubuntu에서 프로젝트용 Python 환경 만들기

실습 PC의 Ubuntu에서 수업용 ROS와 Python 위치를 확인한다.

```bash
# 실습 PC · Ubuntu
ls /opt/ros/humble/setup.bash
command -v python3.10
```

두 경로가 보이면 아래 명령을 순서대로 실행한다. ROS가 다른 곳에 설치돼 있으면 수업에서 사용한 실제 경로를 `source`한다. ROS나 Python이 확인되지 않으면 조교에게 기존 실행 환경 경로를 먼저 확인한다. [전체 설치 스크립트](scripts/setup_wsl.sh)는 시스템 패키지까지 업그레이드하므로, 새 WSL 환경에 관리자 설치를 진행하기로 한 경우에 사용한다.

```bash
# 실습 PC · Ubuntu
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
# 실습 PC · Ubuntu
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
source .venv/bin/activate
python3 -m pip check
python3 -c "import sys, rclpy, mujoco, stable_baselines3, torch; print(sys.executable)"
python3 -m learning.evaluate --mode check --config config.yaml --check-success
```

Python 경로가 선택한 venv 안에 있고 마지막 줄이 `성공 판정 8/8 통과`면 PC 소프트웨어 준비가 끝난다. 이 검사는 로봇 연결 없이 실행한다.

### 1.4 Jetson · Git으로 받은 7주차 소스로 카메라와 YOLO 준비

#### A. Jetson · 계정과 장치 확인

```bash
# Jetson · Ubuntu
cd ~/term_project_wen
whoami
hostname -I
source ~/ros2_base/install/setup.bash
command -v ros2 colcon
python3 -c "import rclpy, vassar_feetech_servo_sdk; print('Jetson ROS / servo SDK OK')"
ls -l /dev/ttyACM0 /dev/video*
test -r /dev/ttyACM0 && test -w /dev/ttyACM0 && echo '시리얼 읽기·쓰기 가능'
```

ROS나 SDK를 찾지 못하면 6주차 강의자료의 수업 계정과 설치 위치를 확인한다. 시리얼 접근이 안 되면 USB 연결, 장치명과 현재 계정 권한을 조교와 확인한다. 카메라·학습 준비는 별도로 진행할 수 있다.

#### B. Jetson · Git에서 받은 7주차 파일 확인

1.2절을 마친 **Jetson**에서 아래 명령을 실행한다. 촬영·학습·검증 스크립트, 시작 가중치, ROS 패키지 설정이 모두 표시되면 소스 배치가 끝났다. ZIP 압축 해제나 USB·SCP 전송 없이 C의 환경 확인으로 넘어간다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision &&
  ls requirements-training.txt yolo_dataset_tool.py yolo_finetune.py yolo_pose_live.py yolo11n-pose.pt \
     week07_vision_control/{package.xml,config/vision.yaml}
```

**파일이 없을 때만 · Jetson.** 강의자료의 7주차 제공파일 ZIP을 Jetson에서 내려받아 압축을 푼다. 안쪽의 `yolo_dataset_tool.py`가 보이는 `source_code` 폴더를 찾아 아래에 절대 경로를 입력한다. 기존 파일을 보존하면서 빠진 파일을 복사한다.

```bash
# Jetson · Ubuntu
(
  set -e
  read -rp '압축을 푼 7주차 source_code 폴더의 절대 경로: ' src
  test -f "$src/yolo_dataset_tool.py" && test -f "$src/week07_vision_control/package.xml" || exit 1
  cd ~/term_project_wen/vision
  cp -an "$src/." .
  ls yolo_finetune.py yolo_pose_live.py yolo11n-pose.pt week07_vision_control/config/vision.yaml
)
```

**촬영 전 한 번 확인한다.** 강의 원본에서 복사했다면 Jetson에서 `nano ~/term_project_wen/vision/week07_vision_control/config/vision.yaml`을 열고 `classes`의 세 항목을 순서대로 `red_cube`, `purple_cube`, `tip`으로 맞춘다. 큐브는 각각 빨간색·보라색으로 설명하고 점 지정 방식은 그대로 둔다. 설정과 일치하는 새 데이터셋으로 D를 진행한다.

이 프로젝트에서는 Python 가상환경만 `~/week7/.venv`에 두고, 촬영·학습 스크립트는 `~/term_project_wen/vision`에서 실행한다. 팀이 촬영한 데이터와 본 학습 결과는 D에서 생성한다.

#### C. Jetson · 카메라용 Python 환경 확인

```bash
# Jetson · Ubuntu
mkdir -p ~/week7
test -f ~/week7/.venv/pyvenv.cfg || python3 -m venv --system-site-packages ~/week7/.venv
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
command -v python3
python3 -c "import cv2, rclpy, torch, torchvision, ultralytics; from cv_bridge import CvBridge; assert torch.cuda.is_available(); torchvision.ops.nms(torch.zeros((1,4),device='cuda'),torch.ones(1,device='cuda'),0.5); print('Jetson CUDA NMS OK')"
```

Python 경로가 `~/week7/.venv/bin/`에 있고 CUDA NMS 검사가 통과해야 한다. CUDA·torchvision·OpenCV 검사에 실패하면 7주차 강의자료의 환경 설치·검사 절차(1.1~1.2절)를 Jetson에서 적용한다. 수업 이미지의 GPU 환경이 준비되어 있고 Ultralytics만 빠졌다면, 위 가상환경을 활성화한 상태에서 아래 명령으로 수업 버전을 설치한 뒤 CUDA 검사를 반복한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision
python3 -m pip install --no-deps -r requirements-training.txt
```


#### D. Jetson · 현장 영상으로 첫 팀 모델 만들기

**Jetson의 모니터와 카메라 앞에서** 진행한다. 이전 시간에 본 학습과 새 장면 검증을 끝냈다면 `~/term_project_wen/vision/week07_vision_control/models/`의 `vision_pose_best.pt`와 같은 학습에서 나온 `vision_pose_best.vision.json`, 촬영 때 쓴 설정을 확인한다. 클래스 이름·순서와 설명이 현재 설정과 일치하면 E로 간다. 이전 이름으로 학습했다면 현장 라벨의 색상 대응을 확인하고 새 설정으로 데이터셋을 준비해 다시 학습한다. 새로 clone한 직후에는 이 두 결과 파일이 없어도 정상이다. 처음에는 제공 가중치 `yolo11n-pose.pt`에서 시작한다.

**Jetson · 촬영 및 라벨링.** 파일에서 `classes`의 이름과 순서는 유지하고 각 큐브의 실제 색과 도구 끝 기준점을 `description`에 기록한다. 카메라를 사용하는 다른 노드를 종료하고 실행한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
nano week07_vision_control/config/vision.yaml
python3 yolo_dataset_tool.py
```

Space로 화면을 정지하고 `red_cube`, `purple_cube`, `tip` 순서로 각각 박스를 그린 뒤 Space로 확정한다. 마지막으로 tip의 기준점을 클릭해 저장한다. 없는 대상은 N으로 건너뛴다. 위치·방향·그리퍼 가림·조명을 바꾸고 빈 작업판도 촬영한다. Q 또는 Esc로 종료한다.

**Jetson · 분할, 시험 학습, 본 학습.** 같은 터미널에서 한 줄씩 진행한다. 분할 출력의 `train`과 `val`에 모두 데이터가 있어야 한다. 첫 학습은 GPU 동작 확인용이다. 본 학습이 끝난 뒤 출력된 모델을 사용한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision
python3 yolo_dataset_tool.py --prepare-only
python3 yolo_finetune.py --epochs 1 --name environment_check
python3 yolo_finetune.py --name week7_pose
```

**Jetson · 본 학습 결과 확인.** 두 파일이 생성되고, 촬영에 쓰지 않은 장면에서 배정 큐브를 움직였을 때 올바른 박스가 따라오는지 본다. 빈 작업판·가림에서도 확인하고 Q 또는 Esc로 카메라를 놓아준다. 잘못 검출하면 실패한 조건을 추가 촬영한 뒤 분할과 본 학습을 반복한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision
ls -lh week07_vision_control/models/vision_pose_best.{pt,vision.json}
cat week07_vision_control/models/vision_pose_best.vision.json
python3 yolo_pose_live.py
```

#### E. Jetson · 학습 모델을 프로젝트에 연결

**Jetson**에서 패키지를 빌드하고 프로젝트 설정을 연다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/vision
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
colcon build --base-paths week07_vision_control --symlink-install --packages-select week07_vision_control &&
  source install/setup.bash &&
  python3 -c "from week07_vision_control.vision_common import load_model; print('vision package OK')"
cd ~/term_project_wen
nano config.yaml
```

기존 `vision:` 안에서 `model_path`를 `vision/week07_vision_control/models/vision_pose_best.pt`로, `target_class`를 실제 배정 큐브의 클래스 이름(빨간색은 `red_cube`, 보라색은 `purple_cube`)으로 설정한다. `detector_config`는 촬영 때 수정한 `vision/week07_vision_control/config/vision.yaml`이다. **실습 PC**에서 제어에 쓰는 `policies/policy_final.zip`은 Git에서 받은 별도 정책이다. 첫 객체 검출은 Jetson의 YOLO가 수행하고 OpenCV는 검출 결과의 윗면과 좌표를 처리한다.

### 1.5 실습 당일 · 새 터미널 열 때마다

**실습 PC의 새 Ubuntu 터미널마다** 아래 환경을 적용한다.

```bash
# 실습 PC · Ubuntu
cd ~/term_project_wen
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source ~/term_project_wen/ros2_ws/setup_env.sh
```

**Jetson의 새 터미널마다** 수업에서 사용한 ROS 환경을 적용한다. 아래는 수업의 기본 경로다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen
source ~/ros2_base/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

양쪽 기기를 같은 실습망에 연결한다. WSL에서 Jetson 토픽이 보이지 않으면 4주차 PC–Jetson 강의자료의 유선 IP·WSL 네트워크 설정을 확인한다. 제어기는 같은 Jetson에서 찍힌 촬영 시각과 관절·FK 시각을 비교하고 PC의 단조 시계로 수신 중단을 감시한다. 장치 사이의 지연 자체를 측정할 때는 시계를 동기화한다.

## 2. 로봇팔의 현재 자세부터 읽기

### 2.1 어떤 강의 소스를 쓰는가

| 확인 대상 | 강의자료와 프로젝트의 연결 |
|---|---|
| 실제 서보와 관절각 · Jetson | 저장소의 [joints.yaml](ros2_ws/src/week06_ee_control/config/joints.yaml), [hardware_interface.py](ros2_ws/src/week06_ee_control/week06_ee_control/hardware_interface.py), [arm_driver.py](ros2_ws/src/week06_ee_control/week06_ee_control/arm_driver.py), [kinematics.py](ros2_ws/src/week06_ee_control/week06_ee_control/kinematics.py)는 6주차 제공 소스와 내용이 같다. 드라이버는 설치된 패키지의 YAML에서 관절 이름·서보 ID·부호·영점을 읽는다. |
| MuJoCo 관절 대응 · 실습 PC | **10주차 수업 자료 ZIP → 9주차 제공파일.zip → source_code/** 안의 `mujoco_ros_bridge.py`는 관절 이름으로 MuJoCo 관절과 액추에이터를 찾는다. 프로젝트의 [시뮬 환경](learning/env.py)도 같은 여섯 이름을 사용한다. `comparison_poses.yaml`은 수업의 A·B 비교 자세 예시다. |
| 9주차 비교 실습과 텀프로젝트의 차이 | 9주차 비교 노드는 `/real/joint_states`와 `/sim/joint_states`를 쓴다. 텀프로젝트에서 실물 관절을 읽는 토픽은 **`/joint_states`**다. 9주차 YAML의 관절 이름·서보 ID·부호·영점은 6주차와 같지만 속도·주기·작업 범위 설정은 다르다. 아래 실물 실행에는 Git에 포함된 6주차 패키지를 사용한다. |
| 카메라 · Jetson | 촬영·학습·단독 검출에는 1.4절의 7주차 제공 스크립트와 같은 `vision.yaml`을 쓴다. [프로젝트 비전 노드](perception/vision.py)는 수업 패키지에서 모델 로더와 YOLO 추론 함수를 불러와 배정 큐브를 찾고, 보정 결과로 로봇 기준 좌표를 발행한다. |

### 2.2 Jetson에서 드라이버 확인 → 실습 PC에서 수신 확인

Jetson에서 [6주차 제어 패키지](ros2_ws/src/week06_ee_control)를 처음 배치했거나 수정했다면 빌드한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen/ros2_ws
colcon build --symlink-install --packages-select week06_ee_control
source install/setup.bash
ros2 pkg executables week06_ee_control
```

**Jetson · 빌드 직후** 실제로 선택된 패키지 경로와 드라이버가 읽을 설정을 확인한다. 경로가 이번 프로젝트의 `ros2_ws/install` 아래이고 두 설정이 일치해야 한다. 다른 주차 작업공간이 표시되면 새 터미널에서 1.5절 Jetson 환경과 위 프로젝트의 `install/setup.bash`를 다시 적용한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen
share=$(ros2 pkg prefix --share week06_ee_control) &&
  echo "$share" &&
  cmp ros2_ws/src/week06_ee_control/config/joints.yaml "$share/config/joints.yaml" &&
  echo '프로젝트 관절 설정과 설치본 일치'
```

아래 세 노드는 **서로 다른 Jetson 터미널**에서 실행한다. 각 터미널에서 1.5절의 Jetson 환경과 `source ~/term_project_wen/ros2_ws/install/setup.bash`를 적용한다.

| 터미널 | 명령 | 확인할 것 |
|---|---|---|
| J1 | `ros2 run week06_ee_control arm_driver` | 시작 로그 `Servo torque disabled on startup`, 관절값 발행 |
| J2 | `ros2 run week06_ee_control fk_solver` | 관절값으로 계산한 손목 프레임의 위치 발행 |
| J3 | `ros2 run week06_ee_control ik_solver` | 이후 수동·정책 시험의 목표를 관절 명령으로 변환 |

PC에서 아래 명령을 실행한다. `/joint_states`에서 관절 6개, `/ee_pose`에서 `frame_id: base_link`와 위치가 보여야 한다. 두 토픽이 모두 보이면 센서 수신 확인 단계로 넘어간다.

```bash
# 실습 PC · Ubuntu
ros2 topic echo /joint_states --once
ros2 topic echo /ee_pose --once
```

## 3. 큐브 한 개의 좌표를 PC까지 보내기

1. **Jetson**에서 1.4절의 모델·설정·패키지 빌드 확인을 마친다. [설정](config.yaml)의 `vision.detector_config`, `vision.model_path`, `vision.target_class`가 실제 파일과 배정된 큐브 클래스를 가리키게 한다.
2. 카메라를 고정하고 **640×480 원본 영상의 큐브 윗면 중심**을 사용한다. [보정점 CSV](records/calibration_points.csv)에 서로 다른 위치의 픽셀 좌표와 실제 `base_link` XY(m)를 쓴다. Git 사본의 CSV에는 열 이름만 있다. Jetson에서 `nano ~/term_project_wen/records/calibration_points.csv`로 한 측정점당 한 행을 채운다. 작업 영역에 분산된 `fit` 4점 이상과 별도로 측정한 `validation` 1점 이상이 필요하다.
3. Jetson 비전 터미널에서 다음을 실행한다. 보정 명령은 지정한 YAML과 오차 CSV를 다시 쓰므로 이전 실험을 보관할 때는 다른 출력 이름을 사용한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen
source vision/install/setup.bash
source ~/week7/.venv/bin/activate
python3 -m perception.calibration --points records/calibration_points.csv \
  --output calibration.yaml --errors records/calibration_errors.csv
```

검증점의 평균·최대 오차(mm)를 기록한다. **Jetson의 새 터미널 J4와 J5 각각**에서 1.5절의 Jetson 명령을 실행한 뒤 아래 두 줄을 적용한다. 그다음 해당 번호의 프로세스만 실행한다.

```bash
# Jetson · Ubuntu
source ~/term_project_wen/vision/install/setup.bash
source ~/week7/.venv/bin/activate
```

```bash
# Jetson · Ubuntu · J4 · 카메라 영상 발행
python3 -m week07_vision_control.top_camera_publisher --ros-args \
  -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
```

```bash
# Jetson · Ubuntu · J5 · 배정 큐브 검출 및 로봇 기준 좌표 발행
python3 -m perception.vision --config config.yaml --calibration calibration.yaml
```

PC에서 `ros2 topic echo /g15/cube_observation`을 실행한다. 큐브를 옮겼을 때 `valid: true`인 JSON에서 `x_m`, `y_m`, `yaw_rad`가 실제 배치와 맞는지 확인한다. 큐브를 가리면 `valid: false`와 `reason`을 기록한다. 현재 비전 코드는 유효 검출에서 `top_face_area_px2`를 발행한다. **들림을 판정하려면** 큐브가 작업면에 있을 때와 알려진 높이만큼 올렸을 때 윗면 면적을 각각 측정해야 한다. [비전 출력](perception/observation.py) · [높이 환산](robot/adapter.py)

## 4. 실측값 채우기

**통합 전에 어디까지 성공했는지 확인한다.** 아래 순서라면 객체 검출 문제와 서보·통신 문제를 분리할 수 있다. J1~J5는 2~3절에서 실행한 Jetson 터미널이다.

| 순서 | 장비와 확인 방법 | 통과 기준 · 실패하면 볼 곳 |
|---|---|---|
| 1. 비전 단독 | Jetson에서 J4·J5를 켜기 전 1.4절 D의 `python3 yolo_pose_live.py` 실행 | 새 장면에서 배정 큐브의 박스가 움직임을 따라간다. 실패하면 카메라 입력, 학습한 모델과 짝인 JSON, 클래스 설정부터 확인한다. 종료해서 카메라를 해제한다. |
| 2. 로봇팔 단독 | Jetson에서 J1~J3를 켠 뒤 실습 PC에서 2.2절의 두 토픽 조회 | 토크를 끈 상태에서 관절 이름 6개와 손목 위치가 수신된다. PC에 안 보이면 Jetson에서 같은 토픽을 조회한다. Jetson에서도 안 보이면 J1·J2 로그와 시리얼을, Jetson에서만 보이면 두 장비의 ROS 도메인·실습망을 확인한다. |
| 3. 팀 비전 출력 | 보정 후 Jetson에서 J4·J5를 켜고 `ros2 topic echo /g15/cube_observation --once` 실행. 실습 PC에서도 같은 명령 실행 | 보이는 큐브에서 `valid: true`와 실제 배치에 맞는 XY가 양쪽에 나온다. Jetson에서도 유효하지 않으면 J4 영상, J5의 모델·클래스·보정·`reason`을 확인한다. |
| 4. 정책 입력 | 실습 PC에서 아래 `--dry-run` 모니터와 `/g15/status` 확인 | 관절·FK·큐브가 모두 최신일 때 5절 정책 점검으로 간다. YOLO는 Jetson, 강화학습 정책은 실습 PC에 두고 ROS로 관측을 전달한다. |

**비전 관측 기록 · PC WSL.** 1.5절의 PC 환경을 연 터미널에서 실행한다. 첫 번째 기록은 큐브가 정지한 위치의 오차를 측정한다. 아래 예시는 큐브를 실제로 (0.300, 0.000) m, yaw 0°에 놓았을 때의 값이다. 다른 배치에서는 자로 확인한 기준값을 입력한다. 두 번째 기록은 그리퍼가 내려가며 큐브를 가리는 구간이 대상이다. 접근 준비가 끝났을 때 별도 PC 터미널에서 제어기를 실행하고, 가림 관찰을 마치면 기록 터미널에서 Ctrl+C를 누른다.

```bash
# 실습 PC · Ubuntu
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
# 실습 PC · Ubuntu
python3 -m robot.control --mode manual --config config.yaml --dry-run \
  --record "records/monitor_$(date +%Y%m%d_%H%M%S)"
```

실측값은 PC 실행기가 읽는 [config.yaml](config.yaml)에 입력한다. 길이는 m, 각도는 rad, 시간은 s다. 저장한 설정은 실행기를 다시 띄울 때 읽힌다.

**실물 시험 전 확인** — 파지 중심 오프셋, 손목 방향 축, 작업면 높이에는 [수업자료와 시뮬레이션에서 가져온 초기값](records/g15_hold_ready.md#수업자료와-시뮬레이션에서-가져온-초기값)이 들어 있다. 세 항목이 채워져 있어 정책의 설정 검사를 통과할 수 있다. 실제 장비의 파지 중심·집게 방향·작업면을 별도로 대조한다.

| 무엇을 측정하나 | 설정 키 | 판정에 쓰이는 방식 |
|---|---|---|
| 빈 그리퍼 준비 자세와 편차 | `real.ready_joint_positions_rad`, `real.ready_tolerance_rad`, `real.joint_tolerance_rad` | 앞 5개는 팔 관절이다. 일반 정책 시작 오차는 0.05 rad, 준비 경로 추종 오차는 0.01 rad로 설정했다. 여섯째 값은 기록용이다. |
| 그리퍼 개폐 각도와 큐브를 물었을 때의 각도 범위 | `real.gripper_open_rad`, `real.gripper_open_tolerance_rad`, `real.gripper_closed_rad`, `real.grasp_gripper_range_rad` | 현재는 0.58 rad 이상을 열림으로 본다. 준비 이동 중에는 시작 시 측정한 개방각을 유지한다. |
| 손목 프레임 원점에서 실제 파지 중심까지의 XYZ, 잡는 방향의 로컬 축, 사용할 고정 pitch | `real.gripper_frame_to_grasp_center`, `real.wrist_yaw_mapping`, `real.tool_pitch_rad` | IK가 파지 중심의 목표를 손목 프레임의 목표로 바꾼다. |
| 작업면의 실제 Z, 작업면·상승 상태의 큐브 윗면 면적과 높이 차이 | `real.surface_z_m`, `real.top_face_height_calibration`의 `table_area_px2`, `raised_area_px2`, `raise_m` | 같은 카메라에서 수평인 윗면을 측정한다. 상승 면적이 작업면 면적보다 커야 현재 환산식을 쓸 수 있다. |
| 촬영부터 PC 사용까지 지연, 수동 이동·손목 회전 허용량 | `real.observation_timeout_s`, `real.manual_step_limit_m`, `real.manual_roll_limit_rad` | 전자는 관측 만료, 나머지 둘은 수동 명령 한 번의 크기를 제한한다. |
| 들어 올린 물체 중심과 실제 파지 중심의 수평 편차 | `real.grasp_xy_tolerance_m` | 현재 파지 기준은 15 mm다. 접근 정밀도 `control.xy_tolerance_m`의 초기값은 4 mm다. |

**도달성은 물체를 들기 전에 확인한다.** 시작 영역 네 모서리와 목표 중심 (0.390, 0.000) m에서 접근·집기·운반·놓기 높이를 확인한다. [드라이버 설정](ros2_ws/src/week06_ee_control/config/joints.yaml)의 X 상한 0.400 m는 **손목 프레임 기준**이다. 큐브 목표 X와 손목 X는 오프셋·자세에 따라 달라진다. 측정한 오프셋과 pitch로 IK가 실패한 위치·높이는 기록하고, 자세와 배치를 재검토한다.

## 5. 예상 명령 확인과 실물 예행

**토크와 이동은 별개다.** Jetson에서 변경한 드라이버를 빌드하고 환경을 다시 불러온다. [가상 검증 기록](records/g15_hold_ready.md)을 먼저 확인한다. 팔을 받치고 작업 반경을 비운 상태에서 유지 동작을 확인한다. 토크 요청 때는 현재 6축 위치만 목표로 삼는다. 이전 명령이 계속 들어오면 해당 발행을 중단한다. 토크 해제 시 팔이 내려올 수 있다.

**수동 점검.** 실행기는 한 번에 하나만 켠다. `--mode manual --dry-run`으로 관절·FK를 확인한다. 수동은 준비 자세와 큐브가 없어도 된다. 현재 설정의 1회 한도는 평행 이동 5 mm, 손목 회전 0.05 rad이다. 빈 그리퍼 개방은 `--grip open`으로 별도 확인한다. 시작 서비스는 `/g15/start`다.

**준비 자세만 확인.** 빈 그리퍼가 열린 상태에서 아래 미리보기를 실행한다. 카메라와 정책 모델은 필요 없다. 준비 경로의 작업면·주변 물체와의 간격은 실물에서 따로 확인한다.

```bash
python3 -m robot.control --mode ready --config config.yaml --dry-run
# 별도 PC 터미널
ros2 service call /g15/ready/start std_srvs/srv/Trigger '{}'
```

`ready_preview_complete`는 경로 계산 완료를 뜻한다. `--real`에서 `ready_reached`는 IK 응답 뒤 세 번 연속 도착을 확인했을 때 기록한다. 실제 정책에 `--prepare-first`를 붙이면 준비 이동과 정책을 한 회차로 실행한다. 이때 시작은 `/g15/start` 한 번으로 충분하고, 도착 후 촬영한 유효 큐브가 있어야 정책에 진입한다.

**정책 점검.** PC에서 먼저 다음 명령을 실행한다. 이 모드에서는 단계와 예상 목표를 로그로 확인한다. 팔이 정지해 있으면 다음 단계에 필요한 물리 피드백도 바뀌지 않는다.

```bash
# 실습 PC · Ubuntu
python3 -m robot.control --mode policy --config config.yaml \
  --model policies/policy_final.zip --dry-run \
  --record "records/policy_dry_$(date +%Y%m%d_%H%M%S)"
```

별도 PC 터미널에서 `ros2 service call /g15/start std_srvs/srv/Trigger '{}'`를 실행한다. 응답의 `success`와 `message`, 로그의 `planned`를 본다. `policy config mismatch: control`이 뜨면 실습 PC에서 현재 설정과 모델의 학습 설정을 대조한다. 로더는 모델 옆 `config_resolved.yaml`의 `task`, `observation`, `control`을 현재 설정과 비교한다. 해당 설정으로 학습한 모델과 설정을 함께 사용한다.

**실물 회차.** dry-run 실행기를 종료하고, PC에서 아래 명령으로 실물 실행기를 띄운다. 그리퍼가 비어 있고 열린 준비 자세이며 큐브가 작업면에 놓였는지 확인한다. 토크를 켜기 전 팔을 지지하고 주변을 비운다.

```bash
# 실습 PC · Ubuntu
python3 -m robot.control --mode policy --config config.yaml \
  --model policies/policy_final.zip --real \
  --record "records/real_$(date +%Y%m%d_%H%M%S)"
```

| 순서 | 실행 터미널과 명령 | 현장에서 볼 것 |
|---|---|---|
| 1 | Jetson 별도 터미널 · `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'` | 드라이버가 토크 활성화를 알리고 현재 자세를 유지한다. |
| 2 | 실습 PC Ubuntu 별도 터미널 · `ros2 service call /g15/start std_srvs/srv/Trigger '{}'` | `success: true`와 `started`. 거부되면 응답 메시지를 기록한다. |
| 3 | 실습 PC Ubuntu · `ros2 topic echo /g15/status` | `step.phase`에 대응하는 실제 동작을 대조한다. `CLOSE`는 닫기, `LIFT`는 들기, `HOLD`는 놓은 뒤 유지다. |
| 4 | 중단 시 실습 PC Ubuntu · `ros2 service call /g15/stop std_srvs/srv/Trigger '{}'` | 실행기가 목표 발행을 멈춘다. 토크 해제는 별도 명령이다. |
| 5 | 종료 시 Jetson Ubuntu · `ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'` | 낙하하지 않도록 팔을 지지한 뒤 토크 해제 로그를 확인한다. |

파지 후 큐브 밑면이 작업면보다 **10 mm 이상** 올라야 코드에서 들림으로 판정한다. 처음에는 여기까지 확인하고, 이후 운반·놓기까지 시험한다. 최종 성공은 **시작 후 30초 안에 그리퍼가 완전히 해제되고 큐브 밑면 전체가 50 × 50 mm 목표 영역 안에서 2초간 유지**되는 것이다. 실물 4회 예행은 같은 정책·설정으로 진행하고 매회 시작 위치·방향을 기록한다.

## 6. 문제 확인과 실습 종료 전 보관

| 증상 또는 로그 | 바로 확인할 곳 |
|---|---|
| `missing or stale fk` | 관절과 FK 토픽의 원본 시각이 짝을 이루는지, 최근 값의 `age_s`가 만료 시간을 넘었는지 확인한다. |
| `missing or stale cube` / `invalid cube` | 원본 JSON의 `valid`, `reason`, `session_id`, `seq`, `capture_stamp_sec`와 관절 메시지의 Jetson 시각을 확인한다. 비전 노드 재시작으로 세션이 바뀌면 PC는 이전보다 새로 촬영된 유효 프레임부터 다시 받는다. PC 실행기는 그대로 둔다. 단절로 정지한 회차는 자동 재개되지 않으므로 준비 자세와 입력을 확인한 뒤 `/g15/start`로 새 회차를 시작한다. |
| `initial cube support unconfirmed` / `missing cube height evidence` | 큐브 윗면이 가려졌는지, 면적과 두 기준 높이가 유효한지 확인한다. 그리퍼 위치만으로 큐브가 들렸다고 판단할 수 없다. |
| `grasp_lost` | 같은 시각의 그리퍼 각도, 관측된 큐브와 파지 중심의 XY 거리, 실제 미끄러짐·가림을 비교한다. |
| `IK feedback timeout` 또는 도달 불가 | J3의 `/g15/ik_status`, 변환 후 손목 XYZ, 고정 pitch와 작업 범위를 확인한다. |

각 실행 폴더의 **`control.jsonl`**에 상태가 쌓인다. `step`의 `cube_session`·`cube_seq`를 비전 기록의 `session_id`·`seq`와 맞추면 그 단계에서 사용한 프레임을 찾을 수 있다. `HOLD`에서는 같은 촬영 시각의 프레임을 한 번만 반영한다. 회차마다 아래 표에 한 줄씩 기록한다. 파지 중 미끄러짐이 보이면 접촉면에서 큐브가 미끄러지기 시작하는 기울기도 3회 측정해 해당 회차 로그와 함께 기록한다.

| 회차·커밋·정책 | 시작 XY·yaw | 마지막 성공 단계 | 실제로 본 동작 / 로그 종료 사유 | 바꾼 값과 재시험 결과 |
|---|---|---|---|---|
| | | | | |

### 실물 시험 후 제출용 파일 모으기

**하루에 끝내는 경우:** 실물 4회 예행을 마치면 Jetson의 팀 모델(`vision_pose_best.pt`와 `vision_pose_best.vision.json`), 카메라 설정(`vision.yaml`), 보정값(`calibration.yaml`)과 Jetson용 `config.yaml`을 실습 PC의 제출용 폴더에 모은다. PC용 `config.yaml`과 Jetson용 설정은 구분해 둔다. 아래 백업·복구 명령은 건너뛰고 **7절에서 최종 시뮬레이션 10회 평가 → 영상 생성 → 코드 ZIP·보고서 PDF 확인** 순서로 진행한다.

### 선택 사항 · 하루에 끝내지 못했을 때만 백업·복구

아래 명령은 장비 사용 시간이 끝나 실습을 중단할 때 쓰는 절차다. 현재 설정·모델·로그를 저장해 두고, 다음 실습 때 같은 상태에서 이어간다.

**실습 PC · Ubuntu.** 제어기와 기록을 종료한 후 아래 명령으로 PC의 실측 설정, 제어 로그와 평가 결과를 **Jetson 계정 홈**에 보관한다. 실습 PC의 홈이 초기화되어도 Jetson 사본에서 이어갈 수 있다.

```bash
# 실습 PC · Ubuntu
(
  set -e
  cd ~/term_project_wen
  read -rp 'Jetson 계정@실습망IP: ' jetson
  dest=$(ssh "$jetson" 'mkdir -p ~/term_project_wen_sessions && mktemp -d ~/term_project_wen_sessions/pc-XXXXXXXX')
  git rev-parse HEAD | ssh "$jetson" "cat > '$dest/commit.txt'"
  scp -r config.yaml records policies "${jetson}:$dest/"
  ssh "$jetson" "ls -lh '$dest'"
  echo "Jetson의 실습 PC 보관 폴더: $dest"
)
```

**Jetson · Ubuntu.** 카메라·학습 프로세스가 파일 저장을 끝낸 후, 오늘 만든 데이터와 설정을 보관한다. 아래 명령은 그날 존재하는 항목만 복사하며 마지막에 보관 목록을 표시한다.

```bash
# Jetson · Ubuntu
(
  set -e
  cd ~/term_project_wen
  mkdir -p ~/term_project_wen_sessions
  dest=$(mktemp -d ~/term_project_wen_sessions/jetson-XXXXXXXX)
  git rev-parse HEAD > "$dest/commit.txt"
  for item in config.yaml calibration.yaml records/calibration_points.csv records/calibration_errors.csv \
    vision/week07_vision_control/config vision/week07_vision_control/models vision/datasets vision/runs; do
    if [ -e "$item" ]; then cp -a --parents "$item" "$dest/"; fi
  done
  du -sh "$dest"
  ls -lh "$dest"
  echo "Jetson 실측·학습 보관 폴더: $dest"
)
```

**다음 시간.** 먼저 1.2절에서 양쪽 커밋을 확인한다. 기존 장비에 파일이 남아 있으면 마지막으로 통과한 단계부터 진행한다. 실습 PC가 초기화됐으면 1.1~1.3절 후 아래 명령으로 **실습 PC · Ubuntu**에 복구한다. 서로 다른 코드 버전이면 `config.yaml`은 `diff -u`로 비교해 실측값만 현재 파일에 반영한다.

```bash
# 실습 PC · Ubuntu
cd ~/term_project_wen
read -rp 'Jetson 계정@실습망IP: ' jetson
ssh "$jetson" 'ls -lt ~/term_project_wen_sessions/'
read -rp '복구할 pc- 폴더 이름: ' session
restore=$(mktemp -d "$HOME/term_project_wen-pc-restore-XXXXXXXX")
scp -r "${jetson}:term_project_wen_sessions/$session/." "$restore/" &&
  cat "$restore/commit.txt" &&
  cp -an "$restore/records/." records/
```

**실습 PC · Ubuntu**에서 `diff -u config.yaml "$restore/config.yaml"`로 확인하고, 같은 커밋의 새 사본이라면 `cp -i "$restore/config.yaml" config.yaml`로 복구한다. 정책을 바꿔 시험했다면 보관한 `policies/`의 모델과 학습 설정도 한 쌍으로 사용한다.

Jetson 프로젝트 폴더만 다시 받았다면 1.4절 B~C로 Git으로 받은 파일과 비전 환경을 먼저 확인한다. **Jetson**에서 아래처럼 선택한 회차를 복구한 뒤 E의 빌드와 3절 검사를 다시 한다. 보관 당시와 커밋이 다르면 설정 파일의 차이를 먼저 확인한다.

```bash
# Jetson · Ubuntu
cd ~/term_project_wen
ls -lt ~/term_project_wen_sessions/
read -rp '복구할 jetson- 폴더 이름: ' session
src="$HOME/term_project_wen_sessions/$session"
cat "$src/commit.txt"
git rev-parse HEAD
```

**Jetson · 같은 커밋으로 다시 받은 사본에서** 복구할 때 실행한다.

```bash
# Jetson · Ubuntu
if [ "$(cat "$src/commit.txt")" = "$(git rev-parse HEAD)" ]; then
  for item in config.yaml calibration.yaml records vision; do
    if [ -e "$src/$item" ]; then cp -Ri "$src/$item" .; fi
  done
fi
```

팀 인계에는 두 보관 폴더 이름, 마지막 성공 단계와 다음 할 일을 남긴다. Jetson 계정도 실습 후 초기화되는 환경이면 퇴실 전에 두 보관 폴더를 팀이 다음 시간에 접근 가능한 곳에 복사하고 다시 열어 확인한다. GitHub만 쓸 수 있다면 팀이 공유할 수 있는 자체 학습 결과·실측 파일·로그만 묶어 팀 저장소의 GitHub Release 첨부로 보관한다. 이 버전에 포함된 7주차 소스와 시작 가중치는 Git에서 복구한다. 원격 Git에 push한 코드와 장비에서 생성한 모델·라벨·로그는 따로 보관된다.

## 7. 최종 시뮬레이션과 제출

실물 시험 전 PC에서 `python3 -m pytest -q tests/test_sim_real_parity.py`를 실행하면 같은 시뮬 관절·큐브 상태를 시뮬 제어기와 실물 어댑터에 넣어 단계와 명령을 비교한다. 실측 전 파지 XY 허용 거리 10 mm를 택한 근거는 [비교 실험 기록](records/sim_real_parity.md)에 있다.

WSL에서 최종 선택한 모델과 그 설정을 `policies/`에 한 쌍으로 둔다. 아래 명령은 해당 폴더의 모델로 평가와 영상을 실행한다. 출력 위치는 매번 새로 지정한다.

```bash
# 실습 PC · Ubuntu
cd ~/term_project_wen
out="records/evaluation_$(date +%Y%m%d_%H%M%S)"
python3 -m learning.evaluate --mode check --config config.yaml --check-success
python3 -m learning.evaluate --mode evaluate --run "$PWD/policies" \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output "$out"
python3 -m learning.evaluate --mode video --run "$PWD/policies" \
  --seeds 0 1 2 3 4 5 6 7 8 9 --output "$out/seed_0_9.mp4"
```

`trials.csv`에서 회차별 시작 배치·종료 원인을, `summary.json`에서 성공 횟수를 확인한다. 영상에는 성공·실패 10회 전체와 마지막 집계가 보여야 한다. 제출물은 **코드·모델·설정·실행법 ZIP, 보고서 PDF, 시뮬 영상 1개**다. 보고서에는 같은 조건의 기본·개선 방법 비교, 실제로 확인한 문제와 조정 결과, 팀원별 수행 근거를 넣는다. [정책 선택 기록](records/policy_selection.md) · [패키징 절차](docs/practice.md)
