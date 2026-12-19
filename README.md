# RL Cube Manipulation · 15조 Advanced Pick and Place

002분반 15조 · 이도헌, 박한별, 곽동헌

## 12월 19일 최종 평가 · GA3B

[평가 기록 및 모델](evaluation_1219/) · [Jetson 실행 매뉴얼](evaluation_1219/jetson/Jetson_Evaluation.md) · [Seed 0~9 영상](evaluation_1219/video/G15_Advanced_GA3B_Seed0-9.mp4) · [실물 기록](evaluation_1219/results/GA3_comparison.csv)

기존 실습 Jetson에서 기본 GA3B를 선택하는 명령은 `bash ~/arm50-1219/session.sh ga3b`입니다. 아래는 이전 개발 기록입니다.

## 12월 18일 실물 시험과 YOLO 추가 학습

[실험 보고서](docs/final.md) · [실물 성공 설정과 후속 후보](policies/final/) · [실물 로그](records/final/) · [새 YOLO 모델](vision/experiments/g15_joint253_v1/candidate/) · [253장 데이터셋](vision/datasets/g15_253/)

12월 18일의 실물 성공 설정은 **fine9**입니다. **fine10**은 사전 점검에서 멈췄습니다. 실물 성공 회차에 사용한 기존 YOLO와 추가 학습한 후보를 별도 경로로 구분했습니다. 아래 설명에는 이전 실험의 내용도 포함됩니다.

## 12월 16일 G15 이동 절차를 유지한 하강 XY 보정

[새 모델](policies/descend_xy_sac/policy_final.zip)은 12월 16일 실물 기록에 쓰인 [기존 SAC](policies/descend_ftpc_n_s12/policy.zip)의 접근·운반 출력을 그대로 쓴다. 하강 정렬(`ALIGN_DESCEND`)에서만 기존 SAC의 XY 출력 75%와 새로 학습한 SAC의 출력 25%를 합친다. 보정 한도는 기존과 같은 축별 ±2 mm다. 높이, 손목, 집게, 단계 전환과 안전 검사는 원래 제어기가 담당한다.

기존 `--from-current` 실행 절차에서 모델 인자만 `--model policies/descend_xy_sac/policy_final.zip`으로 바꿔 선택한다. 이 브랜치의 [정책 코드](learning/descend_xy.py)와 모델 폴더의 설정 파일이 함께 필요하다. 원본 경로와 기본 설정은 유지했다. 새 정책의 실물 동작은 아직 검증하지 않았다. [시뮬레이션 비교와 오프라인 G15 검사, 학습 재현 방법](records/descend_xy_sac/README.md)을 확인한다.

## 로봇팔 전체 동작을 강화학습으로 제어하는 실험

`codex/arm-rl-retrain`의 [기본 정책](records/arm_rl/README.md)은 0.05초마다 XYZ 이동량, 손목 기울기와 집게 방향, 집게 개폐를 결정한다. [집기 방향을 SAC로 보정하는 모델](policies/arm_rl_sac/policy_final.arm.zip)은 이 정책을 고정하고 집기 직전과 닫기 시작 시점에만 현재 큐브 관측으로 집게 방향을 조정한다. 두 모델 모두 MuJoCo 전용이며 8단계 제어기를 거치지 않는다.

```bash
python -m learning.evaluate --mode evaluate --run policies/arm_rl_sac --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/arm_sac_replay
python -m learning.evaluate --mode evaluate --run policies/arm_rl_yaw --policy best --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/arm_replay
```

공식 10회는 두 모델 모두 성공했다. 새 배치 100회에서 기본 정책은 94회, SAC 보정 모델은 100회 성공했다. 같은 배치에 관측 오차를 넣으면 각각 94회와 98회였다. [SAC 학습과 비교 기록](records/arm_rl_sac/README.md)에 재현 명령과 실패 사례가 있다. 아래 실물 절차는 기존 12차원 관측·2차원 행동 SAC와 8단계 제어기를 사용한다.

## 기존 프로젝트와 실물 실행 방식

무작위로 배치된 25 mm 큐브를 인식하고, 로봇팔로 집어 50 mm 목표 영역에 놓는 임베디드 시스템 텀프로젝트다. **SAC가 접근·운반 단계의 XY 이동을 결정하고, 단계 제어기가 높이·손목·그리퍼를 제어한다.**

**MuJoCo 시뮬레이션과 PC 실물 실행기가 같은 8단계 제어기와 정책 관측 함수를 사용한다.** SAC 학습·평가 결과는 [실험 기록](records/reward_experiments.md)에 있다. PC 수동·정책 실행기와 Jetson FK·IK는 합성 입력으로 검사했다. 실물에서 측정할 값과 도달성 점검 절차는 [실습서 8.6절](docs/practice.md#86-실물-시험-전에-한꺼번에-확인할-항목)에 있다.

Jetson에서 팀 모델로 큐브 중심과 방향을 추정해 PC로 보낸다. 현장 보정점 측정, 정지 영상 검사, ROS 관측 발행 절차는 [실습서 7절](docs/practice.md#7-좌표-보정과-방향-추정-구현)을 따른다.

먼저 이 README의 과제 조건·환경 제약·역할·파일 설명을 읽고, [docs/practice.md](docs/practice.md)의 단계별 구현과 장비 점검을 진행한다. 강의 원본 `practice.md`와 이 프로젝트 실습서를 구분한다.

### 저장소 준비

```bash
git clone https://github.com/03leedo/rl-cube-manipulation.git ~/term_project
cd ~/term_project
```

기존 [scripts/setup_wsl.sh](scripts/setup_wsl.sh)는 **WSL Ubuntu 22.04 전용** 설치 스크립트다. ROS·시스템 패키지 설치와 업그레이드를 수행하므로 새 환경을 준비할 때 내용을 확인하고 실행한다. 이미 준비된 환경이면 실습서 3절의 환경 검사를 먼저 수행한다. 이번 저장소 구성 작업에서는 설치 스크립트를 실행하지 않았다.

```bash
bash scripts/setup_wsl.sh
```

새 PC 터미널마다 다음 환경을 적용한다. Jetson은 기존 비전 환경을 사용한다.

```bash
cd ~/term_project
source /opt/ros/humble/setup.bash
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export ROS_DOMAIN_ID=15
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

## 1 먼저 이해할 프로젝트 내용

### 1.1 목표와 공식 성공 조건

| 구분 | 적용 조건 |
|---|---|
| 과제 등급 | Advanced 단일 큐브 Pick-and-place, 환산계수 1.0 |
| 장비 | 수업용 로봇팔·작업판·카메라, 배정 색상의 한 변 25 mm 큐브 1개 |
| 기준 좌표 | 로봇 베이스의 `base_link`; 위치는 m, 각도는 rad |
| 시작 위치 | 큐브 중심 X 0.270~0.330 m, Y −0.060~0.060 m |
| 시작 방향 | yaw −π~π에서 무작위 배치 |
| 로봇 시작 상태 | 큐브에 접촉하지 않은 빈 그리퍼 준비 자세 |
| 실물 배치 | 검사자가 지정한 위치에 각 축 ±5 mm 이내로 배치 |
| 목표 영역 | 중심 (0.390, 0.000) m의 50 × 50 mm 정사각형; 목표 큐브 없음 |
| 수행 조건 | 실제 잡기 → 작업면에서 들어 올리기 → 운반 → 내려놓기 → 완전 해제 |
| 최종 성공 | 큐브가 작업면에 놓이고, 밑면 전체가 목표 영역 안에 연속 2초 유지 |
| 제한 시간 | 시작 신호부터 위 2초 유지 완료까지 총 30초 |

목표 영역의 범위는 X 0.365~0.415 m, Y −0.025~0.025 m다. 큐브 중심만 들어오거나 그리퍼로 잡은 채 유지하면 성공이 아니다. 회전된 밑면의 네 꼭짓점과 실제 안착·해제 상태를 함께 확인한다.

작업판의 빨간 인쇄점 (0.270, 0.000)은 베이스 원점이 아니다. 체커 한 칸 60 mm와 목표 영역 50 mm도 구분한다. 시작 배치의 ±5 mm는 카메라 인식 오차 허용 기준을 뜻하지 않는다.

공식 근거는 `TERM_PROJECT.pdf` 1~4쪽이다. 제안서의 이 조건을 임의로 완화하지 않는다.

### 1.2 전체 구현 방식

시스템은 다음 흐름으로 동작한다.

**카메라 영상 → 큐브 검출·방향 추정 → 로봇 좌표로 변환 → 단계와 목적지 결정 → SAC의 XY 행동 → IK·그리퍼 명령 → 모터 구동 → 관절·영상 피드백**

| 단계 | 하는 일 | 다음 단계로 넘어가는 근거 |
|---|---|---|
| 접근 | 큐브 위로 SAC 수평 이동 | 실제 그리퍼 위치가 접근 목표에 도달 |
| 정렬·하강 | 손목 방향과 집기 높이 조절 | 위치·높이·방향 조건 충족 |
| 잡기 | 그리퍼 닫기 | 명령뿐 아니라 물체 상태 확인 |
| 들어 올리기 | 운반 높이까지 상승 | 큐브가 실제로 함께 올라간 근거 |
| 운반 | 목표 영역으로 SAC 수평 이동 | 목표 부근에 안정적으로 도달 |
| 내려놓기·해제 | 작업면으로 내려 완전히 개방 | 실제 안착과 해제 확인 |
| 그리퍼 분리 | 큐브를 건드리지 않도록 이동 | 큐브가 그리퍼에서 분리됨 |
| 유지 확인 | 최종 상태를 연속 관찰 | 2초 유지 및 전체 30초 조건 충족 |

제안서의 단계·XY 오차 관측을 실습서에서 **단계 one-hot 8개 + 정규화한 XY 오차 2개 + 직전 XY 행동 2개 = 총 12개**로 구체화했다. 행동은 `[-1, 1]` 범위의 XY 두 값이다. 직전 행동은 기본형·개선형 모두 같은 형식으로 제공한다.

정책은 접근·운반에서 수평 이동을 결정한다. 나머지 단계에서도 물리 시간은 진행하고, 단계 제어기는 같은 성공·시간 규칙을 사용한다. 관측이 끊기거나 IK가 실패하면 이전 좌표를 계속 정상 관측처럼 사용하지 않는다.

### 1.3 비교실험과 모델 선택

기본형은 같은 이동 단계에서 목적지에 가까워지는 변화와 최종 과제 성공을 보상한다. 개선형은 동일한 보상에 `−λ × ||현재 XY 행동 − 직전 XY 행동||²` 항목 하나를 추가한다.

- 관측·행동·네트워크·학습 Step 수·제어 주기·시작 배치는 두 모델에서 같게 맞춘다.
- 단계가 바뀌면서 목적지가 변경된 거리 차이를 접근 보상에 섞지 않는다.
- 개발용 seed로 조정한 뒤, 제안서대로 Seed 0~9의 동일한 10개 배치에서 비교한다.
- 성공 횟수를 먼저 보고, 같으면 평균 행동 변화량이 작은 모델을 우선한다. 소요 시간과 실물 수행도 확인한다.
- 조기 실패나 정지 때문에 행동 변화량만 작아진 결과를 개선으로 해석하지 않는다.
- 개선형이 더 나쁘면 기본형을 선택하고 이유를 설명한다.
- Seed 0~9를 모델 선택에도 썼다면 보고서에 밝힌다. 선택 후 정책·설정을 고정하여 제출 영상을 촬영한다.

### 1.4 평가를 위해 남길 결과

| 항목 | 배점 | 준비할 근거 |
|---|---:|---|
| 시뮬레이션 | 10 | 최종 10회 전체 영상, Seed·배치·성공·종료 원인; 8회 이상 성공 시 이 항목 만점 |
| 실물 수행 | 30 | 4회 중 상위 3회 정성 점수; 회당 완성도 5·안정성 3·관측 대응 2 |
| 설계 적절성 | 20 | 관측·행동·보상·실물 대응의 정의와 선택 근거 |
| 비교실험 | 10 | 같은 조건의 기본형·개선형 수치·영상·로그와 선택 이유 |
| 문제 해결·분석 | 10 | 원인 확인 → 수정 → 전후 결과 → 남은 한계 |
| 개인 기여·질의응답 | 20 | 담당 산출물, 문제 해결·협업 기록, 전체 시스템 설명 |

계획서 자체는 비채점이다. 팀 공통 80점과 개인 20점을 합산하며 Advanced는 계수 1.0을 적용한다. 실물 성공 횟수를 그대로 점수로 환산하지 않는다. 개인 평가는 모두 A를 목표로 준비하지만 실제 점수는 개인별로 결정된다.

## 2 기기별 역할과 실행 위치

| 기기 | 사용하는 환경 | 실제로 실행할 내용 |
|---|---|---|
| Windows PC | 탐색기·PowerShell | 원본 압축 해제, WSL 확인, 파일 이동·백업, 제출 영상 확인 |
| 같은 PC의 WSL2 | Ubuntu 22.04, ROS 2 Humble, PC용 Python venv | MuJoCo·Gymnasium, SAC 학습·평가·영상 생성, 실물 운용 시 정책·단계 제어 |
| Jetson | 분반 계정, 기존 ROS 2·카메라·NVIDIA CUDA 환경 | 카메라·YOLO·좌표 변환, FK·IK, 관절 드라이버 |
| 로봇팔 | Jetson USB Serial 연결 | 관절·손목·그리퍼를 통한 실제 작업 |
| 상단 카메라 | 수업 방식으로 Jetson 연결 | 작업판과 큐브 영상 수신 |
| 작업판·큐브 | 카메라 시야 안의 고정 위치 | 좌표 보정, 집기·놓기, 시험 배치 |

PC와 Jetson은 수업의 유선 네트워크로 연결한다. 학습에는 로봇이 필요 없지만, 실물 적용 전에 제어점·높이·그리퍼·좌표를 실제 장비에서 검증해야 한다. 게임패드는 초기 수동 점검에 선택적으로 사용하며 최종 정책 운용과 동시에 명령을 보내지 않는다.

## 3 공통 개발 환경 제약

다음은 수업 환경을 바탕으로 정한 팀 공통 개발 규칙이다. 과제의 공식 조건과 구분하되, 팀원마다 다른 해석으로 코드를 연결하지 않도록 동일하게 적용한다.

### 3.1 운영체제와 Python 환경

| 대상 | 공통 기준 | 제약 |
|---|---|---|
| PC | WSL2 Ubuntu 22.04·ROS 2 Humble·시스템 Python 기반 venv | Bash 명령을 PowerShell에 실행하지 않음 |
| PC venv | `~/term_project/.venv` | `--system-site-packages`로 ROS Python 접근; NumPy·rclpy 호환성 확인 |
| Jetson | 수업에서 정상 동작하던 ROS 2·카메라·CUDA 환경 | PC의 venv·바이너리 패키지를 그대로 복사하지 않음 |
| Jetson 비전 | 기존 비전 venv; 수업 기본 경로는 `~/week7/.venv` | 실제 설치 경로 확인 후 사용; NVIDIA torch·OpenCV를 임의 교체하지 않음 |
| 장비 계정 | 수요일 분반에 배정된 실제 계정 | 다른 계정의 절대 경로·설정을 그대로 복사하지 않음 |

PC의 시작 의존성은 제공된 11주차 `requirements.txt`를 따른다. 아래는 **제공 자료의 버전 기준**이며 현재 장비에 설치되어 있음을 뜻하지 않는다.

| 패키지 | PC 기준 버전 |
|---|---|
| NumPy | 1.26.4 |
| Gymnasium | 1.3.0 |
| MuJoCo | 3.11.0 |
| PyYAML | 6.0.3 |
| Stable-Baselines3 | 2.9.2 |
| PyTorch | 2.9.1, PC에서는 CPU 배포판 사용 |
| TensorBoard | 2.20.0 |
| OpenCV Python | 4.11.0.86 |

Jetson 비전 자료는 NVIDIA torch 2.4·CUDA 12.2 환경과 Ultralytics 8.3.253을 기준으로 작성되어 있다. 팀 장비에서 import·CUDA·torchvision 연산·cv_bridge·카메라 입력을 확인한 환경을 보존한다. PC용 requirements를 Jetson에 설치하지 않는다. 버전을 변경하면 이유와 실제 버전을 기록하고 관련 실행을 재검증한다.

### 3.2 ROS 통신과 프로세스

양쪽 기기의 새 터미널마다 해당 ROS setup·venv·workspace overlay를 적용하고 다음 값을 맞춘다.

```bash
export ROS_DOMAIN_ID=15
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

- Topic 이름·메시지 타입·QoS를 송수신 양쪽에서 맞춘다. Ping 성공만으로 ROS 연결을 완료 처리하지 않는다.
- 같은 시리얼 포트를 여는 드라이버는 하나만 실행한다. 수업 기본 장치는 `/dev/ttyACM0`이며 실제 장치와 권한을 확인한다.
- 카메라도 수집 도구·라이브 도구·ROS 노드가 중복 점유하지 않도록 한다.
- `week06_ee_control` 이름을 재사용하므로 프로젝트 overlay 경로를 확인한다. 이전 주차 노드와 동시에 실행하지 않는다.
- 정책 실행기와 게임패드 실행기가 동일 목표 Topic에 동시에 명령을 발행하지 않는다.
- 토크는 기본 OFF로 시작한다. dry-run에서는 모터 목표를 발행하지 않는다.

### 3.3 좌표와 데이터 계약

| 항목 | 팀 공통 정의 |
|---|---|
| 위치·방향 | `base_link`, m·rad |
| 영상 좌표 | 카메라 출력 기준 640×480; 해상도 변경 시 보정도 재검증 |
| 그리퍼 제어점 | 실제 잡는 중심; 기존 FK 프레임과의 변환을 명시 |
| 관측 배열 | float32, 12개, 순서 고정 |
| 행동 배열 | float32, XY 2개, 각 성분 −1~1 |
| 큐브 관측 | 위치·방향·valid·프레임·시각·seq를 한 관측으로 관리 |
| 무효 관측 | valid=false와 무효 좌표; 마지막 좌표를 정상값처럼 재사용하지 않음 |
| 관측 계약 버전 | `g15_xy_phase8_prev2_v1`; 필드·순서·정규화 변경 시 버전 변경 |

상단 영상의 pixel z=0은 깊이 관측이 아니다. 정확한 큐브 높이를 측정했다고 가정하지 않는다. 큐브의 세계 yaw와 wrist roll도 같은 값이 아니므로 자세에 따른 변환을 검증한다.

정규화, action scale, 그리퍼 중심 오프셋은 학습·평가·실물 추론에서 동일하게 사용한다. 원본 15차원/XYZ 3차원 모델과 새 12차원/XY 2차원 모델을 혼용하지 않는다.

### 3.4 시간과 제어

- 시뮬레이션은 MuJoCo의 누적 물리 시간, 실물은 시작 신호 이후 monotonic 경과 시간을 사용한다.
- 집기·상승·통신·대기·해제·2초 유지도 30초 안에 포함한다.
- 실습서의 정책 주기 0.05초와 목표 재발행 25 Hz는 개발 시작안이다. 실물에서 측정한 뒤 확정한다.
- 기존 IK는 0.25초보다 오래된 목표를 사용하지 않고, 드라이버는 300 ms 단절 시 hold한다. 정책 추론과 유효 목표 재발행을 구분한다.
- 오래된 명령에 새 시각만 붙여 무한 재발행하지 않는다. hold는 토크 OFF와 다르다.
- 위치·높이·허용 오차·보상 계수의 미정 값은 설정에서 명시하고, 실행 전에 검증한다. null을 자동으로 0으로 바꾸지 않는다.

### 3.5 파일과 실험 관리

- 개발 루트는 각 Linux 계정의 `~/term_project`로 통일한다.
- `imports/`의 원본 사본은 보존하고 실행용 사본을 수정한다.
- 경로는 설정으로 관리한다. PC와 Jetson의 홈 경로가 같다고 가정하지 않는다.
- 코드·공통 설정 변경 시 담당자와 이유를 기록한다. 공통 계약 변경은 관련 팀원과 맞춘다.
- `runs/`는 실행 이름별로 분리하고 이전 결과를 자동 삭제하거나 덮어쓰지 않는다.
- 정책 ZIP과 관측 버전·정규화·행동 크기·실제 설정을 한 세트로 보관한다.
- 최종 시험 중에는 정책·파라미터를 바꾸지 않는다. 변경했다면 영향을 받은 검증을 다시 수행한다.

## 4 팀원별 담당 내용과 개인 질의응답

**한 사람당 한 영역을 책임지고, 새로 작성할 핵심 Python 파일은 총 5개로 줄인다.** 파일 수는 1개·3개·1개지만, 인식의 데이터·보정과 제어의 기존 ROS 코드 수정·실물 시험까지 포함한 분담이다. 담당 파일 수를 개인 기여 점수로 해석하지 않는다.

| 담당 | 자기 영역과 기기 | 핵심 파일 | 한 문장으로 설명할 역할 |
|---|---|---|---|
| 박한별 | 인식 / Jetson·카메라 | `perception/vision.py` | 영상에서 큐브의 로봇 좌표·방향·관측 유효성을 만든다 |
| 이도헌 | 환경·학습·평가 / WSL PC | `learning/env.py`, `train.py`, `evaluate.py` | 과제를 시뮬레이션하고 수평 이동 정책을 학습해 같은 조건으로 비교한다 |
| 곽동헌 | 단계 제어·실물 통합 / WSL·Jetson·로봇팔 | `robot/control.py` + 기존 6주차 패키지 | 정책 행동을 단계·IK·관절·그리퍼 명령으로 바꾸고 실물 동작을 검증한다 |

### 4.1 박한별 — 인식 결과가 믿을 만한 이유 설명

- **입력:** 같은 프레임의 카메라 영상·YOLO 중심/ROI·촬영 시각, 보정값.
- **처리:** 검출 → 픽셀을 `base_link` 좌표로 변환 → 모서리 방향 추정 → 신뢰도·미검출 판단.
- **출력:** `/g15/cube_observation`의 XY(m), yaw(rad), valid, seq, 시각.
- **기존 코드 담당:** 7주차 촬영·라벨·YOLO 학습 도구, detector·카메라 설정, 팀 모델·메타데이터. 새 인식 파일과 연결할 동일 프레임 데이터 전달도 담당한다.
- **검증 자료:** 보정에 쓰지 않은 위치의 실제 좌표/추정 좌표/오차, 회전 사례, 가림·미검출 시 invalid 처리 기록.
- **완료 기준:** 큐브 이동·회전에 맞춰 좌표·방향이 바뀌며, 가려진 큐브를 계속 정상 관측으로 보내지 않는다.

개인 질의 예시: “픽셀을 어떻게 m로 바꾸었나?”, “보정점과 검증점을 왜 나누었나?”, “정사각형의 방향 모호성은 어떻게 처리했나?”, “카메라가 움직이거나 큐브가 가려지면 어떻게 되는가?”

설명 순서는 `vision.py`의 좌표 변환 함수 → 실제 오차표 → invalid 발행 사례로 잡는다. 인식의 XY와 yaw만으로 큐브 높이를 직접 측정했다고 설명하지 않는다.

### 4.2 이도헌 — 정책이 무엇을 배우고 개선을 어떻게 확인했는지 설명

- **입력:** 공통 과제·제어 설정, 시뮬레이션 상태, 12차원 정책 관측.
- **처리:** 환경의 reset/step·보상·성공 판정 구현 → SAC 학습 → 같은 학습량·배치로 기본형/개선형 비교.
- **출력:** XY 행동 2개를 출력하는 최종 정책, 대응 설정, 10회 결과·비교표·영상.
- **기존 코드 담당:** 11주차 환경·학습 코드 재사용, MuJoCo XML·접촉·높이·actuator 검토. 원본 접촉 성공을 실제 Pick-and-place 성공으로 변경한다.
- **검증 자료:** 관측 순서·정규화 표, 보상 계산 예, 경계 상황의 성공 판정 검사, 같은 seed의 모델별 결과.
- **완료 기준:** 다른 팀원이 최종 모델과 설정으로 평가를 재실행하고 결과의 성공/실패 근거를 확인할 수 있다.

개인 질의 예시: “관측 12개와 행동 2개는 무엇인가?”, “SAC가 직접 결정하는 부분은 어디인가?”, “급변 패널티를 왜 넣었나?”, “중심만 목표에 들어오면 왜 실패인가?”, “같은 조건으로 비교했다는 근거는 무엇인가?”

설명 순서는 `env.py`의 관측·보상·판정 → `train.py`의 설정 → `evaluate.py`의 비교 결과다. 개선 효과와 성공률은 실제 측정 결과로 설명한다.

### 4.3 곽동헌 — 정책 출력이 실제 움직임이 되는 과정 설명

- **입력:** 큐브 관측, `/joint_states`, FK의 `/ee_pose`, SAC의 XY 행동, 공통 설정.
- **처리:** 관측 유효성 확인 → 8단계 전환 → 목표 XYZ·손목·그리퍼 결정 → IK·관절 명령.
- **출력:** `/target_pose`, `/gripper_open`, `/g15/wrist_roll_target`, 단계·시간·종료 사유 로그.
- **기존 코드 담당:** `ik_solver.py` TODO와 손목 입력 확장, `fk_solver.py`의 제어점 확인, `arm_driver.py`·통신·`joints.yaml` 설정. 원본 제공 부분과 직접 수정한 부분을 구분한다.
- **검증 자료:** 제어점 보정, 목표 도달성, 단계 전환 로그, 관측 단절·IK 실패 처리, 실물 4회 결과.
- **완료 기준:** 정책의 XY 출력이 실제 이동을 결정하고 집기·들기·운반·해제까지 자율 수행한다.

개인 질의 예시: “FK와 IK는 각각 어디에 쓰이는가?”, “큐브 yaw를 손목 각도로 바로 쓰면 안 되는 이유는?”, “SAC와 단계 제어기는 무엇을 나누어 맡나?”, “관측이 끊기면 어떻게 하나?”, “목표 X=0.39 m의 도달성을 어떻게 확인했나?”

설명 순서는 `control.py`의 단계 전환 → 수정한 IK 입력 → 실제 관절·실패 로그다. 토크 OFF와 명령 timeout 시 자세 유지는 다른 동작임을 설명한다.

### 4.4 공동 경계와 기여 기록

| 합의할 항목 | 주 담당 → 함께 확인 | 고정할 내용 |
|---|---|---|
| 인식 → 제어 | 박한별 → 곽동헌 | base_link·m/rad·같은 프레임·valid·수신 만료 규칙 |
| 학습 → 제어 | 이도헌 → 곽동헌 | 관측 12개 순서·정규화·XY 행동 크기·모델/설정 버전 |
| 제어 → 환경 | 곽동헌 → 이도헌 | 같은 단계 제어 클래스·전환 조건·시간·물리적으로 가능한 높이 |
| 최종 결과 | 전원 | 시뮬레이션 판정·영상·실물 결과와 실패 이유 일치 |

각자 자기 폴더의 함수를 나누어 구현하고, 다른 사람 폴더를 고치면 담당자에게 변경 이유와 검사 결과를 공유한다. `config.yaml`은 항목별 담당자를 정한다. 역할 분담은 계획이며, 개인 기여는 실제 수행한 코드 변경·실험·문제 해결로 기록한다.

새 기여 문서를 늘리지 않고 **README의 아래 표를 작업 후 갱신**한다. 아래는 팀원 본인이 수행한 작업을 기록하는 표다. 이번 공통 제어기 구현은 Codex가 작성한 지원 코드이며, 담당자의 직접 구현·실물 검증 성과로 대신 기록하지 않는다.

| 담당 | 실제 변경 파일·함수 | 해결한 문제·선택 이유 | 확인 자료·측정값 | 다른 팀원의 재실행 확인 |
|---|---|---|---|---|
| 박한별 | 구현 후 작성 | 구현 후 작성 | 구현 후 작성 | 확인 후 작성 |
| 이도헌 | 구현 후 작성 | 구현 후 작성 | 구현 후 작성 | 확인 후 작성 |
| 곽동헌 | 구현 후 작성 | 구현 후 작성 | 구현 후 작성 | 확인 후 작성 |

전원은 “전체 데이터 흐름, SAC와 단계 제어의 경계, 공식 성공 조건, 개선형의 차이, 대표 실패 원인”을 설명할 수 있어야 한다. 개인 질의 준비는 자기 파일의 **입력 → 핵심 처리 → 출력 → 실제 검증 결과** 순서로 연습한다.

## 5 실제 저장소 구조와 파일 역할

기존 저장소의 `models/`, `policies/`, `ros2_ws/`, 설치 스크립트는 유지하고, 비어 있던 `sim/` 대신 `learning/`을 사용한다. 별도 `project/` 폴더 없이 **저장소 루트가 실행 기준 경로**다.

```text
rl-cube-manipulation/
├── README.md
├── docs/practice.md             단계별 실습서
├── perception/                  박한별 · Jetson 인식
│   ├── __init__.py
│   ├── calibration.py           보정과 독립 검증점 오차
│   ├── observation.py           윗면 모서리·중심·방향
│   └── vision.py                Jetson 관측 발행·정지 영상 검사
├── learning/                    이도헌 · WSL 환경·학습·평가
│   ├── __init__.py
│   ├── env.py
│   ├── train.py
│   └── evaluate.py
├── robot/                       곽동헌 · WSL 단계 제어·실물 통합
│   ├── __init__.py
│   ├── control.py               공통 단계 제어 및 CLI
│   ├── adapter.py               측정값·정책·기구학 변환
│   └── runner.py                ROS 수신·회차·발행·기록
├── config.yaml                  공통 설정 템플릿
├── calibration.yaml             미보정 상태의 보정 결과 템플릿
├── requirements.txt             기존 PC 의존성
├── scripts/setup_wsl.sh          기존 WSL 설치 스크립트
├── models/                      MuJoCo XML·mesh를 배치할 위치
├── policies/                    최종 정책·확정 설정을 배치할 위치
├── ros2_ws/src/week06_ee_control/  Jetson 드라이버·FK·IK 패키지
├── vision/                      기존 7주차 YOLO 도구·ROS 패키지 위치
├── records/                     검증·실물·비교 기록
├── tests/test_phase_controller.py 공통 제어기의 전환·시간·실패 검사
└── .gitignore                   환경·학습 중간 결과 등 제외 규칙
```

`models/`, `policies/`, `vision/`, `records/`는 자산과 기록을 배치할 위치다. 카메라 보정점과 독립 검증점은 [실측점 입력 양식](records/calibration_points.csv)에 기록한다. `.venv/`, `imports/`, `runs/`, `delivery/`와 ROS 빌드 결과는 준비·실행 시 생성된다.

| 파일 | 내용·담당 | 구현 후 입력 → 출력 |
|---|---|---|
| [perception/vision.py](perception/vision.py) | 박한별: 보정값 읽기, 픽셀→base_link, yaw·valid·시간, ROS 발행 | 같은 프레임의 검출·영상 → 큐브 관측 패킷 |
| [learning/env.py](learning/env.py) | 이도헌: 설정, 관측, 보상, 성공 판정, reset/step/render | XY 행동 2개 → 관측 12개·보상·종료·info |
| [learning/train.py](learning/train.py) | 이도헌: SAC 생성·학습·저장, baseline/smooth 선택 | 설정·seed·Step → 정책 ZIP·확정 설정·로그 |
| [learning/evaluate.py](learning/evaluate.py) | 이도헌: check/view/evaluate/compare/video 모드 | 정책·seed 또는 CSV → 검사·평가·비교표·영상 |
| [robot/control.py](robot/control.py) | 곽동헌: 공통 PhaseController, manual/policy 모드, ROS 입출력·timeout | 실제 상태·XY 행동 → 단계·EEF·손목·그리퍼 명령 |
| [config.yaml](config.yaml) | 이도헌: task/model/observation/training/reward; 박한별: vision; 곽동헌: control/real | 모든 실행의 공통 계약. null 값은 실측·검증 후 입력 |
| [calibration.yaml](calibration.yaml) | 박한별: 영상 크기·변환·방향 보정·검증 결과 | 현재 `calibrated: false`; 임의의 단위행렬로 성공 처리하지 않음 |
| [requirements.txt](requirements.txt) | 기존 PC 패키지 버전. Jetson에 설치하지 않음 | PC Python 환경 |
| [scripts/setup_wsl.sh](scripts/setup_wsl.sh) | 기존 WSL 설치 절차 | ROS 2·PC venv 준비 |
| `models/` | 이도헌·곽동헌: pickplace_scene.xml, physicai_arm.xml, robot.xml, assets | 강의 모델을 복사·수정한 뒤 시뮬레이션에서 사용 |
| `policies/` | 이도헌: 최종 policy_final.zip와 config_resolved.yaml | 실물·제출용 최종 모델과 대응 설정 |
| `ros2_ws/src/week06_ee_control/` | 곽동헌: 기존 arm_driver, hardware_interface, fk_solver, ik_solver, kinematics, joints.yaml | 실제 관절·FK·IK·드라이버. 강의 코드 배치 후 존재 |
| `vision/` | 박한별: 기존 촬영·라벨·YOLO 학습 도구, 카메라/검출 패키지와 모델 | 원본 도구를 재사용하며 새 좌표·방향 처리와 연결 |
| `records/` | 각 담당자: 보정 오차·비교·실물·실패 로그 | 개인 기여·설계·분석의 실제 근거 |

환경은 `robot.control.PhaseController`를 사용하고, 실물 정책 실행은 `learning.env.build_observation`을 사용하도록 구현한다. ROS import·노드 생성은 실물 실행 함수 안으로 제한하며, 관측 함수는 실행 함수에서 지연 import하여 순환 import를 피한다. 모듈을 import하는 것만으로 학습·로봇 동작이 시작되면 안 된다.

## 6 모델·Observation·Action 설계

| 항목 | 설계 | 확정 상태 |
|---|---|---|
| 인식 | 7주차 YOLO 모델 활용, 필요 시 팀 데이터로 추가 학습 | 가중치·클래스·오차 검증 필요 |
| 정책 | SAC, MlpPolicy, 은닉층 [128, 128] | 개발 시작안; 학습된 모델 없음 |
| 관측 | 단계 one-hot 8개 + 정규화 XY 오차 2개 + 직전 XY 행동 2개 | float32[12], 순서·정규화 공유 |
| 행동 | 접근·운반 단계의 XY 변위 명령 | float32[2], 각 값 [-1, 1] |
| 행동 크기 | action × action_scale_xy_m | 실측 후 결정; 현재 null |
| 나머지 동작 | 높이·잡는 방향·그리퍼는 PhaseController가 결정 | 잡는 중심·손목 IK 연결 구현, 장비 보정과 도달성 확인 필요 |
| 보상 비교 | 기본 접근/성공 보상 vs 같은 보상 + 행동 급변 패널티 | 계수 검증·동일 예산 학습 필요 |

단계 순서는 `APPROACH`, `ALIGN_DESCEND`, `CLOSE`, `LIFT`, `TRANSPORT`, `LOWER_RELEASE`, `RETREAT`, `HOLD`다. 모델은 관측·행동 크기·제어·보상 설정과 한 세트로 보관한다. 원본 15차원 관측·XYZ 행동용 모델을 새 환경에 그대로 사용하지 않는다.

## 7 프로젝트 파일과 참고 소스 대응

**주차는 ZIP 파일명이 아니라 압축 내부의 강의 주차 기준이다.** 예를 들어 `12주차 수업 자료-20261202.zip`의 SAC 코드는 내부 `11주차 제공 파일.zip` 자료이므로 **11주차 소스코드**로 기록한다.

제어 패키지는 6주차 드라이버·하드웨어 인터페이스·기구학·관절 설정을 재사용한다. FK는 관절 측정 시각을 유지한다. IK에는 보정된 잡는 중심·손목 방향, 동일 주기 명령 확인과 결과 회신을 추가했다.

| 프로젝트 파일 | 내부 주차·참고 원본 | 가져올 부분 | 직접 추가·수정할 부분 |
|---|---|---|---|
| `perception/vision.py` | 7주차 yolo_object_detector.py, vision_common.py, vision.yaml | 검출 결과·클래스·경로·ROS 데이터 | 좌표 보정, yaw, 같은 프레임 패킷, invalid |
| `learning/env.py` | 10주차 환경 구조; 11주차 week11_sac/env.py, observation.py, reward.py, config.yaml | reset/step·MuJoCo·관측·보상 | 12차원 관측·XY 행동·실제 집기·2초 성공·30초 제한 |
| `learning/train.py` | 11주차 week11_sac/train.py, config.yaml | SAC 학습·저장 | 두 variant의 동일 조건·설정 스냅샷 |
| `learning/evaluate.py` | 11주차 week11_sac/evaluate.py 및 환경 렌더링 | 모델 로드·결정적 평가 | 같은 seed 비교, 성공 판정 검사, 10회 전체 영상 |
| `robot/control.py` | 3~4주차 ROS 서비스·통신; 5~6주차 제어, fk_solver.py, ik_solver.py, arm_driver.py, joints.yaml | 메시지·FK/IK·명령·제한 | 8단계 제어, 정책 연결, 손목 입력, 관측 단절 처리 |
| `models/` | 11주차 source_code/models의 push_scene.xml·로봇 XML·assets | 로봇·작업판 형상·물리 모델 | 큐브 1개·목표 영역·그리퍼 접촉·운반 높이 |
| `config.yaml` | 11주차 config.yaml, 6주차 joints.yaml, 7주차 vision.yaml | 파라미터의 의미와 초기 기준 | 프로젝트 공통 계약. 기존 joints/vision 설정을 무조건 대체하지 않음 |

| 실제 강의 | 원본 자료 | 가져올 내용 |
|---|---|---|
| 2주차 | `week2_ROS2_basic1.pptx`, `2주차제공파일.zip` | 패키지·Publisher·Subscriber·Timer |
| 3주차 | `week3_ROS2_basic2.pptx`, `3주차제공파일.zip` | JointState·Trigger·Launch |
| 4주차 | `week4_ROS2_pc_jetson_comm.pptx`, `4주차 제공파일.zip` | PC–Jetson·DDS·QoS |
| 5주차 | `week5_ROS2_joint_control.pptx`, `제공 파일.zip` | 관절 제한·속도·토크·기록 |
| 6주차 | `7주차 수업자료-20261202.zip` | FK·IK·EEF·관절 드라이버 |
| 7주차 | `9주차 수업 자료-20261202.zip` | YOLO·데이터·카메라 ROS |
| 9주차 | `10주차 수업 자료-20261202.zip` | MuJoCo·실물/시뮬 응답 비교 |
| 10주차 | `11주차 수업 자료-20261202.zip` | Gymnasium reset·step·종료 |
| 11주차 | `12주차 수업 자료-20261202.zip` | SAC 학습·저장·로드·평가 |

수업자료에는 TODO가 남은 코드가 있으며, 새 프로젝트 기능을 추가하기 전에 필요한 통신·실행 연결부터 완성한다.

## 8 실행 순서와 현재 실행 가능한 범위

전체 절차와 장비별 명령은 [실습서](docs/practice.md)를 따른다. Bash 명령은 WSL·Jetson에서 실행한다.

1. PC·Jetson 환경 및 양방향 ROS 통신 확인.
2. 곽동헌: 기존 드라이버·FK·IK 연결과 도달성 점검.
3. 박한별: 검출·좌표 보정·yaw·invalid 검증.
4. 곽동헌: 단계 제어로 집기·들기·놓기 검증.
5. 이도헌: Advanced 환경·성공 판정 → 기본형·개선형 학습·비교.
6. 전원: 정책 dry-run → 실물 4회 예행 → 최종 설정 고정.
7. 전원: 최종 10회 영상·보고서·코드 ZIP, 다른 팀원 재실행 확인.

프로젝트 의존성을 설치한 Python으로 저장소 루트에서 시뮬레이션·학습·실물 어댑터·인식 테스트를 실행한다. 인식 테스트는 합성 영상과 보정점으로 좌표·방향·무효 관측 처리를 검사한다. 전체 테스트는 카메라나 로봇 연결 없이 실행할 수 있다.

```bash
python3 -m pytest -q tests
```

아래 명령은 나머지 실행기의 옵션을 확인한다.

```bash
python3 -m perception.vision --help
python3 -m learning.train --help
python3 -m learning.evaluate --help
python3 -m robot.control --help
```

아래 명령으로 시뮬 환경을 검사하고 두 정책을 학습·평가한다. 마지막 정책 dry-run에는 학습된 모델과 대응 설정, 실물 보정값, ROS 관측이 필요하다.

```bash
python3 -m learning.evaluate --mode check --config config.yaml --check-success
python3 -m learning.train --config config.yaml --variant baseline --run-name baseline_v1 --steps 60000 --seed 12 --device cpu --threads 1
python3 -m learning.train --config config.yaml --variant smooth --run-name smooth_v1 --steps 60000 --seed 12 --device cpu --threads 1
python3 -m learning.evaluate --mode evaluate --run baseline_v1 --seeds 0 1 2 3 4 5 6 7 8 9 --output runs/baseline_v1/eval_compare
python3 -m robot.control --mode policy --config config.yaml --model policies/policy_final.zip --dry-run
```

`runs/<실행이름>/`의 모델·확정 설정을 선택한 후 `policies/`에 최종본을 함께 보관한다. 실물 실행 시 정책 설정과 공통 관측·행동·제어 설정이 일치하는지 검사한다. 무효 관측·IK 실패·시간 초과를 정상 성공으로 처리하지 않는다.

## 9 제출과 작업 기록

제출물은 코드·모델·설정·실행법 ZIP, 보고서 PDF, seed 0~9의 최종 시뮬레이션 영상 1개다. 영상에는 성공과 실패 모두 포함하고 회차 내부 편집·배속 없이 10회 결과를 표시한다. 실물은 동일 정책·설정으로 4회 수행하며 상위 3회의 정성 평가를 사용한다.

평가안의 검사일은 2026년 12월 21일이다. 수요일 분반 실습실 배정은 12월 5·10·18일 낮 12시부터이며 사용 전 대표의 조교 보고와 별도 시간 안내를 따른다. 세부 일정은 실습서 21절에 있다.

README의 기여 표는 실제 작업 후 갱신한다. 각 파일의 제공 코드·수정 코드·새 구현을 구분하고, “입력 → 처리 → 출력 → 검증 결과”로 개인 질의응답을 준비한다.

근거: 강의 TERM_PROJECT.pdf, 002분반 15조 제안서, 위 주차별 강의 소스. 원본 강의 자료·개인 다운로드 경로·학습 중간 결과는 이 저장소에 함께 업로드하지 않는다.
