# G15 단일 SAC 정책 실습 안내

> 개선판으로 실험하려면 [v2 실습 순서](docs/lab_v2.md)를 사용합니다. 이 문서는 공통 설정과 초기 학습 예시입니다.

2026년 12월 18일 · 원본 main `bae4b50` 기반 · 실습 PC에서 학습하고 Jetson에서 영상과 관절 데이터를 받습니다.

**5개 후보 실험은 [FIVE_POLICIES.md](FIVE_POLICIES.md)부터 시작합니다.** `G15_five_policies.zip`에는 `runs/five/P1`부터 `P5`까지 학습된 5차원 정책과 시뮬레이션 평가가 포함됩니다. 아래 재학습과 smoke 단계는 선택 사항입니다. `policies/`에는 시범 생성에 쓰는 기존 2차원 정책이 있습니다. 단순 실행 점검으로 생성한 모델을 실물에 사용하지 마세요.

## 1. 실습 PC에서 먼저 확인

압축을 새 경로에 풀고 `single_lab.sh`가 있는 `g15` 폴더에서 Bash를 엽니다. 기존 ROS 2 Humble과 수업용 Python 가상환경이 있다면 아래 순서로 활성화합니다. 가상환경 위치는 현장 설치 경로에 맞춥니다.

```bash
source /opt/ros/humble/setup.bash
source ~/term_project_wen/.venv/bin/activate
bash single_lab.sh check
bash single_lab.sh smoke
```

- `check`는 버전을 표시하고 5차원 경로 전용 테스트를 실행합니다. ROS와 로봇 연결은 필요 없습니다.
- `smoke`는 기존 모델이 성공한 시범 2개로 모방학습 2회, SAC 48스텝, 저장, 재로딩, 1회 평가를 진행합니다. 성공률 검증용으로는 너무 짧습니다. `time_limit`은 해당 회차의 과제 실패입니다. 명령 실행 여부와 구분합니다.
- `single_lab.sh`에서는 모터 목표를 발행하지 않습니다. Jetson에 학습용 패키지를 설치할 필요가 없습니다.
- 별도 가상환경이 필요하면 수업 PC에서 다음을 사용합니다. 네트워크와 설치 권한이 필요합니다. ROS용 Python과 같은 버전을 사용합니다.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
bash single_lab.sh check
```

## 2. 학습 방법 선택

두 방법 모두 실행 시 0.05초마다 같은 SAC 모델 하나로 손의 XYZ 이동량, 손목 회전량, 집게 개방 정도를 결정합니다. 기존 제어기가 집게를 언제 닫을지 알려 주는 입력은 없습니다.

### A · 보상으로 직접 학습

처음부터 보상을 통해 행동을 학습합니다. 첫 30,000스텝 동안 큐브 근처에서 시작하는 연습 회차의 비율을 점차 낮춥니다. 이후에는 모두 정상 준비 자세에서 시작합니다. 이 옵션은 시작 자세에만 영향을 줍니다.

```bash
bash single_lab.sh train-a runs/a --steps 100000 --curriculum-steps 30000
```

### B · 성공 동작을 먼저 따라 하고 SAC로 개선

기존 8단계 제어기와 12월 16일 실험에 사용한 모델로 시뮬레이션에서 성공한 회차를 수집합니다. 학생 모델은 집게를 닫기 직전의 관측과 닫는 명령 등 매 시점의 관측과 행동을 짝으로 학습합니다. 이후 학생이 직접 행동해 받은 보상으로 SAC를 학습합니다. 실행 시 시범이나 교사 모델은 필요 없습니다.

```bash
bash single_lab.sh train-b runs/b --steps 100000
```

기본 B 설정은 시범 32개, 모방학습 80회, SAC 학습률 0.0001입니다. 초기 10,000스텝에는 시범을 잊지 않도록 보조 모방 업데이트도 수행합니다. `--anchor-steps 0`을 주면 초기 모방학습만 합니다. 시범 생성에 실패하면 출력된 원인을 확인합니다. `--teacher` 없이 아래처럼 호출하면 기존 비례제어를 시범 생성에 쓰는 별도 실험도 가능합니다.

```bash
python3 -m learning.single train --out runs/script_demo --steps 100000 --demos 32
```

100,000스텝은 실행 예시입니다. 수렴이나 실물 성공을 보장하는 값이 아닙니다. 동일한 이름의 폴더에 다시 저장하지 않습니다. 실험마다 새 이름을 정합니다. 명령 옵션 전체는 `python3 -m learning.single train --help`에서 확인합니다.

| 저장 파일 | 용도 |
|---|---|
| `config_resolved.yaml` | 사용한 설정과 실행 인자. 새 정책의 형식과 학습 옵션은 `effective`에 기록 |
| `training.csv` | 각 회차의 초기 자세 종류, 파지, 들기, 운반, 놓기, 성공, 종료 원인 |
| `bc.zip`, `bc.json` | B의 모방학습 직후 모델과 시범 학습 오차 |
| `step_10000.zip` 등 | 학습 도중 10,000스텝 단위로 저장한 모델 |
| `policy.zip`, `policy.single.json` | 마지막 SAC 모델과 대응하는 입력·행동 규격, SHA-256 검사값 |
| `training.json` | 학습 스텝, 실제 업데이트 횟수, 정상 시작 및 전체 성공 수, 실행 시간 |

모델은 항상 같은 이름의 `.single.json`과 함께 이동합니다. 무결성 확인은 출처 검증을 대신하지 않으므로 신뢰할 수 있는 모델만 불러옵니다. 학습 중 Ctrl+C를 누르면 SAC 학습 루프 안에서 `interrupted.zip` 저장을 시도합니다. 다음 명령은 가중치만 가져오며 리플레이 버퍼와 옵티마이저는 새로 시작합니다.

```bash
python3 -m learning.single train --init runs/b/step_10000.zip --out runs/b_more --steps 30000 --lr 0.0001
```

## 3. 실물 연결 전에 평가

```bash
bash single_lab.sh eval runs/b/policy.zip runs/dev_b --seeds 100 101 102 103 104
bash single_lab.sh eval runs/b/policy.zip runs/eval_b
bash single_lab.sh video runs/b/policy.zip runs/video_b
```

- 개발용 seed로 모델을 선택한 다음 기본 seed 0~9 결과를 기록합니다. 평가는 항상 정상 준비 자세와 무작위 큐브 배치로 시작합니다.
- `trials.csv`와 `summary.json`에 결과를 저장합니다. `video`는 OpenGL을 지원하는 PC에서 두 시점의 전체 시도와 결과를 `trials.mp4`에 추가 저장합니다.
- 시뮬레이터에서 양쪽 집게의 실제 접촉, 들기, 운반, 완전 개방, 목표 안착과 유지 여부를 확인합니다. 단순 밀기나 제자리 들기를 걸러내기 위해 든 채 목표 쪽으로 최소 12.5 mm 이동해 목표 영역에 진입했는지도 확인합니다. 이 값은 구현상 운반 확인 기준입니다. 목표 안에 회전된 밑면 전체가 들어간 상태로 2초를 유지하고 총 30초 이내에 마쳐야 합니다.
- 비교 실험에서 한 가지 조건만 바꾸려면 동일한 학습 명령에 `--variant baseline`과 `--variant smooth`를 각각 붙여 새 폴더에 저장합니다. 후자는 행동 변화에 벌점을 줍니다. 위 A와 B 예시는 초기화, 학습률, 초기 배치도 다르므로 모방학습만의 효과를 분리한 실험으로 해석할 수 없습니다.

## 4. 실물 연결 점검

**기본 접힌 준비 자세로 단일 정책을 시작할 수 없습니다.** 설정상 해당 자세의 관절 세 개 합은 약 1.098 rad이고 실물 고정 pitch는 0.56 rad입니다. 허용 오차 0.08 rad를 초과하면 시작을 거부합니다. 임의로 허용치를 늘리지 마세요. 또한 시뮬레이션 pitch는 약 0.96 rad이며 손의 중심 보정과 시작 자세도 실물과 다릅니다. 실물 대응은 별도 검증이 필요합니다.

1. Jetson에서 기존 [G15 장비 안내](docs/g15_run.md)의 드라이버, FK, IK, 카메라와 인식 노드를 사용합니다. 현재 압축본의 코드와 현장 보정값을 사용하고 기존 2D 정책 실행기는 중지합니다. PC와 Jetson의 ROS 도메인을 맞춥니다.
2. 실습 PC에서 ROS 환경을 활성화하고 관절 피드백과 카메라 보정을 확인합니다. 현장에서 검증한 빈 집게 개방 자세가 고정 pitch에 맞고 정지해 있을 때만 자세를 읽습니다. 아래 명령은 로봇을 그 위치로 움직이지 않습니다.
3. 사전 점검이 실패하면 실행하지 않습니다. 성공해도 사전 점검은 첫 목표만 확인합니다. 전체 경로, 파지, 토크, 충돌 여부는 검증하지 않습니다.

```bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -m robot.ready_pose --config config.yaml --seconds 2 --output records/single_ready.yaml
bash single_lab.sh preflight runs/b/policy.zip records/single_ready.yaml
bash single_lab.sh preview runs/b/policy.zip records/single_ready.yaml
```

`preview`는 모터 명령 없이 센서 입력에 대한 목표를 계산합니다. 현재 팔이 기록한 준비 자세에 있어야 합니다. 다른 제어 실행기가 없는 상태에서 별도 ROS 터미널의 `/g15/start` 요청으로 시작합니다. 로그의 `action` 길이가 5인지와 첫 이동 방향, 집게 명령, 관절 한도, 영상 가림과 시간 초과를 확인합니다.

실물 실행기의 진입점은 `python3 -m robot.control --mode policy --single-policy`입니다. `--model`과 `--ready-pose`를 명시합니다. `--check-start`는 사전 점검, `--dry-run`은 목표 계산, `--real`은 실제 모터 목표 발행입니다. 기존 `--from-current`와 `--hover`는 단일 정책에 사용할 수 없습니다. 실물 모드와 하드웨어 동작은 이 배포본에서 검증하지 않았습니다.

목표 안에서 밑면 전체와 열린 집게가 연속으로 2초간 확인되면 명령 발행을 멈추고 `placement_observed_needs_review`와 `success=false`를 남깁니다. 탑뷰만으로 들기와 안착을 확정할 수 없어 현장 판정이 필요합니다. `/g15/stop`은 새 목표 발행만 중지하며 토크를 해제하지 않습니다.

## 5. 코드 구성

- `robot/single.py` 공통 27개 입력과 5개 출력의 단위 변환, 체크포인트 호환성 확인
- `learning/single_env.py` 매 제어 주기별 MuJoCo 진행, 보상과 종료 판정
- `learning/single_demo.py` 선택한 경우에만 시범 생성과 행동 복제
- `learning/single.py` 학습, 평가, 영상 생성 명령
- `robot/single_runtime.py`, `robot/runner.py` 관절 피드백과 카메라를 받아 단일 모델 추론, IK, 출력 점검

입력은 관절각 5개, 관절 속도 추정 5개, 파지 중심 XYZ, 집게 개방량, 큐브와의 상대 XY, 사각형 대칭을 반영한 방향 2개, 목표와의 상대 XY, 가시성, 관측 경과 시간, 직전 행동 5개입니다. 카메라가 가려지면 마지막 관측과 경과 시간을 사용합니다. 실제 접촉과 큐브 높이의 시뮬레이션 참값은 보상 및 판정에만 사용합니다.

한 주기 XYZ 이동의 벡터 길이는 최대 8 mm이며 손목 roll 변화량은 최대 0.1 rad입니다. 집게는 닫힘 −1부터 열림 +1까지 연속으로 학습하고 각 장치의 보정 범위로 변환합니다. 실물과 시뮬레이션의 자세 차이, 관절 지연과 긴 가림은 남은 실험 항목입니다.
