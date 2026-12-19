# 002분반 15조 | Advanced Pick and Place · GA3B

이도헌 · 박한별 · 곽동헌

보라색 큐브를 집어 50 mm 정사각형 안에 놓는 로봇팔의 **기본 GA3B** 제출본이다. 2026년 12월 19일 [평가 보관본 34cd09a](https://github.com/03leedo/rl-cube-manipulation/tree/34cd09a8e71efb9b279b2593d1ab296227f38b84/evaluation_1219)의 실물 정책, 보정, 평가 자료를 기준으로 구성했다.

[시뮬레이션 영상](results/G15_Advanced_GA3B_Seed0-9.mp4) · [실물 실행 절차](docs/Jetson.md) · [최종 가중치와 설정](policies/ga3b/) · [추가 학습 재현](training/README.md) · [파일 검증 목록](MANIFEST.sha256)

## 결과

| 조건 | 성공 | 성공 시간 중앙값 | 증빙 |
|---|---:|---:|---|
| MuJoCo 지정 시드 0–9 | 10/10 | 9.85초 | [시뮬레이션 CSV](results/GA3B.csv) · [재현 ZIP](simulation/G15_GA3B_Replay.zip) |
| 실물 개발 시험 | 23/24 | 12.76초 | [세션별 CSV](results/GA3B_real.csv) · [원본 로그 24건](results/GA3B_logs.zip) |

- 시뮬레이션은 30초 안에 큐브를 들어 올리고 목표 안에 내려놓은 뒤 집게가 분리된 채 2초 동안 안착해야 성공한다. 시드 3은 재파지 후 28.70초에 성공했다. 지정 시드는 개발 중 후보 비교에도 사용했다.
- 실물 시험에서는 집게를 한 번만 닫고 성공한 경우가 20회다. 중단 1회는 첫 명령 관절 변화량이 0.0874 rad로 한도 0.08 rad를 초과한 사례다. [재파지 분석](results/GA3B_regrasp.csv)의 `file` 열은 로그 ZIP의 내부 경로와 대응한다.
- 실물 기록에는 준비 이동 수정 전후가 모두 포함된다. 시작 배치가 다르고 실물 시간에는 준비 동작이 포함된다. 표의 실물 수치는 개발 시험 집계이며 공식 채점 결과는 별도다.

## PC에서 결과 재현

Linux 또는 WSL, Python 3.10 CPU 기준이다. 압축 해제한 제출본 루트에서 시작한다. 기존 모델을 그대로 사용하며 로봇과 ROS는 필요 없다.

```bash
sha256sum -c MANIFEST.sha256
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q tests
python training/reproduce.py
python -m zipfile -e simulation/G15_GA3B_Replay.zip out/replay
(cd out/replay && python simulate.py)
```

`out/replay/GA3B.csv`를 [보관 결과](results/GA3B.csv)와 비교한다. 영상 재생성은 압축 안의 `VIDEO_README.md`를 따른다. 재현 ZIP은 당시 시뮬레이터 소스와 장면, 메시, 확정 설정, 정책을 함께 보존한다. 내부 `GA3B.zip`은 실물 모델과 바이트 단위로 동일하다. `training/reproduce.py`는 저장된 SAC 기반 모델과 시범 데이터에서 최종 액터의 출력층을 다시 학습한다. 기초 SAC의 최초 학습 과정은 이 재현 범위에 포함되지 않는다.

## Jetson 실물 구성

**새 제출본은 [Jetson 매뉴얼](docs/Jetson.md)의 점검 순서를 따른다.** 이전 설치본 두 폴더를 한 저장소로 통합했다. `lab.sh`가 센서와 ROS 노드를 시작하고 `session.sh ga3b`가 표준 정책 하나를 선택한다. 기존 실습실 설치 디렉터리와 섞어 쓰지 않는다.

| 구성 | 담당 영역 | 파일과 동작 |
|---|---|---|
| 인식 | 박한별 | [카메라·검출](vision/week07_vision_control/)과 [좌표 변환](perception/)에서 YOLO와 CubeNet으로 보라색 큐브 위치·각도를 추정한다. [비전 설정](config.yaml)과 [현장 보정](calibration.yaml)을 사용한다. |
| 학습·평가 | 이도헌 | [최종 액터 재현](training/)과 [MuJoCo 재현 자료](simulation/)에서 34차원 관측과 5차원 행동의 SAC 정책을 검증한다. |
| 실물 제어 | 곽동헌 | [제어기](robot/)와 [ROS 2 패키지](ros2_ws/src/week06_ee_control/)가 준비 이동, 역기구학, 관절 명령, 상태 감시를 담당한다. |

준비 이동에는 기록된 관절 목표와 속도 계수 0.30을 사용한다. 정책 단계에서는 20 Hz로 이동·손목 회전·집게 행동을 계산한다. 제어기는 손목 피치 0.56 rad, 놓기 보정 (−12, +4) mm, Z 이동 배율 0.85, 50 Hz 보간 및 평활화를 적용한다. 관절 한계와 시작·종료 검사도 별도로 동작한다.

실행 시 `policies/ga3b/config.yaml`과 `join_low.yaml`을 읽고, 같은 폴더의 `config_resolved.yaml`에서 관측 및 행동 설정을 적용한다. 학습 스냅샷의 과거 경로는 이력용이다. 별도 브랜치나 기존 실험 모델을 가져올 필요가 없다.

## 검증 범위와 출처

- 로컬 MuJoCo에서 10회 결과 CSV가 보관본과 일치했다. 최종 추가 학습으로 액터 텐서 8개를 재현했다.
- 기존 Jetson 코드와 통합본은 동일한 모의 입력 1,200단계에서 관측, 정책 출력과 제어 명령이 일치했다. 비전 모델은 CPU에서 로딩과 빈 화면 거부를 확인했다. 통합본의 실제 기기 구동은 별도 검증이 필요하다.
- 기존 실험 후보와 이전 개발 문서는 [원본 브랜치](https://github.com/03leedo/rl-cube-manipulation/tree/34cd09a8e71efb9b279b2593d1ab296227f38b84)에 보존했다. [당시 연구 노트 PDF](https://github.com/03leedo/rl-cube-manipulation/blob/34cd09a8e71efb9b279b2593d1ab296227f38b84/evaluation_1219/G15_Research_Notes.pdf)는 초기 실물 10회 시점의 초안이다. 위 24회 결과에 중복 합산하지 않는다.
