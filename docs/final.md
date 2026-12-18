# 12월 18일 실험과 YOLO 추가 학습

기준은 실제 시험에서 사용한 커밋 `27116f1`입니다. [실물 기록](../records/final/)과 [모델별 설정](../policies/final/)을 같은 이름으로 연결했습니다. 프로젝트 루트의 기본 설정과 기존 운영 YOLO는 보존했습니다. 로봇을 추가로 작동시키거나 새 모델을 운영 환경에 설치하지 않았습니다.

## 실물 결과

모든 실물 성공 회차는 기존 [팀 YOLO](../vision/week07_vision_control/models/vision_pose_best.pt)와 0.56 SAC를 사용했습니다. X는 로봇 전방, Y는 로봇 왼쪽이고 오프셋 단위는 mm입니다. 보정값은 놓을 위치에 대한 정책 입력에 들어갑니다. 평가 목표는 모든 회차가 (390, 0) mm, 한 변 50 mm입니다. 시간은 준비 이동을 포함합니다.

| 설정 | X, Y 오프셋 | 시간 | 결과 | 제어 로그 |
|---|---|---:|---|---|
| 원본 free_sac_56 | −4, +3 | 30.02초 | 시간 초과, 재파지 | [첫 회차](../records/final/free56_real_20261218_080648/control.jsonl) |
| free_sac_56_mix | −4, +3 | 30.00초 | 시간 초과, 칸 경계에서 재파지 | [rotated](../records/final/codex_mix_01a28953_rotated/control.jsonl) |
| [aim10](../policies/final/aim10/) | −14, −7 | 12.93초 | 성공 | [aim10](../records/final/codex_mix_01a28953_aim10/control.jsonl) |
| [left5](../policies/final/left5/) | −14, −2 | 12.60초 | 성공 | [left5_side](../records/final/codex_mix_01a28953_left5_side/control.jsonl) |
| [left7](../policies/final/left7/) | −14, 0 | 13.94초 | 성공 | [left7](../records/final/codex_mix_01a28953_left7/control.jsonl) |
| [fine9](../policies/final/fine9/) | −15, +2 | 17.95초 | 성공 | [fine9](../records/final/codex_mix_01a28953_fine9/control.jsonl) |
| [fine10](../policies/final/fine10/) | −14, +2 | 미실행 | 인식 불안정, 사전 점검 중단 | [점검](../records/final/jetson/fine10/check.log) |

네 성공 회차는 각각 한 번 닫고 한 번 열었습니다. 시작 배치와 각도가 달라 보정값별 성공률을 추정할 수 없습니다. once와 left5 폴더의 대기 로그에는 started 이벤트가 없어 회차에서 제외했습니다. [약 1Hz 관측 비교](../records/final/trial-comparison.csv)에서 occluded=1이면 카메라 좌표는 마지막 유효 관측입니다. [명령 집계](../records/final/grip-roll.txt)는 모델별로 닫기·열기 시각(초)과 접근, 첫 닫힘 구간, 이후 구간의 손목 목표 각도 범위 및 누적 회전량(도)을 기록했습니다.

## 정책과 보정

- 실물 성공 모델은 모두 [mix](../policies/free_sac_56_mix/)와 가중치가 같습니다. 각 폴더의 policy_final.zip, config_resolved.yaml, config.yaml을 한 세트로 사용합니다. 별도 [준비 목표](../policies/final/ready_verified.yaml)는 첫 시험의 실제 도달 목표와 일치하는지 검증했습니다.
- [자유 정책](../robot/free_control.py)은 관측 34개로 XYZ 이동량, 집게, 손목을 출력합니다. SAC 6만 스텝 이후 신경망 편향을 탐색했습니다. 이동량 2.56mm, 손목 0.015rad, 최저 높이 18.9mm로 조정했습니다. 별도의 단계별 명령을 추가하지 않았습니다. 준비 경로, 좌표 변환, 잡힘 추정, 작업 한계, 성공·중단 검사는 코드에 있습니다.
- [카메라 좌표 변환](../calibration.yaml)은 큐브 윗면 기준입니다. 영상 속 격자와 큐브 윗면은 높이가 다르며 카메라 위치도 바뀔 수 있어 픽셀 오차가 실제 바닥 오차와 일치하지 않습니다.
- [당시 터미널 구성](jetson-session.md)은 당시 Jetson의 폴더를 기준으로 작성했습니다. [check_only](../experiments/check_only/)는 fine9 때만 따로 사용한 시작 전 검사 코드입니다. 당시에는 robot 폴더 전체 사본에 preflight.py와 window.py를 넣고 ros2_ws를 프로젝트 경로로 연결했습니다. 저장소에는 변경분과 진입 파일만 보관했습니다. 기본 실행기의 정지 조건은 그대로입니다.
- [시뮬 비교표](../experiments/sac56/comparison.csv)와 [실험 코드](../experiments/sac56/)에 8만~18만 스텝 비교와 체크포인트를 보관했습니다. 지연과 가림 조건에서 48회 중 원본 35회, mix 40회, anchor 14만 41회, 18만 37회 성공했습니다. 추가 지연이 없는 비교에서는 원본 30/32, mix 28/32였습니다. 14만 모델은 시뮬레이션 후보입니다. 당시 실험 스크립트는 별도 작업 사본 루트에서 실행했으며 일부는 임시 파일이나 로컬 글꼴에 의존합니다. 저장된 비교표 재집계는 experiments/sac56에서 `python tables.py`로 할 수 있습니다.

## YOLO Pose 추가 학습

[새 최고 가중치](../vision/experiments/g15_joint253_v1/candidate/vision_pose_best.pt)와 [클래스 정의](../vision/experiments/g15_joint253_v1/candidate/vision_pose_best.vision.json)를 한 쌍으로 보관했습니다. 새 모델의 실물 팔 시험은 하지 않았습니다.

| 출처 | 학습 | 검증 | 합계 |
|---|---:|---:|---:|
| term_project_wen 팀 자료 | 169 | 42 | 211 |
| free-sac56 추가 촬영 | 34 | 8 | 42 |
| 합계 | 203 | 50 | 253 |

기존 분할을 유지하고 파일 해시와 라벨을 확인했습니다. [이미지와 라벨](../vision/datasets/g15_253/)은 640×480입니다. cube1, cube2로 표시된 다른 실습 자료 75장은 제외했습니다. red_cube 라벨이 없어 빨간 큐브 성능은 확인할 수 없습니다.

기존 팀 모델에서 AdamW 학습률 0.0002, 배치 4, 해상도 640, seed 7, 최대 20에포크, patience 7로 시작했습니다. 10에포크에서 조기 종료됐고 3에포크 체크포인트가 선택됐습니다. 당시 박스 mAP50은 0.995, mAP50–95는 0.60334입니다. [에포크별 수치](../vision/experiments/g15_joint253_v1/joint253/results.csv)와 [사진별 비교](../vision/experiments/g15_joint253_v1/compare.csv)를 함께 보세요.

| 검증 50장 | 기존 | 추가 학습 |
|---|---:|---:|
| 보라색 큐브 박스 IoU ≥ 0.5 | 50 | 50 |
| 집게 끝 박스 IoU ≥ 0.5 | 46 | 50 |
| 윗면 기하 검사 통과 | 19 | 20 |
| 추가 촬영 검증 8장의 윗면 통과 | 3 | 3 |

집게 끝 박스는 개선됐지만 팀 검증 42장의 끝점 오차 중앙값은 4.55px에서 6.01px로 증가했습니다. 윗면 검사는 YOLO 검출 이후 [모서리 검증](../perception/observation.py)에서 수행합니다. 같은 배치의 연속 40장 비교에서도 두 모델 모두 21장만 통과했습니다. 검증은 모델 선택에 사용한 자료이므로 독립 시험 결과와 구분합니다.

