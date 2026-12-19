# G15 Advanced · 12월 19일 평가 보관본

[보고서 작성용 PDF](G15_Research_Notes.pdf) · [편집용 원고](G15_Research_Notes.md) · [실물 최신 집계](results/G15_latest_sessions.csv) · [실물 원본 로그](real_logs.zip) · [야간 학습 기록](night/policies/night/README.md)

## 마지막 업데이트

실물 개발 시험 기록 106개 중 성공 67, 중지 4, 미완결 1, 빈 파일 20, 사전 점검만 14개다. 전체 로그에는 이전 실험도 섞여 있다. 보고서 초안은 앞선 87개 파일 분석 시점에 고정했다. 아래 수치는 이후 구동까지 포함한다.

| 모델 | 성공 / 구동 | 한 번 닫고 성공 | 비고 |
|---|---|---|---|
| GA3B | 16/16 | 13 | 준비 이동 수정 전후 포함 |
| GA3F | 5/5 | 4 | atHtzd9f 003에서 두 번 닫고 23.36초에 성공 |

GA3F는 GA3B와 같은 가중치, 목표 보정 (−12,+4)mm, 같은 낮은 준비 자세를 쓴다. 준비 이동에서 경로 간격과 중간점 발행만 달라졌다. 시뮬은 준비 자세부터 시작하여 두 모델의 결과가 동일하다. 실물 평가자의 채점 결과가 아니다.

## 영상과 재현
- [GA3F 영상](video/G15_Advanced_GA3F_Seed0-9.mp4) · [기록](results/GA3F.csv) · [재현 ZIP](G15_GA3F_Replay.zip)
- [GA3B 영상](video/G15_Advanced_GA3B_Seed0-9.mp4) · [기록](results/GA3B.csv) · [재현 ZIP](G15_GA3B_Replay.zip)
- [GA3 영상](video/G15_Advanced_GA3_Seed0-9.mp4) · [XY5Z 영상](video/G15_Advanced_XY5Z_Seed0-9.mp4) · [두 모델 재현](G15_Seed0-9_Replay.zip)

각각 10/10 성공했다. Seed 3의 반복 동작까지 포함했다. 압축 해제 후 VIDEO_README.md를 따른다. 최종 제출은 실물에서 채택한 설정에 맞는 한 편만 선택한다.

## Jetson에서 GA3F 선택

이미 설치된 실습 Jetson용 명령이다. [기본 환경 준비](jetson/Jetson_Evaluation.md)의 7번 창에서 한 줄만 실행한다.

| 용도 | 명령 | 큐브 시작 위치 |
|---|---|---|
| 정규 | `bash ~/arm50-1219/session.sh ga3f` | 27 < X < 33cm, 좌우 6cm 미만 |
| 두 칸 확장 | `bash ~/arm50-1219/session_wide.sh ga3f` | X 15~45cm, 좌우 18cm 이내에서 추가 검사 |
| 도달 범위 | `bash ~/arm50-1219/session_full.sh ga3f` | 시작 사각형 제한 없이 전방에서 추가 검사 |

연습용은 목표와 겹치는 위치를 보수적으로 제외하고 준비 집게 중심에서 4cm 이상 떨어진 곳에서 접근·파지 높이의 IK를 검사한다. 두 지점 검사가 전체 경로의 충돌 여부를 보장하지 않는다. 학습 범위 밖 성공은 검증되지 않았다. 평가 때는 정규 모드를 사용한다. 기존 실행기는 정지 후 팔 지지, off, 해제 확인, Ctrl+C 순서로 종료한다. 손과 지지물을 빼고 경로와 비상정지를 확인한 뒤 READY에서 go를 입력한다.

## 기록의 구성

- jetson과 base는 현장 설치본에서 추출한 변경 파일이다. 기존 ROS 작업공간과 드라이버가 필요하다. 공개본의 JETSON_IP와 ARM_SERIAL은 실제 장치에 맞춰야 한다. 기본 가이드의 구형 모델 목록보다 이 페이지의 명령이 우선한다.
- night는 night-all-1219의 실험 문서·모델·설정과 학습 로그다. training은 후속 학습과 분석용 코드, samples.zip은 선별 궤적이다. 연구 스크립트는 원래 WSL 경로와 의존성을 가정한다. 시뮬 재현은 위 독립 ZIP을 권장한다.
- results에 비교표, 개별 시험, 오차와 재파지 기록을 모았다. 최신 집계에서 last/records는 real_logs.zip의 jetson/records와 대응한다. 원시 로그는 추출 시점 기준이다.
- 이 폴더의 파일 해시는 SHA256SUMS.txt에 기록했다. 저장소 루트는 기반 커밋 2e45240의 코드다.