# v2 학습과 검증 재현

실습에는 배포된 `runs/five_v2/P1`~`P5`의 `policy.zip`과 `policy.single.json`을 그대로 사용한다. 아래 실험은 새 모델을 다시 만들 때만 진행한다. [결과와 실습 시작](../FIVE_V2.md)에서 비교표를 볼 수 있다.

## 학습한 내용

모델마다 자기 v1의 가중치에서 두 가지 방법으로 출발한다. 기존 시범 관측에서 v1 행동과 기존 시범의 가중 평균을 모방하도록 학습한다. 동시에 실물 고정 기울기 0.56 rad에서 성공한 새 시범도 학습한다. 관절 세 개의 합으로 표현되는 기울기를 학습 중에만 별도 축으로 표현하고, 변환을 첫 층에 흡수해 입력 규격을 유지한다. 이후 0.56 rad 환경에서 시범 손실을 함께 쓰며 SAC로 추가 학습한다. 보상과 성공 기준, 기존 기울기의 평가 규격, 실물 안전 제한은 유지했다.

- `adapt`는 새 성공 시범 240회에 대해 기존 행동 비중 0.65, 모방학습 55회, SAC 1,500스텝을 사용했다.
- `angled`는 25~45° 배치의 새 성공 시범 95회를 더한 335회를 사용했다. 기존 행동 비중은 0.8, 모방학습 48회, SAC는 1,000스텝이다. 학습률과 난수 조건도 함께 달라서 결과 차이를 시범 추가의 단독 효과로 해석할 수 없다.
- 새 시범의 파지 중심 Z는 일반 14 mm, 대각선 15 mm, 놓기 Z는 21 mm로 설정했다. 시범 생성에는 후보별로 다른 회전 목표와 놓기 위치, 가림 확률, 행동 잡음을 사용했다. 세부 설정은 `learning/five_v2_data.py`의 `PROFILES` 및 후보별 `collection.json`과 `corners.json`에 있다. 이 수치들은 실물 목표로 전송되지 않는다.
- 시범에서 쓴 제어기는 추론에 필요 없다. 입력 27개, 행동 5개, 모델 해시와 기존 계약을 확인한다. `policy.single.json`의 `contract.sim_pitch_rad`은 표준 환경 값이고, `training.lab_pitch_rad`이 추가 SAC의 기울기다.

## 모델 선택

각 후보에서 `adapt`의 200·600·1,200·1,500스텝과 `angled`의 200·600·1,000스텝을 비교했다. 중간 체크포인트는 해당 스텝의 업데이트 직전에 저장되므로 예를 들어 600스텝 파일의 추가 업데이트 횟수는 599회다. D에서 과거 두 자세의 첫 명령 통과, D 전체 성공, 전체 성공 수, 실물 기울기 성공 수 순으로 우선한다. 동률이면 안착·운반·들기, IK 거부 수와 행동 변화량을 비교한다.

개발 평가 25회는 기울기 변경 10회, 가림 추가 5회, 표준 5회, 시작 자세 변경 4회와 D 1회다. 개발용으로만 160틱에 중단해 미완료를 실패로 처리했다. 최종 평가는 30초 한도를 적용했다.

| 후보 | 선택 | 개발 성공 | 추가 SAC 업데이트 |
|---|---|---:|---:|
| P1 | adapt_600 | 24/25 | 599 |
| P2 | adapt_600 | 22/25 | 599 |
| P3 | angled_600 | 23/25 | 599 |
| P4 | angled | 23/25 | 1,000 |
| P5 | adapt_200 | 23/25 | 199 |

## 다시 실행하기

배포본에는 대용량 시범 배열과 중간 가중치를 제외했다. 기존 모델의 시범 데이터가 로컬에 있으면 그대로 사용한다. 압축만 풀었다면 아래 스크립트가 기존 데이터부터 다시 만든다. 실험과 동일한 CPU 라이브러리 버전은 [v1 학습 안내](five_training.md)를 참고한다. OS와 라이브러리 차이에 따라 결과는 달라질 수 있다.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC=runs/source_v2_01
R=runs/retrain_v2_01
mkdir "$SRC" "$R"
for P in P1 P2 P3 P4 P5; do
  cp -r "runs/five/$P" "$SRC/"
  if [ ! -f "$SRC/$P/transfer.npz" ]; then
    python3 -m learning.five "$P" --root "$SRC" --count 96
    python3 -m learning.five_refine "$P" --root "$SRC" --count 220 --noise 0.15
    python3 -m learning.five_refine "$P" --root "$SRC" --label transfer --transfer --count 95 --noise 0.1
  fi
  python3 -m learning.five_v2_data "$P" --root "$R" --count 240
  python3 -m learning.five_v2_data "$P" --root "$R" --corners --count 95
  python3 -m learning.five_v2_train "$P" --source "$SRC" --root "$R"
  python3 -m learning.five_v2_train "$P" --source "$SRC" --root "$R" --tag angled --corners --epochs 48 --offset 151000 --steps 1000 --retain 0.8 --noise 0.8
  python3 -m learning.five_v2_eval "$P" --root "$R" --names adapt_200,adapt_600,adapt_1200,adapt,angled_200,angled_600,angled --publish
  for M in before after recheck; do
    python3 -m learning.five_v2_eval "$P" --source "$SRC" --root "$R" --mode "$M"
  done
done
python3 scripts/five_v2_report.py --source "$SRC" --root "$R"
```

## 결과 대조

`before`와 `after`는 동일한 seed 1000~1019에 가시 상태와 1.2초 가림을 적용한다. 별도의 D 주변 네 배치도 비교한다. `recheck`는 기존 세 조건 30회와 A~K 11회다. `scripts/five_v2_report.py`가 버전별 해시와 후보·조건·배치 ID, 초기 XY·각도, 기울기를 대조해 425개의 전후 비교 쌍을 만든다.

첫 명령 검사는 별도 오프라인 명령으로 실행한다. 한 건이라도 거부되면 결과를 저장한 뒤 종료 코드 1을 반환한다. 이때 개별 행의 오류를 확인한다.

```bash
python3 scripts/five_v2_ik.py --models "$R" --out "$R/ik_after.csv"
```
