# 운반 중 상하 이동을 줄인 SAC 후보

기준은 팀 `final`의 `2338ed8`이다. **실물 검증 전 후보**로, 기존 모델과 실행 기본값은 유지했다. 제어 주기, 시작 자세, 비전, 그리퍼 판단 로직을 변경하지 않았다.

## 실습실에서 비교할 때

마지막 [실물 성공 회차](../../docs/final.md)의 `fine9` 설정으로 비교를 시작할 수 있다. 기존 실행 절차에서 아래 두 인자를 함께 선택한다. 후보의 설정 파일은 원본과 같고 가중치만 바뀐다.

| 선택 | `--config` | `--model` |
|---|---|---|
| 원본 또는 복귀 | `policies/final/fine9/config.yaml` | `policies/final/fine9/policy_final.zip` |
| 실험 후보 | `policies/carry_smooth/fine9/config.yaml` | `policies/carry_smooth/fine9/policy_final.zip` |

`aim10`, `left5`, `left7`도 같은 방식으로 각 경로의 `fine9`를 바꿔 쓸 수 있다. 후보 폴더 네 개에는 동일 모델 한 개와 각각 다른 기존 보정값이 들어 있다. [설정과 가중치 정보](../../policies/carry_smooth/training.json)

동일한 시작 자세와 큐브 배치에서 원본과 후보를 번갈아 비교한다. 한 번에 집었는지, 운반 중 떨어뜨렸는지, 내려놓고 다시 집었는지, 최종 성공했는지를 각 기록과 함께 남긴다. `--record records/carry_ab/fine9_original_01`과 `--record records/carry_ab/fine9_smooth_01`처럼 매회 다른 폴더를 지정하면 그 안에 `control.jsonl`이 생성된다.

실제 높이 변화는 영상이나 충분히 자주 측정한 관절 피드백이 필요하다. 기존 실물 로그의 약 1초 간격 피드백만으로는 실제 떨림의 크기를 판단하기 어렵다.

## MuJoCo 검증

개발용 배치와 다른 40개 시드에 두 환경 조건을 적용했다. 각 조건에서 같은 시드와 보정값으로 두 모델을 실행했다. 실행 수는 총 160회다.

| 조건 | 원본 성공 | 후보 성공 | 원본만 성공 | 후보만 성공 | 측정 가능 쌍 | 상하 초과 이동 중앙값, 원본 → 후보 | 쌍별 감소량 중앙값 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 지연·가림 등 | 20/40 | 23/40 | 3 | 6 | 17 | 47.58 → 27.55 mm | 9.30 mm |
| 기본 | 30/40 | 30/40 | 3 | 3 | 21 | 6.17 → 1.62 mm | 4.25 mm |

**성공은 원본 50/80, 후보 53/80**이다. 원본만 성공한 6건은 후보가 제한 시간 내에 완수하지 못한 4건과 큐브가 작업 범위를 벗어난 2건이다. 기본 조건의 한 번만 닫고 성공한 횟수는 14회에서 13회로 줄었다. 이 표본으로 성공률 향상을 단정할 수 없다.

첫 파지 신호와 닫기 명령이 겹친 시점에서 목표까지의 수평 벡터에 그리퍼 이동을 투영했다. 다시 열기 전 진행률 20%에서 80%까지의 구간을 사용했다. 목표까지의 수평 거리가 30 mm 미만이거나 구간이 4틱보다 짧으면 제외했다. 두 모델 모두 성공한 44쌍 중 38쌍에서 양쪽 구간이 확보됐다.

상하 초과 이동은 이 구간의 **시뮬레이션 파지 중심 높이**에 대해 `Σ|Δz| − |z끝 − z시작|`을 계산한 값이다. 한 방향으로만 움직이면 0이다. 양쪽 중앙값의 차이와 쌍별 차이의 중앙값은 서로 다를 수 있다. 38쌍 모두 후보 값이 더 작았다. 파지 신호가 중간에 끊긴 기본 조건의 한 쌍(`734031`)을 제외해도 37쌍 모두 감소했다. 이 지표로 실물 진폭, 회전 떨림, 제어 명령의 반복이 줄었다고 판단할 수는 없다.

![지연 조건과 기본 조건의 시뮬레이션 파지 중심 높이](results/audit/transport.svg)

그래프는 각 조건에서 쌍별 변화량이 중앙값에 가장 가까운 사례다. 가로축은 진행률 20% 이후의 시간이고 세로축은 파지 중심 높이다. 각 패널의 축 범위가 다르다.

[개발 집계](results/dev_summary.json) · [검증 집계](results/test_summary.json) · [회차별 원본](results/test/free_sac_56_mix/results.jsonl) · [회차별 후보](results/test/full/results.jsonl) · [측정 구간 높이와 파지 신호 누락 인덱스](results/audit/windows.jsonl)

## 후보 학습과 선정

- 기존 `free_sac_56_mix` SAC(관측 34개, 행동 5개)로 100회 실행해 전이 42,417개를 모았다. 성공한 운반 구간의 2,618개 상태에서 상하 출력에만 가우시안 평활화를 적용해 학습 목표를 만들었다. 실행 중 필터나 단계 전환 규칙을 추가하지 않았다.
- `full`은 SAC 액터의 마지막 평균 출력층에서 Z 행과 편향만 릿지 회귀로 다시 맞췄다. **추가 SAC 업데이트는 0회**다. 같은 입력에 대한 나머지 출력은 유지되지만, Z가 바뀌면 다음 관측도 달라져 집기와 놓기 결과가 달라질 수 있다.
- `mild`는 위 변경량을 65%만 반영했다. `anchored`는 `full`에서 파지 중 Z 명령 변화에 비용을 추가해 오프라인 SAC 업데이트를 600회 더 했다. 기존 행동에서 과도하게 벗어나지 않도록 손실 항도 추가했다.
- 개발 20회에서 원본 15회, `mild` 16회, `full` 16회, `anchored` 15회 성공했다. 조건별 성공 수 감소, 전체 성공 수, 지연 조건의 쌍별 상하 초과 이동 변화량 순으로 비교해 `full`을 선정한 뒤 별도 검증에 사용했다.
- 훈련 시드는 712000–712049, 개발은 723000–723009, 검증은 734000–734039다. 각 시드에 기본과 지연 조건을 모두 적용했다. `mix`, `aim10`, `left5`, `left7`, `fine9`가 순환하므로 검증 80쌍은 보정값당 16쌍이다.
- 기본 조건은 추가 명령 지연과 가림이 없고 서보 이득은 원래 설정 범위 40–200을 쓴다. 로그의 `kp=0`은 기본값 사용을 뜻한다. 지연 조건은 명령 지연 100–200 ms, 더 낮은 서보 이득, 다른 시작 자세 범위, 카메라 가림을 함께 적용했다. 기존 `sim_mj`는 파지 중 시뮬레이터의 파지 신호로 큐브 추정 위치를 갱신한다. 지연 하나의 효과를 분리한 실험이나 실제 카메라 검증에는 사용할 수 없다.

## 로컬 재현

저장소 루트에서 Linux 또는 WSL CPU 환경을 사용한다. 실험 환경은 Python 3.12, Stable-Baselines3 2.9.2, MuJoCo 3.11.0, NumPy 1.26.4다. 저장된 결과로 집계만 다시 확인할 때는 아래 두 명령으로 충분하다.

```bash
python -m experiments.carry_smooth.compare experiments/carry_smooth/results/test
python -m pytest -q tests/test_carry_smooth.py
```

학습부터 다시 실행할 때는 새 출력 폴더를 사용한다. `runs/carry`가 있으면 아래 `R` 값을 다른 경로로 바꾼다. 대용량 궤적과 탈락 후보 가중치는 로컬 `runs/`에만 저장한다. 재학습 시 ZIP의 해시는 저장 시점이나 환경에 따라 달라질 수 있다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
R=runs/carry
P=policies/free_sac_56_mix/policy_final.zip
python -m experiments.carry_smooth.rollout --split train --count 50 --workers 5 --traces --dest "$R/data"
python -m experiments.carry_smooth.train --data "$R/data/free_sac_56_mix" --dest "$R/models" --steps 600
python -m experiments.carry_smooth.rollout --split dev --count 10 --workers 8 --traces --dest "$R/dev" --models "$P" "$R/models/mild/policy_final.zip" "$R/models/full/policy_final.zip" "$R/models/anchored/policy_final.zip"
python -m experiments.carry_smooth.compare "$R/dev" --out "$R/dev_summary.json"
WIN=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$R/dev_summary.json")
python -m experiments.carry_smooth.rollout --split test --count 40 --workers 8 --traces --dest "$R/test" --models "$P" "$R/models/$WIN/policy_final.zip"
python -m experiments.carry_smooth.compare "$R/test" --out "$R/test_summary.json"
python -m experiments.carry_smooth.audit "$R/test" --out "$R/audit"
python -m experiments.carry_smooth.package --work "$R" --dest "$R/bundle"
```
