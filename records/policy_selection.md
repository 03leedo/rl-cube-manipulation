# 학습 중 결정적 평가로 정책 고르기 (#23)

#21 최종 비교 예행에서 같은 설정이라도 학습 seed에 따라 결정적 평가 결과가 크게 달랐다 (baseline 공식 seed 2/10 ~ 10/10). 학습 로그의 성공률은 확률적 행동으로 잰 값이라, 결정적 행동에서 목표 앞에서 맴도는 정책을 거르지 못한다. 그래서 학습 중간 정책을 결정적으로 평가하고, 가장 좋은 정책을 따로 남기게 했다.

## 방법 (`training.policy_selection`)

| 키 | 값 | 의미 |
|---|---|---|
| `every_steps` | 5000 | 이 Step마다 평가 |
| `start_steps` | 20000 | 이 Step 전에는 평가하지 않음 |
| `seed_start`, `episodes` | 200, 20 | 선택 seed 200~219 |

- 평가는 학습 환경과 분리된 환경에서 결정적 행동으로 한 회차씩 돌린다.
  - 그래서 `policy_final.zip`과 `training_log.csv`는 선택을 켜든 끄든 같다.
  - 실제로 학습 seed 12의 final은 선택 없이 학습한 #21 결과와 평가가 완전히 같았다 (2/10, 0/8, 3/30 / 5/10, 4/8, 12/30).
- 선택 기준은 성공 수다. 같으면 나중 Step을 고른다.
  - 행동 변화량은 기준에 넣지 않았다. 비교 대상인 값으로 고르면 baseline도 부드러운 쪽이 골라지기 때문이다.
- 학습 마지막 Step은 학습이 끝난 뒤, `policy_final`과 같은 가중치로 평가한다.
  - 처음에는 `_on_step`에서 평가했는데, SB3는 이것을 그 Step의 gradient 업데이트 전에 부른다.
  - 그래서 마지막 Step의 best가 final보다 업데이트 한 번만큼 덜 학습된 가중치였다. 같은 Step인데도 smooth seed 16의 공식 seed 결과가 9/10 대 10/10으로 갈렸다.
  - 고친 뒤 6개를 다시 학습했다 (`sel3_*`). 아래 숫자는 모두 이 재학습 결과다.
  - 학습은 seed마다 결정적이라, 고치기 전 run과 5.5만 Step까지 선택 평가 값이 모두 같았다. 6만 Step 값은 smooth seed 12만 14/20에서 12/20으로 바뀌었다.
- 결과 파일: `runs/<run>/selection_log.csv`, `policy_best.zip`, `metrics.json`의 `policy_selection`
- 평가: `learning.evaluate --mode evaluate --policy best` (기본은 `final`)
  - `compare`는 정책 종류가 다르면 비교하지 않는다.
- 선택 seed는 공식 seed 0~9, 개발 seed 100~129와 겹치지 않게 했다. 겹치면 `train.py`가 학습 전에 중단한다.
  - 그래서 아래 평가 숫자는 선택에 쓰인 배치로 부풀려지지 않는다.

## 조건

- 코드: 로컬 통합본(2524248)
  - main(#17·#20·#22 머지 후)에 #15(실물 판정), #19(측정 지연 수정), 이 기능(#24)을 합쳤다.
  - 이 중 시뮬 학습에 영향을 주는 것은 #19의 `env.py` 측정 지연 수정(3줄, #18)뿐이다. #21 예행도 같은 조건이다.
  - 이 수정은 #15와 무관해서 따로 떼어 main에 머지했다. 그래서 지금 main은 시뮬 학습 조건이 이 실험과 같다. #15(실물 판정)는 실물 쪽 코드만 바꾼다.
- 설정: 저장소 `config.yaml` 그대로 (시뮬 잠정 control 값, `phase_bonus` 2.0, 관측 노이즈 0)
- 학습: 60k step, 학습 seed 12·15·16, baseline·smooth 각 3개
- 평가: 결정적 행동. 공식 seed 0~9, 경계 배치 8개, 개발 seed 100~129

## 학습 중 결정적 성공 수 (선택 seed 20개)

| 학습 | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline seed 12 | 0 | 0 | **11** | 6 | 0 | 2 | 0 | 8 | 4 | 30k (11/20) |
| smooth seed 12 | 0 | 0 | 0 | 20 | 18 | 3 | 1 | **20** | 12 | 55k (20/20) |
| baseline seed 15 | 1 | 0 | 1 | 2 | 2 | **15** | 2 | 0 | 10 | 45k (15/20) |
| smooth seed 15 | 10 | 0 | 1 | 20 | 20 | 20 | 20 | 20 | **20** | 60k (20/20) |
| baseline seed 16 | 16 | 1 | 8 | 11 | 20 | 20 | 20 | 20 | **20** | 60k (20/20) |
| smooth seed 16 | 0 | 1 | 20 | 20 | 20 | 18 | 20 | 18 | **20** | 60k (20/20) |

굵은 값이 고른 체크포인트다. 성공 수가 같으면 나중 Step을 고른다.

**체크포인트마다 결정적 성공 수가 크게 흔들린다.**

- smooth seed 12는 3.5만 Step에서 20/20이었다가 4.5만에서 3/20, 5만에서 1/20으로 떨어졌다.
- baseline seed 12는 끝까지 불안정했다. 가장 좋은 체크포인트도 11/20이다.
- 학습 마지막 20회 성공률은 이 흔들림을 보여 주지 못한다.
  - smooth seed 12: 학습 마지막 20회 14/20, 마지막 정책의 결정적 선택 평가 12/20
  - baseline seed 15: 학습 마지막 20회 9/20, 결정적 10/20

## final 대 best (결정적 평가)

| 학습 | 정책 | 고른 Step | 공식 seed 0~9 | 경계 8개 | 개발 seed 30개 | 행동 변화량 (개발) |
|---|---|---:|---:|---:|---:|---:|
| baseline seed 12 | final | 60k | 2/10 | 0/8 | 3/30 | 1.296 |
| baseline seed 12 | best | 30k | 9/10 | 4/8 | 16/30 | 0.988 |
| smooth seed 12 | final | 60k | 5/10 | 4/8 | 12/30 | 0.284 |
| smooth seed 12 | best | 55k | 10/10 | 7/8 | 27/30 | 0.225 |
| baseline seed 15 | final | 60k | 2/10 | 4/8 | 11/30 | 0.613 |
| baseline seed 15 | best | 45k | 8/10 | 8/8 | 16/30 | 0.418 |
| smooth seed 15 | final | 60k | 10/10 | 8/8 | 30/30 | 0.126 |
| smooth seed 15 | best | 60k | 10/10 | 8/8 | 30/30 | 0.126 |
| baseline seed 16 | final | 60k | 10/10 | 8/8 | 30/30 | 0.292 |
| baseline seed 16 | best | 60k | 10/10 | 8/8 | 30/30 | 0.292 |
| smooth seed 16 | final | 60k | 9/10 | 8/8 | 30/30 | 0.073 |
| smooth seed 16 | best | 60k | 9/10 | 8/8 | 30/30 | 0.073 |

- **final이 약했던 학습 seed에서 best가 크게 나아졌다.**
  - smooth seed 12: 개발 12/30에서 27/30, 공식 5/10에서 10/10
  - baseline seed 12: 개발 3/30에서 16/30, 공식 2/10에서 9/10
  - baseline seed 15: 개발 11/30에서 16/30, 공식 2/10에서 8/10
- final이 이미 좋았던 seed(smooth 15·16, baseline 16)는 마지막 정책이 선택 seed 20/20이라 그대로 best가 됐다.
- 개선 정도가 다르다.
  - smooth는 세 seed 모두 개발 27~30/30이다.
  - baseline은 best로 골라도 seed 12·15에서 16/30에 그친다. 선택 seed 20개에서도 11·15/20이 최고였다.
  - 그래서 best를 써도 smooth가 앞선다는 결론은 그대로다. baseline은 학습 중 결정적으로 잘 되는 체크포인트 자체가 드물다.

## 같은 학습 seed끼리 compare

| 학습 seed | 정책 | baseline 개발 성공 | smooth 개발 성공 | 행동 변화량 baseline / smooth | compare 선택 |
|---|---|---:|---:|---:|---|
| 12 | best | 16/30 | 27/30 | 0.988 / 0.225 | smooth (성공 횟수 16 대 27) |
| 12 | final | 3/30 | 12/30 | 1.296 / 0.284 | smooth (성공 횟수 3 대 12) |
| 15 | best | 16/30 | 30/30 | 0.418 / 0.126 | smooth (성공 횟수 16 대 30) |
| 15 | final | 11/30 | 30/30 | 0.613 / 0.126 | smooth (성공 횟수 11 대 30) |
| 16 | best | 30/30 | 30/30 | 0.292 / 0.073 | smooth (성공 횟수 동률(30), 평균 행동 변화량 0.291582 대 0.072790) |
| 16 | final | 30/30 | 30/30 | 0.292 / 0.073 | smooth (성공 횟수 동률(30), 평균 행동 변화량 0.291582 대 0.072790) |

- 세 학습 seed 모두, best끼리도 final끼리도 smooth가 골라졌다.
- 공식 seed 0~9는 최종 비교에만 쓰기로 해서, compare는 개발 seed 30개로 했다.
- 출력: `runs/compare_sel3_s<seed>_<best|final>_dev/`

## 최종 학습 때 쓸 절차 (#21 절차 갱신)

1. `config.yaml`에 실측 `control.*`, 실물 IK 방식(#16)을 반영하고, `policy_selection`은 그대로 둔다.
2. 학습 seed 3개 이상으로 baseline·smooth를 학습한다.
3. 각 run의 `policy_best.zip`을 개발 seed 100~129, 경계 8개로 평가한다. 공식 seed 0~9는 최종 비교에만 쓴다.
4. 같은 학습 seed끼리 `--policy best` 결과로 `--mode compare`를 돌린다.
5. 실물·제출용 `policies/policy_final.zip`에는 최종 선택한 run의 `policy_best.zip`을 복사한다. 같은 run의 `config_resolved.yaml`도 함께 복사한다.
   - 파일 이름은 README·실물 실행 명령과 같게 `policy_final.zip`으로 둔다.

스크립트: `bash records/selection_eval.sh <run> ...` (final·best를 공식 0~9, 경계 8개, 개발 30개로 평가)
