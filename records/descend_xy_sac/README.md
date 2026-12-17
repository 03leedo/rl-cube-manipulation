# G15 실물 절차를 유지한 하강 XY 보정

12월 16일에 사용한 [원본 SAC](../../policies/descend_ftpc_n_s12/policy.zip)를 [실행용 모델](../../policies/descend_xy_sac/policy_final.zip)에 함께 저장했다. 기존 `--from-current` 절차에서 `--model policies/descend_xy_sac/policy_final.zip`을 지정하면 선택된다. 원래 모델로 돌아가려면 `--model policies/descend_ftpc_n_s12/policy.zip`을 쓴다. 새 모델을 읽는 PC에는 이 브랜치의 [정책 클래스](../../learning/descend_xy.py)와 ZIP 옆의 [설정 파일](../../policies/descend_xy_sac/config_resolved.yaml)이 필요하다. 장비에서 새 모델을 실행한 이력은 없다.

| 구간 | 실행 방식 |
|---|---|
| 준비·접근 | 기존 준비 경로와 원본 SAC를 유지한다. |
| 하강 정렬 | 원본 SAC의 XY 출력 75%와 새 SAC의 XY 출력 25%를 합친다. 기존 제어기가 축별 최대 ±2 mm로 적용한다. |
| 닫기·들기·운반·놓기·후퇴·유지 | 운반은 원본 SAC, 나머지는 기존 제어기가 맡는다. |

같은 관측에서 접근·운반 출력은 원본과 일치한다. 집는 위치가 달라지면 이후 관측과 경로는 달라질 수 있다. 실물용 높이, 손목, 집게, 지연 보정, 가림 처리, 관절·작업공간 제한과 중단 조건은 변경하지 않았다.

## MuJoCo 비교

닫기를 결정한 틱의 **집게 파지 중심과 큐브 중심 사이 수평 거리**를 참값으로 쟀다. 전체 성공은 들어 올린 뒤 목표 안에 내려놓고 2초 동안 유지한 경우다. 같은 배치에서 두 정책을 결정적으로 실행했다. [요약](summary.csv)의 `mean_mm`과 `p95_mm`은 닫기 시점 오차이고 `final_mm`은 종료 시 큐브와 목표 중심의 거리다.

| 조건 | 원본 평균 → 새 평균 (mm) | 원본 성공 → 새 성공 |
|---|---:|---:|
| 공식 0~9 | 1.571 → 1.559 | 10/10 → 10/10 |
| 경계 8곳 | 1.946 → 1.569 | 8/8 → 8/8 |
| 새 배치 4000~4099, 잡음 없음 | 1.190 → 1.163 | 100/100 → 100/100 |
| 같은 배치, XY 편향 1 mm와 흔들림 | 2.417 → 2.158 | 99/100 → 100/100 |
| 같은 배치, XY 편향 2 mm와 흔들림 | 3.281 → 3.093 | 99/100 → 98/100 |

편향은 매 회차 XY 축별로 뽑은 정규분포의 표준편차다. 두 편향 조건에는 매 틱 XY 0.34 mm, 방향 1.95°의 흔들림도 적용했다. 입력은 [기존 관측 오차 실험](../descend_noise_eval.py)과 같다. 세 조건의 성공 합계는 각각 298/300이다. 1 mm에서 원본은 4087번 배치에서 큐브를 놓쳤고 새 정책은 성공했다. 2 mm에서는 두 정책 모두 4058번에서 유지 시간이 초과됐고 새 정책은 4016번에서도 큐브를 놓쳤다. [전체 기록](trials.csv)에 두 모델의 실패를 모두 포함했다.

## 실물 설정으로 계산한 범위

[오프라인 검사](check_g15.py)는 12월 16일 08시대 기록의 시작 관절값으로 `--from-current` 준비 목표 8개를 재계산해 저장값과 대조했다. 준비 목표 8개와 실제 도착 관절값 7개에 각각 공식 배치 10개를 조합했다. G15의 실물 설정과 FK·IK, 지연 보정, 관절 속도 상한, 엔코더 해상도를 적용해 닫기 명령까지 계산했다. 원본과 새 모델 모두 [150/150건](g15.csv)에서 닫기 명령까지 도달했다.

여기서 오차는 실물용 집게 방향에 맞게 조정한 목표와 파지 중심의 거리다. 평균은 0.358 → 0.347 mm, 95백분위는 0.531 → 0.569 mm였다. 작은 차이로 실물 정밀도를 판단할 수 없다. 관절이 속도 상한 내에서 목표를 따라간다고 가정했다. 부하, 접촉, 통신 지연, 카메라 가림이나 실제 잡힘·운반은 이 계산으로 검증할 수 없다.

기존 고정 준비 자세(접힌 12/16 자세)는 정책 pitch 0.56에서 첫 목표의 역기구학을 풀지 못했다. 이제 정책 실행과 [사전 검사](../../tests/test_preflight.py)는 이 경우 준비 목표를 정책 pitch로 다시 풀어(`ready_goal_realigned`) 시작한다. `--check-start --from-current`도 함께 쓸 수 있다. [가상 ROS 통합 테스트](../../tests/test_ros_transport.py)는 과거 보정값과 가상 모터로 8단계를 검사한다. 실제 장비의 가림과 HOLD 판정 문제는 별도다.

## 학습과 선택

- [학습 환경](../../learning/train_descend_xy.py)에서 원본으로 접근·운반하고 하강 행동만 학습한다. 외부 관측 12개와 행동 2개는 그대로 유지했다. 새 신경망 안에서만 수평 오차를 6 mm 단위로 확대했다.
- 회차의 절반은 관측 잡음을 끄고 나머지에는 원본 학습 설정의 편향 1 mm, 흔들림 0.4 mm와 0.035 rad를 적용했다. 학습 배치 seed는 100000 이상이다.
- 첫 실험에서 집기 오차만 줄이자 2000~2099의 잡음 없는 배치 중 3회에서 운반 중 큐브를 놓쳤다. 다시 학습할 때는 닫기 직전 중심 오차에 따라 최대 8점에서 mm당 1점을 빼고 최저 0점으로 제한했다. 기존 출력과의 차이 및 급격한 행동 변화에 비용을 주고 운반·놓기 실패 시 5점을 차감했다.
- [두 번째 학습](training_log.csv)은 8192스텝까지 진행했다. [후보 8개](selection.csv)에서 공식·경계 성공을 유지하면서 [개발 배치](development.csv) 100~129의 성공과 평균 오차, 08시 18분 54초와 08시 24분 02초의 도착 자세에서 개발 배치 100~109까지의 목표 오차를 비교했다. 6144스텝에 새 출력 50%를 반영한 후보는 공식 6번에서 잡힘을 잃었다. 최종적으로 4096스텝의 새 출력 25%를 채택했다.
- 공식·경계 배치는 회귀 검사와 후보 선택에 사용했다. 2000번대와 3000번대는 시행착오에 사용했다. 위 표에서 4000~4099가 최종 선택 후 처음 평가한 배치다.

## 재현

저장소 루트에서 실행한다. 아래 명령은 ROS와 모터를 사용하지 않는다. 학습과 평가 출력은 새 디렉터리에 저장한다.

```bash
python -m learning.train_descend_xy --output runs/xy_train --workers 8 --seed 17 --steps 8192
python -m learning.train_descend_xy --export runs/xy_train/checkpoints/rl_model_4096_steps.zip --xy-weight 0.25 --output runs/xy_export
python -m learning.evaluate_descend_xy --model runs/xy_export/policy_final.zip --output runs/xy_retrained --seed-start 4000
python -m learning.evaluate_descend_xy --output runs/xy_packaged --seed-start 4000
python -m records.descend_xy_sac.check_g15 --output runs/xy_g15.csv
python -m pytest -q tests/test_descend_xy.py tests/test_ros_transport.py -k "descend_xy or fine_xy"
```
