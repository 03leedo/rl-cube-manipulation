# P1~P5 후보 학습과 평가 재현

학습을 다시 할 때만 사용한다. [실험 순서](../FIVE_POLICIES.md)에 따라 배포된 정책을 바로 시험할 수 있다. 실험에 사용한 환경은 WSL Ubuntu, Python 3.12, PyTorch 2.9.1 CPU, Stable-Baselines3 2.9.2, MuJoCo 3.11.0이다. 재학습 환경과 난수 처리에 따라 숫자는 달라질 수 있다.

## 시범 학습과 SAC

모델별로 기존 8단계 제어기가 성공한 시뮬레이션 시범 96회, 행동을 흔들어 교정하는 시범 220회, 12월 16일 목표 관절각 주변에서 시작하는 시범 95회를 수집했다. 마지막 묶음은 일부 시범에서 집기 전후의 카메라 관측을 가렸다. 최종 5개 모델은 모두 이 411회 묶음으로 행동을 모방한 뒤 시뮬레이터에서 SAC로 추가 학습했다. SAC 중에도 모방 손실을 함께 사용했다. 보상만으로 처음부터 훈련한 실험과는 조건이 다르다.

시범은 학습 때만 사용한다. 출력층이 5개인 정책 하나가 매 시점 한 번에 전체 행동을 출력한다. 실행 중 구간을 분류해 다른 모델로 넘어가지 않는다. 후보별 변화는 `learning/five.py`의 `CANDIDATES`와 `runs/five/P번호/demo.json`에 기록된다. P4의 관측 오차는 XY 고정 편향과 매 틱 흔들림 표준편차 각각 0.5 mm, yaw 표준편차 0.035 rad이다. P5는 마찰의 배율을 매 회차 바꿨다.

## 새 경로에서 재현

아래는 Bash 예시다. 학습 명령은 로봇이나 ROS에 연결하지 않는다. 기존 `runs/five`는 원본으로 보존한다. 공간 절약을 위해 압축본에는 중간 모델과 학습용 배열을 제외했다. `pose_rl.jsonl`은 2,500스텝 전체의 회차 로그이므로 채택된 스텝 이후의 기록이 포함될 수 있다.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=runs/retrain_01
mkdir "$R"
for P in P1 P2 P3 P4 P5; do
  python3 -m learning.five "$P" --root "$R" --count 96
  python3 -m learning.five_refine "$P" --root "$R" --count 220 --noise 0.15
  python3 -m learning.five_actor "$P" --root "$R" --output guided --extra perturbed --epochs 80
  python3 -m learning.five_sac "$P" --root "$R" --parent guided --label rl --steps 4000 --replay 48 --anchor 80 --actor-lr 0.000001
  python3 -m learning.five_refine "$P" --root "$R" --label transfer --transfer --count 95 --noise 0.1
  python3 -m learning.five_actor "$P" --root "$R" --output pose --extra perturbed,transfer --epochs 90 --seed-offset 412
  python3 -m learning.five_sac "$P" --root "$R" --parent pose --label pose_rl --steps 2500 --replay 40 --anchor 80 --actor-lr 0.000001 --extra perturbed,transfer
  python3 -m learning.five_rank "$P" --root "$R" --transfer-check --publish
  python3 -m learning.five_eval "$P" --root "$R" --checkpoint policy --scenario normal --start 0 --count 10 --label official
  python3 -m learning.five_eval "$P" --root "$R" --checkpoint policy --scenario aligned --start 200 --count 10 --label aligned
  python3 -m learning.five_eval "$P" --root "$R" --checkpoint policy --scenario obstruction --start 200 --count 10 --label occlusion
done
python3 scripts/five_report.py --root "$R"
```

개발용 seed 100~107에서 일반 시범과 추가 시범 계열별로 체크포인트를 고른다. 그 두 모델에 시작 자세 변경과 가림을 각각 seed 150~155로 추가 확인한다. 성공, 안착, 운반, 들기, 접촉 수 순으로 비교하고 동률이면 IK 거부와 행동 변화가 적은 모델을 우선한다. 선택 결과는 `selection.json`, 가중치와 검증값은 `policy.zip`과 `policy.single.json` 두 파일이다. 중간 저장은 해당 시점의 SAC 업데이트 직전에 발생하므로 200스텝 파일은 업데이트 199회다. 최종 파일은 마지막 업데이트까지 포함한다.

## 기울기 변경 비교

모델을 고른 뒤 동일한 11개 고정 위치에서 기울기만 바꾸어 확인한 추가 실험이다. 시뮬레이터의 원래 기울기를 사용한 비교군과 실물 설정의 기울기를 사용한 조건을 나눴다. 집게·손목의 실제 구조, 모터 지연과 접촉을 재현하는 실험은 아니다. 실제 장비 설정은 수정하지 않는다. 기본 검증과 합산하지 않는다.

```bash
for P in P1 P2 P3 P4 P5; do
  for S in lab_reference lab_pitch; do
    python3 -m learning.five_eval "$P" --root "$R" --checkpoint policy --scenario "$S" --start 400 --count 3 --label "$S"
    python3 -m learning.five_eval "$P" --root "$R" --checkpoint policy --scenario "$S" --start 420 --count 8 --label "scan_$S" --placements D E:290:40:0 F:300:50:0 G:280:50:-5 H:310:-20:0 I:300:-10:0 J:275:30:5 K:285:40:5
  done
done
python3 scripts/five_report.py --root "$R"
```

`--trace`를 붙이면 초기 120틱과 이후 25틱마다 행동과 시뮬레이션 상태를 기록한다. 현장 동작과 재학습은 [기록 안내](lab_five.md)와 [구간 학습](single_merge.md)을 참고한다.
