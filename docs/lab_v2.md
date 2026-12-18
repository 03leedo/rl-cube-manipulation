# G15 v2 실습 · D 배치에서 다섯 정책 비교

처음이라면 [두 장비의 실행 순서](../G15_v2_LAB.md)를 먼저 확인한다. 실습 PC의 Ubuntu 터미널에서 브랜치를 복제했거나 압축을 푼 `g15` 폴더로 이동한다. **v2는 첫 명령 검사, 계획 생성, 매회 명령 표시, 구간 학습에 모두 `--models runs/five_v2`를 붙인다.** 생략하면 기존 `runs/five`가 선택된다.

## 1. 환경과 계획 준비

```bash
source /opt/ros/humble/setup.bash
source ~/term_project_wen/.venv/bin/activate
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -c 'import rclpy, mujoco, torch, stable_baselines3; print("환경 확인 완료")'
bash single_lab.sh check
LAB=records/lab_v2
READY=records/ready_v2.yaml
python3 scripts/lab_five.py plan "$LAB" --models runs/five_v2 --placements D
```

새 실험마다 사용하지 않은 폴더에 계획을 한 번만 만든다. **D는 `base_link` 기준 큐브 중심 X 280 mm, Y +40 mm, yaw 0°**다. P1부터 P5까지 매회 큐브 배치, 준비 자세, 카메라 보정을 동일하게 복원한다.

## 2. 오늘의 준비 자세와 첫 명령 확인

[장비 안내서](g15_run.md)의 관절 피드백과 카메라를 준비한다. 1-1절 옛 브랜치 복제는 건너뛰고 `~/g15-run`을 이번 압축본의 `g15` 경로로 바꾼다. Jetson에서 드라이버와 FK·IK, 카메라, 인식 노드를 실행한다. 현장 보정 파일은 보존한다. 이전 정책 실행기는 종료한다. 빈 집게가 열린 상태로 현장에서 확인한 자세에 정지한 뒤 실습 PC에서 측정한다. 기존 파일이 있으면 `READY`에 새 이름을 지정한다.

```bash
python3 -m robot.ready_pose --config config.yaml --seconds 2 --output "$READY"
python3 scripts/five_first_step.py --models runs/five_v2 --ready-pose "$READY" --placements D
```

두 번째 명령은 저장한 자세와 가시 상태의 큐브로 첫 목표만 계산한다. 거부된 후보가 있으면 자세와 보정을 확인한다. 5개 모두 통과해도 이후 경로와 파지 성공은 별도 확인이 필요하다.

## 3. 한 회씩 기록

```bash
TRIAL=D-P1-r01
python3 scripts/lab_five.py next "$LAB" --models runs/five_v2 --ready-pose "$READY" --trial "$TRIAL"
```

`next`는 명령을 **표시만** 한다. 출력에 `runs/five_v2/P1/policy.zip`이 있는지 확인한다. 표시된 `--check-start`를 통과한 뒤 `--dry-run`으로 관측과 첫 명령을 확인한다. [시작·정지 절차](lab_five.md#2-한-회차씩-기록)에 따라 무구동 실행기를 종료한다.

준비 자세와 [중단 수단](g15_run.md#6-중단과-토크-해제)을 확인하고 실물용 명령을 표시한다. 한 번에 하나의 실행기만 사용한다. 실물 실행기에서 시작을 요청하면 팔이 움직일 수 있다.

```bash
python3 scripts/lab_five.py next "$LAB" --models runs/five_v2 --ready-pose "$READY" --trial "$TRIAL" --real
```

종료 후 `$LAB/$TRIAL/control.jsonl`을 확인한다. 다음은 잡고 들었으나 운반 중 놓친 경우의 **입력 예시**다. 직접 확인한 항목만 채우고 불확실하면 생략한다. `hold`는 완전히 놓인 큐브 밑면 전체가 목표 안에서 2초 유지됐는지 뜻한다.

```bash
python3 scripts/lab_five.py review "$LAB" "$TRIAL" --pick yes --lift yes --carry no --place no --hold no
python3 scripts/lab_five.py report "$LAB"
```

`TRIAL`을 `D-P2-r01`부터 `D-P5-r01`까지 바꿔 3절을 반복한다. 결과는 `by_policy.csv`에서 비교한다.

## 4. 좋은 구간 선택과 전달

선택은 노트북에서도 가능하다. 아래 `52 64`는 예시다. `trace`의 경과 시간과 관찰 기록을 대조해 실제로 잘된 구간을 고른다. 스텝 번호는 0부터 양끝 포함이다. 한 파일에 여러 회차가 있으면 `review`, `trace`, `mark`에 `--run 1`처럼 시작 순서를 붙인다.

```bash
python3 scripts/lab_five.py trace "$LAB" D-P1-r01 --every 5
python3 scripts/lab_five.py mark "$LAB" D-P1-r01 grasp 52 64
python3 scripts/lab_five.py bundle "$LAB" --out g15_lab_v2.zip
```

ZIP에는 실물 수치 로그와 표가 들어간다. **실험 당시 `config.yaml`은 별도로 보관한다.** 영상, 메모, 설정, 모델은 ZIP에 포함되지 않는다.

## 5. 노트북에서 한 정책으로 학습

같은 v2 모델 5개가 있는 `g15` 폴더에서 ZIP을 새 폴더에 푼다. 실험 때 사용한 설정으로 `--config`를 지정한다. 아래는 P2를 기준으로 삼고 다른 후보가 잘한 구간을 하나 이상 선택한 경우다.

```bash
unzip g15_lab_v2.zip -d records/received_v2
python3 -m learning.single_merge --models runs/five_v2 --config config.yaml \
  --segments records/received_v2/segments.csv --parent P2 --out runs/merge_v2_01
```

출력은 새 폴더에 저장된다. [구간 학습 안내](single_merge.md)에 따라 `report.json`에서 비교 결과와 제외된 구간을 확인한다. `review_candidate`는 추가 검토 대상이며 자동 배포되지 않는다.
