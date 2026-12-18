# 12월 19일 실물 시험 순서 (#73)

새 모델은 시뮬에서만 확인했다. 실물 성공 기록이 있는 것은 `policies/final/*`뿐이다.
작업 공간을 비우고 비상정지를 준비한 뒤, 로봇 앞에 있는 사람이 매번 시작한다.

| 순서 | 할 일 | 넘어가는 기준 |
|---|---|---|
| 1 | 팔을 멈춘 채 새 비전만 확인. 검은 칸·흰 칸, 0°·45° | 위치 오차 5 mm 안, 값이 끊기지 않음 |
| 2 | `policies/final/left7`로 1회. x 0.30, y +0.03 부근 | 어제처럼 성공 |
| 3 | `policies/night/steady_real`로 같은 위치 1회 | 성공. 놓인 위치를 기록 |
| 4 | 필요하면 보정을 고쳐 같은 위치 1회 더 | 큐브가 목표 중심에서 5 mm 안 |
| 5 | y 0, −0.03, −0.055 순서로 1회씩 | 큐브를 밀지 않고 잡음 |
| 6 | 과제처럼 임의 위치·각도로 4회. 설정은 바꾸지 않음 | 3회 이상 성공 |

2번이 실패하면 새 모델 문제가 아니므로 비전이나 장치를 먼저 본다. 새 비전이 의심되면 루트 `config.yaml`의
`vision.pose_model_path`를 `null`로 두면 어제 쓴 계산식으로 돌아간다.
3~5번이 좋지 않으면 `policies/night/servo_c`를 한 번 시험하고, 그래도 안 되면 `policies/final/left7`을 쓴다.
`servo_c`의 보정 −6, −4도 예상값이므로 놓인 위치를 먼저 확인한다.

## 실행

준비와 토크 확인은 [g15_run.md](g15_run.md)를 따른다. 모델마다 그 폴더의 `config.yaml`을 함께 쓴다.

```bash
M=policies/night/steady_real
python3 -m robot.control --mode policy --config $M/config.yaml --model $M/policy_final.zip \
  --ready-pose policies/final/ready_verified.yaml --prepare-first --real \
  --record "records/steady_real_$(date +%Y%m%d_%H%M%S)"
```

다른 터미널에서 시작과 정지를 한다.

```bash
ros2 service call /g15/start std_srvs/srv/Trigger '{}'
ros2 service call /g15/stop std_srvs/srv/Trigger '{}'
```

## 놓는 보정 고치기

`$M/config.yaml`과 `$M/config_resolved.yaml`의 `control.place_offset_xy_m`을 같은 값으로 고친다.
새 보정 = 지금 보정 − (놓인 큐브 중심 − 목표 중심). 목표 중심은 (390, 0) mm이다.
예: 큐브가 x 396, y +3에 놓였고 보정이 −9, −4이면 −15, −7로 바꾼다. 한 번 결과만 보고 바꿀 때는 절반만 옮긴다.
