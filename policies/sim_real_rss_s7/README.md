# sim_real_rss_s7 (#70)

12/16 실물 결과를 반영한 시뮬에서 ft3_s12를 이어 학습한 정책입니다(seed 7, 30만 Step 중 20만 Step 체크포인트).
실물 실행 설정은 ft3_s12와 같습니다(`policy_phases` 접근·하강·운반, `descend_residual_scale_m` 0.002).

## 학습 조건에 더한 것

- `model.real_servo.kp_range` [50, 200]: 팔 5축 서보 위치 게인을 회차마다 랜덤으로 뽑습니다. 실물 손목 처짐을 재현하는 범위입니다.
- 실물 실행기와 같은 XYZ 적분 보정(`lag_compensation`)과 z 허용 8 mm
- `model.initial_grasp_center_range`: 잡는 중심의 시작 위치를 x 0.15~0.27, y ±0.12, z 0.06~0.09에서 뽑습니다. 실물 `--from-current` 시작을 흉내 냅니다.

정책 판정 설정(task·observation·control)은 config.yaml과 같습니다.

## 평가

실물형 조건은 랜덤 시작 + kp 50~200입니다. 각 칸은 비전 노이즈(jitter+bias2, harsh) × 마찰(1.0, 0.5) 4조건 합계입니다.

| 정책 | 실물형, seed 300~399 | 실물형, seed 400~499 | 기본 시뮬, seed 300~499 |
|---|---|---|---|
| sim_grip_ft3_s12 | 266/400 | – | 193/200 |
| **sim_real_rss_s7** | **381/400** | **385/400** | **196/200** |

ft3_s12는 x < 0.19에서 시작하면 큐브 반대쪽으로 움직여 IK 실패·접근 시간 초과가 났습니다.
이 정책은 행동 변화량도 0.19에서 0.05로 줄어 더 부드럽습니다.

## 실물 실행

```bash
python3 -m robot.control --mode policy --config config.yaml --model policies/sim_real_rss_s7/policy.zip --from-current --real
```

실행 전 점검은 같은 옵션에 `--real` 대신 `--check-start`를 씁니다.
