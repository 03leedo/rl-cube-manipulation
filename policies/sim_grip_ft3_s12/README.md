# sim_grip_ft3_s12 (#68)

`descend_ftpc_n_s12`와 같은 제어 설정(접근·하강 정렬·운반 정책, 하강 잔차 ±2 mm)으로,
단단한 잡기 접촉·실물 관절 속도/서보 가속 모델·실물 놓기 판정·밀기 벌점·그리퍼 정지 후 들기를 넣은 시뮬에서 이어 학습했다.

| 파일 | 내용 |
|---|---|
| `policy.zip` | `runs/ft3_s12/policy_best.zip` (long_s7 50만 → ft_push_s12 15만 → ft3 30만 중 최고) |
| `config_resolved.yaml` | 학습 설정 |

평가 (실물 관절 모델, 학습에 안 쓴 seed)
- 깨끗한 조건 seed 300~499: 193/200 (`descend_ftpc_n_s12` 같은 조건 약 90~96%)
- seed 300~399, 비전 치우침 2 mm: 95/100 (기존 89), 마찰 절반 92/100 (92)
- 가혹(치우침 3 mm·흔들림 2배): 92/100 (87), 마찰 절반 91/100 (87)

실행: `MODEL=policies/sim_grip_ft3_s12/policy.zip` (docs/g15_run.md P1)
