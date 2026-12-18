# descend_ftpc_n_s12 (#56)

정책이 접근·하강 정렬·운반 XY를 맡는다. 하강은 규칙 목표점 + 정책 잔차 ±2 mm다.
config.yaml control의 `policy_phases`·`descend_residual_scale_m`이 이 정책의 `config_resolved.yaml`과 같아야 실물 실행기가 불러온다.

| 파일 | 내용 |
|---|---|
| `policy.zip` | 최종 정책 (`runs/ftpc_n_s12/policy_best.zip`) |
| `config_resolved.yaml` | 2단계 확정 설정: 실측 노이즈, 학습률 1e-4, 40k, `init_policy` = 1단계 정책 |
| `stage1_config_resolved.yaml` | 1단계 확정 설정: 잔차 하강 + 중심 잡기·놓기 중심 보상, 개선형 80k, seed 12 |

평가 (`records/descend_noise_eval.py`, 자세한 내용은 `records/descend_policy.md`)
- 공식 seed 0~9: 8조건 80/80
- 경계 배치: 64/64
- 홀드아웃(seed 300~399 · 400~499) 기본 8조건: 792/800 · 794/800 (현재 정책 786 · 780)
- 가혹 4조건(치우침 2~3 mm, 마찰 0.5·0.3): 354/400 · 352/400 (현재 정책 289 · 282)

이 문서는 이전 모델의 평가 기록이다. 실물 실행은 [grasp_place_sac 안내서](../../docs/g15_quickstart_grasp_place.md)를 따른다.
