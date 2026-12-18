# SAC 0.56 실험 자료

rl-cube-xyz5의 27116f1에서 검증한 시뮬레이션 후보입니다. 기본 정책의 관측 34개와 행동 5개를 유지합니다. 두 후보 모두 단계 규칙을 추가하지 않았습니다.

- mix는 6만 스텝 정책의 출력 이동량과 손목 회전량을 줄이고 최소 높이와 신경망 첫 층의 편향을 조정했습니다. 추가 탐색은 SAC 학습 스텝에 포함하지 않습니다.
- anchor140은 이전 행동에 대한 오차를 추가로 학습한 14만 스텝 체크포인트입니다. 기존 재생 버퍼가 없어 시범을 다시 생성했습니다. 12만 스텝 뒤부터는 그 시점의 버퍼를 이어서 썼습니다.
- effective 항목은 원래 학습 설정을 가리킵니다. 이후 변경은 adaptation과 continuation을 참고하세요.

## 검증 방법

별도 Linux 작업 사본의 프로젝트 최상위에 experiments/sac56의 내용을 복사하고 프로젝트의 Python 환경에서 아래를 실행합니다. ROS와 실물은 필요하지 않습니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python tables.py
mkdir -p runs
SIM_MODEL=policies/free_sac_56_mix/policy_final.zip python bench.py runs/recheck_mix.jsonl
SIM_MODEL=policies/free_sac_56_anchor140/policy_final.zip python bench.py runs/recheck_140.jsonl
```

stress는 지연 100~200ms, 서보 이득 4종과 긴 가림을 섞은 MuJoCo 48회입니다. reference 6회는 과거 큐브 위치·각도를 재사용했습니다. 당시 전체 관측 벡터가 없어 동작 자체를 재생하거나 정답 행동으로 쓰지는 않았습니다. nominal과 droop은 추가 지연이 없는 16회씩이며 adapter는 제어기와 단순화된 물리를 연결한 별도 시험입니다.

clean은 성공하면서 최초 놓기 후 재닫힘이 없고 나중에도 집게가 열린 채 충분히 떨어져 있던 경우입니다. 짧은 시험은 관찰 구간이 부족하므로 stress에서만 해석하세요. approach_deg와 carry_deg는 첫 닫기·열기 명령으로 구분한 손목 누적 회전 중앙값입니다. wrist_span_deg는 놓은 후 3.5~7.5초 범위에서 최대각과 최소각의 차이입니다.

시뮬레이션은 파지 중 큐브 중심이 집게 중심과 어긋나는 현상을 충분히 반영하지 못했습니다. 12월 18일 mix 실물 1회에서는 큐브가 칸에 걸려 재파지 후 시간 초과됐습니다. 이 결과만으로 실물 성공률을 추정할 수 없습니다.
