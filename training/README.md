# GA3B 최종 정책 학습 재현

기존 SAC 체크포인트에서 최종 GA3B 액터까지의 **출력층 추가 학습**을 재현한다. 기초 SAC 학습과 데이터 수집은 이 단계에 앞서 완료했다. 물리 시뮬레이터, ROS, 로봇 연결이 필요 없다.

## 실행

저장소 루트에서 실행한다. 검증 환경은 Linux/WSL, Python 3.10, PyTorch 2.9.1 CPU, Stable-Baselines3 2.9.2, NumPy 1.26.4다.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 stable-baselines3==2.9.2
python training/reproduce.py
```

기본 실행은 모델을 메모리에서 재학습해 검증한 뒤 종료한다. 새 체크포인트를 보관하려면 `python training/reproduce.py --output ga3b_rebuilt.zip`을 사용한다. 기존 파일은 덮어쓰지 않는다.

```text
XY5Z   328 trials, 64774 frames
GA3    141 trials, 28485 frames
GA3B   8 actor tensors, max absolute error 0
```

위 결과는 검증 환경에서 재현한 값이다. 스크립트는 학습을 마친 뒤 [실물 평가용 모델](../policies/ga3b/policy_final.zip)을 읽어 액터의 모든 텐서를 비교한다. 환경별 부동소수점 차이를 감안해 원소별 절대 오차 허용치는 0.000001로 설정했다. 저장 시각과 라이브러리 정보 등이 포함된 ZIP 자체의 바이트까지 같을 필요는 없다.

## 학습 과정

1. **XY5 → XY5Z**. `servo_c.zip`은 XY5와 가중치가 같은 시작 모델이다. `samples.zip`의 `refine/`에는 한 번 닫고 한 번 열어 성공한 328개 궤적이 있다. 높이와 개폐 시점을 반영해 평활화한 수직 행동을 목표로 Z 출력층을 두 가지 설정으로 릿지 회귀한다. 두 결과와 기존 Z 출력층을 각각 50%, 35%, 15% 반영한다.
2. **XY5Z → GA3**. `clean/`은 한 번 닫고 성공했으며 닫기 전 큐브 밀림이 1mm 미만인 141개 궤적이다. 동일 시점에서 원래 관측과 교사 관측의 출력 차이를 이용해 출력층을 갱신한다. 닫기 전 표본에 가중치를 주고, 조기 접촉이 있었던 궤적의 가중치는 0.35로 낮춘다.
3. **GA3 → GA3B**. 두 모델은 동일한 가중치를 사용한다. 실물 설정에서 놓기 목표의 X 보정을 −10mm에서 −12mm로 바꾸고 Y 보정 +4mm를 유지했다. 보정값은 가중치 검증과 별개다.

## 원본 자료

[원본 커밋 34cd09a의 평가 보관본](https://github.com/03leedo/rl-cube-manipulation/tree/34cd09a8e71efb9b279b2593d1ab296227f38b84/evaluation_1219)을 기준으로 선정된 모델의 학습 단계만 `reproduce.py`에 모았다.

| 제출 파일 | 보관본 내 경로 |
|---|---|
| `servo_c.zip` | `night/policies/night/servo_c/policy_final.zip` |
| `samples.zip` | `training/samples.zip` |
| `reproduce.py` | `training/zfit/fitb.py`의 ra5·ra1, `avg.py`의 rb3, `probe/learng.py`의 ga3 연산 |
| 검증 기준 | `jetson/runs/servo_c_low50_ga3b/policy_final.zip` |

스크립트는 두 입력 파일과 실물 평가용 모델을 각각 읽을 때 원본 SHA-256과 대조한다.
