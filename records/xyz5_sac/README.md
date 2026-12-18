# XYZ5 SAC: 집게와 손목까지 정책이 정하는 5행동 정책 (#73)

`xyz_sac`(행동 3개, 집게·손목은 규칙)에서 실행 중 규칙을 뺀 버전이다. 모델은 `policies/xyz5_sac/`.

## 구조

- 행동 5개 [-1, 1]: dx·dy·dz(8 mm), 집게(+0.5 넘으면 열기, -0.5 밑이면 닫기), 손목 회전(한 틱 최대 0.2 rad).
- 접근부터 닫기·놓기·물러나기·유지까지 모든 단계에서 정책 출력이 명령이 된다(`g15_xyz_grip_yaw_all_v2`, 관측 31개).
- 규칙은 시연 생성과 보상에만 쓴다. 관측에는 큐브·목표까지 남은 거리와 손목 각도가 들어간다.
- 실행 중 남는 것: 높이 하한·상한, IK·작업공간 확인, 시간 제한, 잡힘·들림·놓임·성공 판정.

## 학습 (신경망 하나)

1. `learning.train_full --gripper policy_all`: 시연 + DAgger 행동 복제.
2. `learning.train_xyz5_direct`: 같은 actor를 SAC로 6,000 step.
3. `train/stage3_sac_long.py`: 카메라 지연·가림을 넣어 12,000 step까지.
4. `train/stage4_close.py`: 놓은 뒤 밀림과 닫는 동안 밀림에 벌점. 120,000 step 저장본이 이 정책이다.

3·4는 실행했던 스크립트를 그대로 보관한 것이다. 다시 돌리려면 `runs/` 아래 원래 폴더에 두어야 한다.

## 비교 (seed 7000~7099, `trials_7000.csv`, 같은 배치)

| 조건 | xyz_sac | xyz5_sac |
|---|---|---|
| official | 9/10 | 10/10 |
| clean | 96/100 | 98/100 |
| edge | 8/8 | 8/8 |
| bias1 | 97/100 | 96/100 |
| friction 0.7 | 76/100 | 100/100 |
| friction 1.3 | 92/100 | 99/100 |
| 팔 멈춤 floor | 88/100 | 98/100 |
| 합계 | 466/518 | 509/518 |

가상 ROS(실물 실행기 경유) 배치 2개를 3번씩: xyz_sac 6/6, xyz5_sac 6/6.

## 주의

- **실물에서는 아직 실행하지 않았다.**
- 더 오래 학습한 저장본은 쓰지 않는다. 같은 학습의 1,200,000 step은 시뮬 선택 평가 98/100이지만 가상 ROS에서 0/6
  (`phase_timeout:CLOSE`)이다. 12만 step은 저장본 20개 중 가상 ROS 결과가 가장 좋은 것을 골랐다.
- 닫는 동안 자리를 고정하던 규칙이 없다. 실물에서 닫힘 확인이 늦으면 팔이 밀릴 수 있으니 CLOSE 구간을 먼저 본다.

## 움직이지 않는 시작 점검

```
python -m robot.control --mode policy --from-current --check-start --model policies/xyz5_sac/policy_final.zip
```
