# 큐브 윗면 신경망 (12/19)

YOLO가 찾은 보라색 큐브의 윗면 중심, 각도, 가려졌는지를 예측한다. 실행 코드는 `perception/cube_net.py`,
설정은 `config.yaml`의 `vision.pose_model_path`다. `null`로 두면 이전 계산식을 쓴다.

학습 사진은 실제 작업판 사진(`vision/datasets/g15_253`)에 위치와 각도를 아는 큐브, 그림자, 집게, 빨간 점을 그려 만든다.
학습 배경은 train, 비교 배경은 val이다. 실제 사진에는 각도 정답이 없다.

| 같은 사진 비교 | 계산식 | 신경망 |
|---|---|---|
| 합성 1216장 통과 | 897 | 1216 |
| 위치 오차 중앙 / 95% (mm) | 1.6 / 4.9 | 0.3 / 0.9 |
| 각도 오차 중앙 / 95% (도) | 2.1 / 11.3 | 0.5 / 1.7 |
| 12/18 실제 사진 42장 통과 | 38 | 40 |
| 실제 사진에 잡음을 넣었을 때 각도 흔들림 중앙 / 최대 (도) | 4.5 / 21.5 | 1.6 / 4.8 |

카메라 위치나 보정(`calibration.yaml`)이 크게 바뀌면 다시 학습한다. 프로젝트 루트에서:

```bash
export PYTHONPATH=.:vision/cube_net/training
mkdir -p /tmp/cube_net
python vision/cube_net/training/gen.py /tmp/cube_net 80000 /tmp/cube_net      # 약 30초 (20코어)
python vision/cube_net/training/train_cnn.py /tmp/cube_net 16                 # 약 8분 (CPU 20코어)
python vision/cube_net/training/cmp_cnn.py /tmp/cube_net /tmp/cube_net
```
결과 `/tmp/cube_net/net.pt`를 `vision/cube_net/cube_top.pt`로 복사한다.
