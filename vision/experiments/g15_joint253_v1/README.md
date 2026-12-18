# g15_joint253_v1

candidate/vision_pose_best.pt는 joint253/weights/best.pt와 동일합니다. 원래 운영 모델은 vision/week07_vision_control/models에 있습니다. 학습 설정은 joint253/args.yaml, 지표는 joint253/results.csv, 로그는 train.log에서 확인합니다. stream_summary.csv는 같은 배치 40장 비교 출력에서 추린 결과입니다.

Jetson 수업 환경에서 저장소의 vision 폴더로 이동한 후 아래 명령으로 두 모델을 비교할 수 있습니다. evaluate.py는 같은 폴더의 compare.csv를 다시 쓰므로 별도 사본에서 실행하세요.

```bash
source ~/week7/.venv/bin/activate
python3 experiments/g15_joint253_v1/evaluate.py
```

새로 학습할 때는 같은 vision 디렉터리에서 아래 명령으로 학습 폴더와 경로 설정을 생성합니다. 기존 실험에 사용한 train/val 분할을 유지합니다.

```bash
python3 experiments/g15_joint253_v1/prepare_paths.py
python3 yolo_finetune.py --config runs/retrain253/vision.yaml --data datasets/g15_253/local.yaml --name joint253
```
