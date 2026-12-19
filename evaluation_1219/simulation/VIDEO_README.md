# G15 Advanced 시뮬레이션 재현

GA3B.zip은 GA3와 같은 가중치를 사용한다. 놓기 X 보정만 −10mm에서 −12mm로 바꿨다. 로봇이나 ROS에 연결하지 않는다. 이 자료는 시뮬레이션과 영상 재현용이며 실물 실행기는 포함하지 않는다.

## Ubuntu 22.04 / WSL, Python 3.10

압축을 푼 폴더에서 아래 명령을 실행한다. 영상 렌더링에 EGL과 한글 폰트가 필요하다. WSL 기본 경로는 /mnt/c/Windows/Fonts 이며 다른 환경은 malgun.ttf 및 malgunbd.ttf를 가진 폴더로 FONT_DIR을 지정한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r video-requirements.txt
export MUJOCO_GL=egl LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset OUT
python simulate.py
python render.py
python finish.py
```

simulate.py가 GA3B의 Seed 0~9를 순서대로 실행해 CSV와 매 0.05초의 관절·물체 상태 NPZ를 만든다. render.py는 각 회차의 동일한 상태를 두 시점으로 렌더링한다. 메모리가 부족하면 render.py의 Pool(8)을 Pool(2)로 바꿔도 된다. finish.py는 시드 순서대로 MP4를 결합하고 결과표를 8초 보여준다. 20fps에서 처음과 마지막 상태를 모두 표시하므로 회차당 마지막 프레임 0.05초가 포함된다. 로그 시간은 MuJoCo의 물리 시간이다.

## 조건

저장소 2e45240의 시뮬레이션을 기반으로 free_live.py의 단계 없는 정책을 사용한다. settings.json에서 장면과 제어 설정을 읽는다. _source와 학습 source는 과거 학습 경로 기록이며 해당 파일을 읽지 않는다. 놓기 오프셋은 X −12mm, Y +4mm, 수직 배율은 0.85다. 추가 위치 보정은 적용하지 않았다. 시작은 빈 집게와 비접촉 준비 자세다. 실물의 준비 자세 다섯 관절 목표를 사용하며 집게는 시뮬의 개방값이다. 실물 준비 이동, 카메라 인식, ROS 통신과 50Hz 보간을 영상에서 재현하지 않는다. 시뮬은 물리 상태와 서보 지연 모사를 사용한다.

목표 중심은 (390, 0) mm, 정사각형 한 변은 50mm다. 파지해 들고 내려놓은 뒤 집게가 해제되고 작업면에 지지된 큐브 밑면 전체가 영역 안에서 2초 이상 유지되어야 한다. 30초 상한을 적용한다. 첫 접촉과 재시도 모두 영상에 포함된다. 상단 시점의 큐브 윗면은 원근으로 인해 밑면과 다르게 보일 수 있으며 판정에는 시뮬 상태를 사용한다.
