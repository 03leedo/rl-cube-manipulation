# GA3B 실물 실행

이 문서는 제출본 전용이다. 기존 두 설치 폴더에 분리돼 있던 제어 코드와 비전·드라이버 코드를 같은 저장소에서 읽는다. **기존 실습실 설치본은 보존하고 별도 폴더에서 검증한다.** 제출본의 통합 경로는 오프라인에서 확인했다. 운영 중인 로봇에 새로 배포해 검증한 이력은 없다.

## 환경과 파일 확인

Jetson에서 ROS 2, colcon, cv_bridge, 카메라 드라이버, Feetech `scservo_sdk`, OpenCV, Jetson용 PyTorch와 torchvision, Ultralytics 8.3.253, Stable-Baselines3, PyYAML이 필요하다. PC용 `requirements.txt`를 Jetson 시스템 환경에 설치하지 않는다. 아래 명령은 저장소 루트에서 실행한다.

```bash
source "${G15_ROS_SETUP:-$HOME/ros2_base/install/setup.bash}"
(cd ros2_ws && colcon build --base-paths src ../vision/week07_vision_control)
source ./ros_env.sh
python3 -m tests.check_vision
bash lab.sh status
```

- ROS 기본 환경 경로가 다르면 각 터미널에서 `G15_ROS_SETUP`에 실제 `setup.bash` 경로를 지정한다. 실행기는 ROS 도메인 15를 사용한다.
- [관절 설정](../ros2_ws/src/week06_ee_control/config/joints.yaml)의 `device`가 실제 팔의 USB 장치인지 확인한다. 드라이버 실행기는 빌드한 패키지의 설정과 소스의 설정이 다르면 중단한다.
- [카메라 보정](../calibration.yaml)은 12월 19일 설치 위치를 기준으로 한다. 카메라나 판 위치가 달라졌다면 좌표를 다시 검증한다. 비전 검사는 모델 로딩과 빈 프레임 거부만 확인한다.
- 팔을 지지하고 관절과 집게의 끼임 범위를 비운다. 장비 고정 상태, 비상정지 수단, 주변 작업자를 확인한다. 다른 실행기나 동일 토픽 발행자가 있으면 동시에 실행하지 않는다.

## 창별 실행 순서

각 창에서 같은 제출본 루트로 이동한다. 장비 상태가 불명확하면 중단하고 담당자와 확인한다.

| 창 | 명령 | 확인 사항 |
|---|---|---|
| 1 | `bash lab.sh camera` | `/top_camera_publisher` |
| 2 | `bash lab.sh vision` | `/g15_cube_vision` |
| 3 | `bash lab.sh fk` | `/fk_solver` |
| 4 | `bash lab.sh ik` | `/ik_solver` |
| 5 | `bash lab.sh driver` | 팔을 지지한 상태에서 시작한다. 시작 시 토크가 풀릴 수 있다. |
| 6 | `bash lab.sh status` 및 `bash lab.sh cube` | 노드 중복, 좌표, 드라이버 상태를 확인한다. |
| 7 | `bash session.sh ga3b` | 아래 점검을 마친 뒤 한 번만 로딩한다. |

5번 창의 이번 시작 로그에서 `Servo torque disabled on startup` 또는 `Servo torque disabled`를 확인한다. 토크 해제 후 빈 집게를 열고 팔을 안정된 시작 자세로 둔다. 큐브 관측이 `valid: true`이며 큐브 중심이 `0.27 ≤ x_m ≤ 0.33`, `−0.06 ≤ y_m ≤ 0.06` 범위에 있는지 확인한다. 양쪽 경계값을 포함하며, 실제 시작은 반올림 전 좌표의 연속 표본으로 검사한다. 모델 로딩 전에는 `/g15_control`이 없어야 하며 `/target_pose` 발행자 수가 0이어야 한다. 로딩 후에는 1이다.

## 반복 및 종료

1. `READY`를 기다린다. 준비 이동과 목표 경로에서 손과 지지물을 빼고 비상정지를 확인한 뒤 시작 신호에 맞춰 `go`를 한 번 입력한다. 시작 전 입력을 대기열에 넣지 않는다.
2. `go`에는 준비 이동도 포함된다. 준비 이동은 현재 관절에서 기록된 낮은 준비 자세로 진행하며, 이후 SAC 정책을 실행한다. 준비 동작에 추가 중간점을 넣지 않는다.
3. 팔이 실제로 정지한 것을 확인한 뒤 팔을 지지하고 끼임 범위를 비운 상태에서 `off`를 입력한다. **토크 해제 확인 후에만** 재배치하거나 종료한다. 종료 시 7번 창을 닫고 직접 실행한 5~1번을 역순으로 종료한다.
4. 기록은 `records/session_*/control*.jsonl`, 드라이버 로그는 `records/vision_first19/arm_driver.log`에 생성된다. 준비 자세와 안전 검사, 종료 사유를 함께 확인한다.

위험 시 현장 비상정지를 사용한다. `bash lab.sh stop`은 통신에 의존하는 제어 중단 요청이며 토크 해제 기능은 없다. 로그 단절, 정지 실패, 토크 상태 불명 시 팔을 만지거나 드라이버를 다시 시작하지 않는다. Ctrl+C나 SSH 종료만으로 토크가 해제됐다고 판단하지 않는다.

[원본 현장 설치 매뉴얼](https://github.com/03leedo/rl-cube-manipulation/blob/34cd09a8e71efb9b279b2593d1ab296227f38b84/evaluation_1219/jetson/Jetson_Evaluation.md)
