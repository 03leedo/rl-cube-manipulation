#!/usr/bin/env bash
set -e -o pipefail
cd "$(dirname -- "$0")"
source ./ros_env.sh
D=records/vision_first19
check_absent() {
    local nodes
    nodes=$(ros2 node list) || exit 1
    if grep -Fxq "$1" <<< "$nodes"; then
        echo "$1 already running. Do not launch twice." >&2
        exit 1
    fi
}
case "$1" in
  status)
    hostname
    ls -l /dev/serial/by-id/ || true
    ros2 node list
    ros2 topic info /target_pose || true
    tail -n 4 "$D/arm_driver.log" || true
    ;;
  camera)
    check_absent /top_camera_publisher
    exec python3 -u -m week07_vision_control.top_camera_publisher --ros-args -p config_path:="$PWD/vision/week07_vision_control/config/vision.yaml"
    ;;
  vision)
    check_absent /g15_cube_vision
    test -s calibration.yaml
    exec python3 -u -m perception.vision --config config.yaml --calibration calibration.yaml
    ;;
  fk|ik)
    check_absent "/${1}_solver"
    exec ros2 run week06_ee_control "${1}_solver"
    ;;
  driver)
    check_absent /arm_driver
    check_absent /g15_control
    installed="$(ros2 pkg prefix --share week06_ee_control)/config/joints.yaml"
    cmp ros2_ws/src/week06_ee_control/config/joints.yaml "$installed" || {
        echo 'Joint configuration mismatch. Check the ROS workspace.' >&2
        exit 1
    }
    device=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["device"])' "$installed")
    test -c "$device" || { echo "Arm USB missing: $device" >&2; exit 1; }
    mkdir -p "$D"
    ros2 run week06_ee_control arm_driver 2>&1 | tee -a "$D/arm_driver.log"
    ;;
  cube) exec ros2 topic echo /g15/cube_observation --once --full-length ;;
  stop) exec ros2 service call /g15/stop std_srvs/srv/Trigger '{}' ;;
  *) echo 'Usage: bash lab.sh status|camera|vision|fk|ik|driver|cube|stop' >&2; exit 2 ;;
esac
