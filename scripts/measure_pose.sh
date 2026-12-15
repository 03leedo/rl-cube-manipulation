#!/bin/bash
set -e
cd "$(dirname "$0")/.."
source "$HOME/ros2_base/install/setup.bash"
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source "$HOME/week7/.venv/bin/activate"
python3 -m robot.measure_pose
