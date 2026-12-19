# Sourced by lab.sh and session.sh from the repository root on the Jetson.
source "${G15_ROS_SETUP:-$HOME/ros2_base/install/setup.bash}"
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/vision/week07_vision_control${PYTHONPATH:+:$PYTHONPATH}"
