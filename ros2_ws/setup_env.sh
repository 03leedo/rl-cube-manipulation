#!/bin/bash

source "$HOME/ros2_base/install/setup.bash"
source "$HOME/term_project_wen/ros2_ws/install/setup.bash"

export AMENT_PREFIX_PATH="$HOME/term_project_wen/ros2_ws/install/week06_ee_control${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
