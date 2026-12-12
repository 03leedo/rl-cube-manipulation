set -e
cd "$HOME/term_project_wen"
source vision/install/setup.bash
source "$HOME/week7/.venv/bin/activate"
export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 -m records.grasp_check.sample
