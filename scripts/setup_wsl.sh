#!/usr/bin/env bash
# WSL Ubuntu 22.04 setup: ROS 2 Humble + MuJoCo + RL tools
# Usage: git clone <repo> ~/term_project_g15 && cd ~/term_project_g15 && bash scripts/setup_wsl.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$REPO_ROOT/.venv_pc"

echo "==> [1/4] Base packages"
sudo apt-get update
sudo apt-get install -y software-properties-common curl git build-essential \
  python3-pip python3.10-venv ffmpeg \
  libgl1 libglfw3 libosmesa6 mesa-utils
sudo add-apt-repository -y universe

echo "==> [2/4] ROS 2 apt repository"
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null

echo "==> [3/4] ROS 2 Humble desktop + dev tools"
sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y ros-humble-desktop ros-dev-tools \
  ros-humble-xacro ros-humble-joint-state-publisher-gui ros-humble-robot-state-publisher
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update

grep -qxF 'source /opt/ros/humble/setup.bash' ~/.bashrc || \
  echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc

echo "==> [4/4] Python venv ($VENV)"
# Same layout as the week 9 lab: system python3.10 + --system-site-packages,
# so rclpy (from /opt/ros/humble) and the pinned MuJoCo/RL stack both import.
set +u  # ROS setup.bash reads unset variables
source /opt/ros/humble/setup.bash
set -u
if [ ! -f "$VENV/pyvenv.cfg" ]; then
  /usr/bin/python3.10 -m venv --system-site-packages "$VENV"
fi
touch "$VENV/COLCON_IGNORE"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --no-cache-dir -r "$REPO_ROOT/project/requirements-pc.txt"
# system python3-nacl (pulled in by ROS) is visible via system-site-packages and needs cffi for pip check
python3 -m pip install --no-cache-dir cffi
python3 -m pip check

cat <<EOF
==> Done. In each new terminal:
  source /opt/ros/humble/setup.bash
  source $VENV/bin/activate
  export PYTHONDONTWRITEBYTECODE=1
EOF
