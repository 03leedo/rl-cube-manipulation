#!/usr/bin/env bash
# WSL Ubuntu 22.04 setup: ROS 2 Humble + MuJoCo + RL tools
# Usage: bash scripts/setup_wsl.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "==> [1/4] Base packages"
sudo apt-get update
sudo apt-get install -y software-properties-common curl git build-essential \
  python3-pip python3-venv ffmpeg \
  libgl1-mesa-glx libglfw3 libosmesa6 mesa-utils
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
grep -qF '$HOME/.local/bin' ~/.bashrc || \
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc

echo "==> [4/4] Python packages (MuJoCo, RL) - installed for system python3 so rclpy can import them"
python3 -m pip install --user --upgrade pip
# CPU build of torch: small MLP policies (SB3) train fine on CPU, and the wheel is much smaller than CUDA
python3 -m pip install --user torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --user -r "$(dirname "$0")/../requirements.txt"

echo "==> Done. Open a new terminal (or: source ~/.bashrc)"
