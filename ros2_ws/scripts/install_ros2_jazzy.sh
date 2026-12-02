#!/usr/bin/env bash
# Install ROS 2 Jazzy (Ubuntu 24.04) for the orchard robot: ros-base + the packages the
# stack uses. Same script works on WSL2 (development) and on the Raspberry Pi 5 (robot).
# Usage (as root):  bash ros2_ws/scripts/install_ros2_jazzy.sh [--desktop]
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get install -y -qq software-properties-common curl locales
locale-gen en_US en_US.UTF-8 >/dev/null
update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
add-apt-repository -y universe >/dev/null

# ROS 2 apt source (signed key + sources list; no GitHub release download needed)
CODENAME=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
curl -fsSL --retry 3 https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu ${CODENAME} main" \
  > /etc/apt/sources.list.d/ros2.list
apt-get update -qq

BASE=ros-jazzy-ros-base
[[ "${1:-}" == "--desktop" ]] && BASE=ros-jazzy-desktop
apt-get install -y -qq "$BASE" ros-dev-tools \
  ros-jazzy-robot-localization ros-jazzy-nav2-msgs ros-jazzy-vision-msgs ros-jazzy-cv-bridge \
  ros-jazzy-diagnostic-msgs ros-jazzy-tf2-ros ros-jazzy-launch-testing-ament-cmake \
  python3-pip python3-venv python3-opencv python3-pytest rsync libosmesa6 libgl1 libegl1

# MuJoCo for the simulation bridge (pip, outside the ROS apt packages)
pip3 install --break-system-packages -q "mujoco==3.16.0"

# System 1 (perception_node): CPU torch + ultralytics; System 2 (brain_node): pydantic.
# - typing_extensions is Debian-owned and blocks pip upgrades unless reinstalled first.
# - numpy stays < 2 so the apt-built ROS Python packages keep working.
# - torch from the CPU index (the default index pulls a ~2.5 GB CUDA build; the Pi 5 has no GPU).
pip3 install --break-system-packages -q --ignore-installed typing_extensions
pip3 install --break-system-packages -q "numpy<2" torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install --break-system-packages -q "numpy<2" "ultralytics==8.3.*" pydantic
python3 -c "import torch, ultralytics, pydantic, mujoco; print('python deps OK')"

echo "ROS 2 Jazzy installed: $(ls /opt/ros)"
