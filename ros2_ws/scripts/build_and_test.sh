#!/usr/bin/env bash
# Build the orchard ROS 2 workspace and run its tests (WSL2 or Raspberry Pi 5).
# Builds in a Linux-native copy (fast, no Windows file-permission issues).
set -eo pipefail
SRC="${ORCHARD_ROS_SRC:-$(cd "$(dirname "$0")/.." && pwd)}"
WS="${ORCHARD_WS:-$HOME/orchard_ws}"
export ORCHARD_REPO="${ORCHARD_REPO:-$(cd "$SRC/.." && pwd)}"
source /opt/ros/jazzy/setup.bash
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
mkdir -p "$WS"
rsync -a --delete --exclude build --exclude install --exclude log "$SRC/src/" "$WS/src/"
cd "$WS"
colcon build --symlink-install --event-handlers console_cohesion+ 2>&1 | tail -20
source install/setup.bash
colcon test --event-handlers console_direct+ --pytest-args -q 2>&1 | grep -E "passed|failed|error|Summary" | tail -10
colcon test-result --verbose | tail -15
