#!/usr/bin/env bash
# Step-2 acceptance: MuJoCo orchard + safety_node, drive through the safety gate, then e-stop.
set -o pipefail
source /opt/ros/jazzy/setup.bash
source "${ORCHARD_WS:-$HOME/orchard_ws}/install/setup.bash"
export ORCHARD_REPO="${ORCHARD_REPO:-/mnt/c/Users/HP/projects/physical-ai-robotics-venture}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
LOG=/tmp/sim_safety_launch.log
ros2 launch orchard_sim sim_safety.launch.py sim_config:="$ORCHARD_REPO/configs/sim_5tree_demo.json" > "$LOG" 2>&1 &
LAUNCH=$!
sleep 15
ros2 run orchard_sim drive_check --ros-args -p speed:=0.4 -p drive_s:=5.0
RC=$?
echo "--- topics ---"; ros2 topic list | grep -E "odom|imu|cmd_vel|safety|pump|arm|camera" | head -20
kill -INT $LAUNCH; sleep 3; kill -9 $LAUNCH 2>/dev/null
echo "--- launch log (tail) ---"; tail -n 12 "$LOG"
exit $RC
