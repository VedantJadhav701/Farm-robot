#!/usr/bin/env bash
# Step-3 acceptance: sim + safety + perception_node (System 1) + brain_node (System 2 DSLM).
# Drives row 1, collects tree evidence, asks the DSLM about every tree, scores the result.
set -o pipefail
source /opt/ros/jazzy/setup.bash
source "${ORCHARD_WS:-$HOME/orchard_ws}/install/setup.bash"
export ORCHARD_REPO="${ORCHARD_REPO:-/mnt/c/Users/HP/projects/physical-ai-robotics-venture}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
CFG="${1:-$ORCHARD_REPO/configs/sim_5tree_demo.json}"
# Ollama: local (Pi 5) or the Windows host as seen from WSL2
OLLAMA_URL="${OLLAMA_URL:-}"
if [ -z "$OLLAMA_URL" ]; then
  for h in localhost "$(ip route | awk '/default/{print $3}')"; do
    if curl -s -m 3 "http://$h:11434/api/tags" | grep -q pomegranate-dslm; then OLLAMA_URL="http://$h:11434/api/generate"; break; fi
  done
fi
[ -z "$OLLAMA_URL" ] && { echo "pomegranate DSLM not reachable via Ollama"; exit 1; }
echo "Ollama: $OLLAMA_URL"
LOG=/tmp/step3_launch.log
ros2 launch orchard_sim step3.launch.py sim_config:="$CFG" ollama_url:="$OLLAMA_URL" > "$LOG" 2>&1 &
LAUNCH=$!
sleep 25
ros2 run orchard_sim step3_check --ros-args -p sim_config:="$CFG" -p speed:=0.3 \
  -p summary_path:="$ORCHARD_REPO/docs/results/ros2/step3_summary.json"
RC=$?
kill -INT $LAUNCH; sleep 3; kill -9 $LAUNCH 2>/dev/null; pkill -f "lib/orchard_" 2>/dev/null
echo "--- launch log (perception / brain lines) ---"; grep -E "perception_node|brain_node|ERROR|Traceback" "$LOG" | tail -n 25
exit $RC
