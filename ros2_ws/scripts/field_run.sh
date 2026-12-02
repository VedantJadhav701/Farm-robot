#!/usr/bin/env bash
# Step-4 acceptance: the whole mission through ROS 2 (sim + safety + perception + brain + memory
# + arm + mission), scored against the generated world.
#   bash field_run.sh [sim_config] [min_dosed] [summary_name]
set -o pipefail
source /opt/ros/jazzy/setup.bash
source "${ORCHARD_WS:-$HOME/orchard_ws}/install/setup.bash"
export ORCHARD_REPO="${ORCHARD_REPO:-/mnt/c/Users/HP/projects/physical-ai-robotics-venture}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
CFG="${1:-$ORCHARD_REPO/configs/sim_100tree_phase3.json}"
MIN_DOSED="${2:-80}"
NAME="${3:-field_100tree}"
RUN=/tmp/orchard_field; rm -rf "$RUN"; mkdir -p "$RUN"
OLLAMA_URL="${OLLAMA_URL:-}"
if [ -z "$OLLAMA_URL" ]; then
  for h in localhost "$(ip route | awk '/default/{print $3}')"; do
    if curl -s -m 3 "http://$h:11434/api/tags" | grep -q pomegranate-dslm; then OLLAMA_URL="http://$h:11434/api/generate"; break; fi
  done
fi
[ -z "$OLLAMA_URL" ] && { echo "pomegranate DSLM not reachable via Ollama"; exit 1; }
echo "config $CFG  min_dosed $MIN_DOSED  ollama $OLLAMA_URL"
ros2 launch orchard_sim field.launch.py sim_config:="$CFG" ollama_url:="$OLLAMA_URL" \
  memory_db_path:="$RUN/crop_memory.db" log_path:="$RUN/mission_log.jsonl" > "$RUN/launch.log" 2>&1 &
LAUNCH=$!
ros2 run orchard_sim field_check --ros-args -p sim_config:="$CFG" -p min_dosed:="$MIN_DOSED" \
  -p memory_db_path:="$RUN/crop_memory.db" -p log_path:="$RUN/mission_log.jsonl" \
  -p summary_path:="$ORCHARD_REPO/docs/results/ros2/${NAME}_summary.json"
RC=$?
kill -INT $LAUNCH; sleep 3; kill -9 $LAUNCH 2>/dev/null; pkill -f "lib/orchard_" 2>/dev/null
cp "$RUN/mission_log.jsonl" "$ORCHARD_REPO/output/ros2/${NAME}_mission_log.jsonl" 2>/dev/null
cp "$RUN/launch.log" "$ORCHARD_REPO/output/ros2/${NAME}_launch.log" 2>/dev/null
exit $RC
