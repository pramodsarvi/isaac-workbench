#!/usr/bin/env bash
# Stage 0 check on the GPU box: what the Isaac ROS side needs. Prints OK/MISSING per item; exit 1 if anything required fails.
#   tools/preflight_host.sh
fail=0
ok()  { printf '  OK       %s\n' "$*"; }
bad() { printf '  MISSING  %s\n' "$*"; fail=1; }
opt() { printf '  optional %s\n' "$*"; }
echo "GPU";      nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  /' || bad "nvidia-smi"
echo "ROS 2";    if [ -n "$ROS_DISTRO" ]; then ok "ROS_DISTRO=$ROS_DISTRO"; else
                   d=$(ls /opt/ros 2>/dev/null | tr '\n' ' '); [ -n "$d" ] && opt "not sourced; /opt/ros has: $d (source /opt/ros/<distro>/setup.bash)" || opt "no system ROS 2 (Isaac Sim bundles its own rclpy; Isaac ROS runs in its container)"; fi
echo "Docker";   command -v docker >/dev/null && ok "$(docker --version)" || bad "docker (Isaac ROS dev container)"
                 docker info 2>/dev/null | grep -qi nvidia && ok "nvidia container runtime" || bad "nvidia container runtime (nvidia-container-toolkit)"
echo "Isaac ROS"; ws=${ISAAC_ROS_WS:-$HOME/workspaces/isaac_ros-dev}
                 [ -d "$ws" ] && ok "workspace $ws" || opt "ISAAC_ROS_WS not found ($ws); see README 'Isaac ROS setup'"
                 for p in isaac_ros_cuvslam nvblox_ros isaac_ros_ess; do
                   if command -v ros2 >/dev/null && ros2 pkg prefix $p >/dev/null 2>&1; then ok "$p"; else opt "$p (not on this shell; may be inside the container)"; fi; done
echo "Bridge";   echo "  ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-default}  (must match between Isaac Sim and the container)"
exit $fail
