#!/usr/bin/env bash
# Stage 0 check on the GPU box: what the Isaac ROS side needs. Prints OK/MISSING per item; exit 1 if anything required fails.
#   tools/preflight_host.sh
fail=0
ok()  { printf '  OK       %s\n' "$*"; }
bad() { printf '  MISSING  %s\n' "$*"; fail=1; }
opt() { printf '  optional %s\n' "$*"; }
echo "GPU";      if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'; else bad "nvidia-smi"; fi
echo "ROS 2";    if [ -n "$ROS_DISTRO" ]; then ok "ROS_DISTRO=$ROS_DISTRO"; else
                   d=$(ls /opt/ros 2>/dev/null | tr '\n' ' '); [ -n "$d" ] && opt "not sourced; /opt/ros has: $d (source /opt/ros/<distro>/setup.bash)" || opt "no system ROS 2 (Isaac Sim bundles its own rclpy; Isaac ROS runs in its container)"; fi
echo "Docker";   command -v docker >/dev/null && ok "$(docker --version)" || bad "docker (Isaac ROS dev container)"
                 docker info 2>/dev/null | grep -qi nvidia && ok "nvidia container runtime" || bad "nvidia container runtime (nvidia-container-toolkit)"
echo "Isaac ROS"; ws=${ISAAC_ROS_WS:-$HOME/workspaces/isaac_ros-dev}
                 [ -d "$ws" ] && ok "workspace $ws" || opt "ISAAC_ROS_WS not found ($ws); see README 'Isaac ROS setup'"
                 for p in isaac_ros_cuvslam nvblox_ros isaac_ros_ess; do
                   if command -v ros2 >/dev/null && ros2 pkg prefix $p >/dev/null 2>&1; then ok "$p"; else opt "$p (not on this shell; may be inside the container)"; fi; done
echo "Isaac Sim bridge distro"   # isaacsim.ros2.core ros2_common.py: Ubuntu 22 -> humble, 24 -> jazzy (internal libs)
                 u=$(. /etc/os-release 2>/dev/null; echo "$VERSION_ID"); case "$u" in
                   22.*) opt "Ubuntu $u -> bridge uses humble; Isaac ROS 5.x containers are jazzy: check topics cross over (ros2 topic hz)";;
                   24.*) ok "Ubuntu $u -> bridge uses jazzy";; *) bad "Ubuntu '$u' not supported by the bridge (22.04/24.04)";; esac
echo "Bridge";   echo "  ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-unset (bridge defaults to rmw_fastrtps_cpp)}"
                 echo "  must match the Isaac ROS container; run it with --net host --ipc host"
exit $fail
