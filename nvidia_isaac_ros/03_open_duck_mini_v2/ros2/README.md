ROS 2: `python scripts/run_tricks.py --ros2` publishes `/joint_states` and `/tf`.
Source your ROS 2 distro (Humble/Jazzy) in the SAME shell before launching Isaac Sim, set a matching ROS_DOMAIN_ID,
and check with `ros2 topic list`. See IsaacSim/skills/isaac-sim-ros2-bridge. `/joint_command` subscriber and
robot_state_publisher from assets/urdf/robot.urdf are the natural next additions.
