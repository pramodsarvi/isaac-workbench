"""Microduck facts used by every script (no simulator imports).
Source: pollen-robotics/microduck_rl (pinned below). MJCF = Apache-2.0, meshes = CC BY-NC-SA 4.0 (never committed here)."""
UPSTREAM = "https://github.com/pollen-robotics/microduck_rl.git"
COMMIT = "e3b30dda70177647781a87e5b37ee48e658cc756"      # 2026-12-02; bump deliberately, then re-run check_model.py
MJCF_SUBDIR = "src/mjlab_microduck/robot/microduck"
WALK_XML = "robot_walk.xml"                                 # upstream's velocity-task model (feet are the only ground contacts)

LEG = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
       "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
HEAD = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
ACTUATED = LEG + HEAD                                       # 14 XL330 servos; passive_* joints (jaw linkage) are unactuated
FEET = ("left_foot", "right_foot")                          # MJCF sites on ankle_left / ankle_right
FOOT_BODIES = ("ankle_left", "ankle_right")
IMU_SITE, IMU_BODY = "imu", "trunk_base"

# upstream HOME_FRAME ("STAND2": CoM over the ankle axis), radians
HOME = {"left_hip_yaw": 0.0, "right_hip_yaw": 0.0,
        "left_hip_roll": -0.0873, "right_hip_roll": 0.0873,
        "left_hip_pitch": -0.4579, "right_hip_pitch": 0.4579,
        "left_knee": -0.0049, "right_knee": 0.0049,
        "left_ankle": 0.4530, "right_ankle": -0.4530,
        "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0}

# Servo gains. Upstream trains with the BAM XL330 model (firmware kp 200, 6.5-8.2 V). Converted to a linear PD:
#   kp = 200 * (4096/2pi)/(256*885) * vin * kt/R  ~ 0.55 N*m/rad at 7.4 V  (= the MJCF "chosen_actuator" kp; checked 2026-12-02)
#   kd = friction_viscous + kt^2/R               ~ 0.053-0.055 N*m*s/rad (back-EMF; MuJoCo puts it on the joint, PhysX on the drive)
#   max torque: plastic-gear XL330 vin*kt/R ~ 0.96 N*m; metal-gear XL330-M288-T limited by 1 A supply current ~ 0.35 N*m
# REAL gains cannot hold the stand open-loop (MuJoCo: falls in ~0.8 s; balance comes from the policy). DEMO gains are stiffer
# so the import/stand check and ROS 2 demo can stand without a policy. Never train with DEMO gains.
METAL_GEAR = ("left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee", "neck_pitch")
REAL = dict(kp=0.55, kd=0.054, armature=0.0018, friction=0.0048,
            max_torque={j: (0.35 if j in METAL_GEAR else 0.96) for j in LEG + HEAD})
DEMO = dict(REAL, kp=2.0, kd=0.08, max_torque={j: 0.96 for j in LEG + HEAD})
GAINS = {"real": REAL, "demo": DEMO}
CONTROL_DELAY_STEPS = (3, 6)    # upstream actuator lag range (physics steps); use for DR when training
SPAWN_Z = 0.12                  # upstream trunk_base pos

# Foot contact points relative to their ankle bodies (MJCF sites left_foot/right_foot @ e3b30dd). Kept as constants so
# the Isaac training env needs only the imported USD; tests/test_velocity_task.py re-checks them against the MJCF.
FOOT_SITE_OFFSET = {"ankle_left": (0.0, -0.0238, -0.0141), "ankle_right": (0.0, -0.0238, -0.0141)}
