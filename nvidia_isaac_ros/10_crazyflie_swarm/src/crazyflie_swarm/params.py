"""Crazyflie 2.1 physical parameters (SI units).

Sources
- mass, inertia: MuJoCo Menagerie bitcraze_crazyflie_2/cf2.xml (whoenig, MIT), which takes them from
  J. Foerster, "System Identification of the Crazyflie 2.0 Nano Quadrocopter", ETH Zurich BSc thesis, 2015
  (m = 0.027 kg with battery, Ixx = Iyy = 2.3951e-5, Izz = 3.2347e-5 kg m^2).
- geometry: Bitcraze datasheet, 92 mm motor-to-motor diagonal -> 46 mm from centre to each motor.
- thrust / torque coefficients: Foerster 2015 (kf ~ 3.16e-10 N/rpm^2, km ~ 7.94e-12 N m/rpm^2, the values
  gym-pybullet-drones' cf2x.urdf also uses) -> yaw torque / thrust ratio kappa = km / kf ~ 0.0251 m.
- max thrust: thrust-to-weight ~2.25 (gym-pybullet-drones cf2x) -> ~0.149 N per motor, ~0.60 N total.
  Menagerie's body_thrust actuator caps total thrust at 0.35 N (thrust/weight 1.32), deliberately conservative;
  we use the motor-level value and note the difference.
"""
import numpy as np

G = 9.81
MASS = 0.027
INERTIA = np.diag([2.3951e-5, 2.3951e-5, 3.2347e-5])
ARM = 0.046                       # centre -> motor [m]
ARM_XY = ARM / np.sqrt(2.0)       # moment arm about x / y for the X layout [m]
KF_RPM = 3.16e-10                 # N / rpm^2
KM_RPM = 7.94e-12                 # N m / rpm^2
KAPPA = KM_RPM / KF_RPM           # yaw torque per newton of thrust [m]
THRUST_TO_WEIGHT = 2.25
MOTOR_MAX = THRUST_TO_WEIGHT * MASS * G / 4.0   # [N] per motor
MOTOR_MIN = 0.0
HOVER_THRUST = MASS * G           # total [N]
MENAGERIE_MAX_THRUST = 0.35       # cf2.xml ctrlrange of body_thrust [N]

# Motor layout (Crazyflie firmware numbering, body frame x forward, y left, z up, viewed from above):
#   M1 front-right (+x,-y), M2 back-right (-x,-y), M3 back-left (-x,+y), M4 front-left (+x,+y)
MOTOR_POS = ARM_XY * np.array([[1, -1, 0], [-1, -1, 0], [-1, 1, 0], [1, 1, 0]], dtype=float)
# Reaction yaw torque sign per motor (+1 => positive z torque per newton). M1/M3 spin CCW seen from above,
# producing a clockwise (negative) reaction; M2/M4 spin CW -> positive. Bitcraze: M1 & M3 CCW, M2 & M4 CW.
YAW_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])
