"""Shared ROS 2 bridge for the workbench robots (Isaac Sim 6.1, isaacsim.ros2.bridge).
Builds one OmniGraph per interface so that a node-name mismatch in one does not take the others down.

    import isaac_ros2
    status = isaac_ros2.build_all("/World/robot/trunk_base", imu_prim="/World/robot/trunk_base/imu")
    ... each step: cmd = isaac_ros2.read_cmd_vel(); q = isaac_ros2.read_joint_command()

Topics: /clock, /joint_states, /tf, /odom (+ odom->base tf), /imu, in: /joint_command (sensor_msgs/JointState),
/cmd_vel (geometry_msgs/Twist). Node type names checked against the Isaac Sim 6.1 source (isaacsim.ros2.nodes graph_api.py,
tests, OgnIsaacReadIMU.ogn); not yet run on a GPU box."""
import omni.graph.core as og

K = og.Controller.Keys
TICK = ("tick", "omni.graph.action.OnPlaybackTick")
TIME = ("time", "isaacsim.core.nodes.IsaacReadSimulationTime")


def _graph(path, nodes, connect, values):
    og.Controller.edit({"graph_path": path, "evaluator_name": "execution"},
                       {K.CREATE_NODES: nodes, K.CONNECT: connect, K.SET_VALUES: values})


def clock(path="/ROS2/Clock"):
    _graph(path, [TICK, TIME, ("pub", "isaacsim.ros2.bridge.ROS2PublishClock")],
           [("tick.outputs:tick", "pub.inputs:execIn"), ("time.outputs:simulationTime", "pub.inputs:timeStamp")], [])


def joint_states(robot, path="/ROS2/JointStates"):
    _graph(path, [TICK, TIME, ("pub", "isaacsim.ros2.bridge.ROS2PublishJointState")],
           [("tick.outputs:tick", "pub.inputs:execIn"), ("time.outputs:simulationTime", "pub.inputs:timeStamp")],
           [("pub.inputs:topicName", "joint_states"), ("pub.inputs:targetPrim", robot)])


def tf(robot, path="/ROS2/TF"):
    _graph(path, [TICK, TIME, ("pub", "isaacsim.ros2.bridge.ROS2PublishTransformTree")],
           [("tick.outputs:tick", "pub.inputs:execIn"), ("time.outputs:simulationTime", "pub.inputs:timeStamp")],
           [("pub.inputs:parentPrim", robot), ("pub.inputs:targetPrims", [robot])])


def odom(base, path="/ROS2/Odom"):
    _graph(path, [TICK, TIME, ("odo", "isaacsim.core.nodes.IsaacComputeOdometry"),
                  ("pub", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                  ("tfpub", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree")],
           [("tick.outputs:tick", "odo.inputs:execIn"), ("odo.outputs:execOut", "pub.inputs:execIn"),
            ("odo.outputs:execOut", "tfpub.inputs:execIn"),
            ("time.outputs:simulationTime", "pub.inputs:timeStamp"), ("time.outputs:simulationTime", "tfpub.inputs:timeStamp"),
            ("odo.outputs:position", "pub.inputs:position"), ("odo.outputs:orientation", "pub.inputs:orientation"),
            ("odo.outputs:linearVelocity", "pub.inputs:linearVelocity"),
            ("odo.outputs:angularVelocity", "pub.inputs:angularVelocity"),
            ("odo.outputs:position", "tfpub.inputs:translation"), ("odo.outputs:orientation", "tfpub.inputs:rotation")],
           [("odo.inputs:chassisPrim", base), ("pub.inputs:topicName", "odom"),
            ("pub.inputs:odomFrameId", "odom"), ("pub.inputs:chassisFrameId", "base_link"),
            ("tfpub.inputs:parentFrameId", "odom"), ("tfpub.inputs:childFrameId", "base_link")])


def imu(imu_prim, path="/ROS2/IMU"):
    """imu_prim must be an Isaac IMU sensor prim (create it with make_imu_sensor first)."""
    _graph(path, [TICK, TIME, ("read", "isaacsim.sensors.physics.IsaacReadIMU"),
                  ("pub", "isaacsim.ros2.bridge.ROS2PublishImu")],
           [("tick.outputs:tick", "read.inputs:execIn"), ("read.outputs:execOut", "pub.inputs:execIn"),
            ("time.outputs:simulationTime", "pub.inputs:timeStamp"),
            ("read.outputs:angVel", "pub.inputs:angularVelocity"), ("read.outputs:linAcc", "pub.inputs:linearAcceleration"),
            ("read.outputs:orientation", "pub.inputs:orientation")],
           [("read.inputs:imuPrim", imu_prim), ("read.inputs:readGravity", True),
            ("pub.inputs:topicName", "imu"), ("pub.inputs:frameId", "imu_link")])


def make_imu_sensor(parent_body, name="imu_sensor"):
    """Create an Isaac IMU sensor prim under a rigid body; returns its path. 6.x: isaacsim.sensors.experimental.physics.IMU
    (as in isaacsim.sensors.physics.examples/imu_sensor.py); IsaacReadIMU lives in isaacsim.sensors.physics.nodes."""
    from isaacsim.core.utils.extensions import enable_extension
    for e in ("isaacsim.sensors.experimental.physics", "isaacsim.sensors.physics.nodes"):
        enable_extension(e)
    path = f"{parent_body}/{name}"
    from isaacsim.sensors.experimental.physics import IMU
    IMU.create(path, translations=[[0.0, 0.0, 0.0]], orientations=[[1.0, 0.0, 0.0, 0.0]])
    return path


def joint_command(path="/ROS2/JointCommand"):
    _graph(path, [TICK, ("sub", "isaacsim.ros2.bridge.ROS2SubscribeJointState")],
           [("tick.outputs:tick", "sub.inputs:execIn")], [("sub.inputs:topicName", "joint_command")])


def cmd_vel(path="/ROS2/CmdVel"):
    _graph(path, [TICK, ("sub", "isaacsim.ros2.bridge.ROS2SubscribeTwist")],
           [("tick.outputs:tick", "sub.inputs:execIn")], [("sub.inputs:topicName", "cmd_vel")])


def read_cmd_vel(path="/ROS2/CmdVel"):
    g = lambda a: og.Controller.attribute(f"{path}/sub.outputs:{a}").get()
    lin, ang = g("linearVelocity"), g("angularVelocity")
    return float(lin[0]), float(lin[1]), float(ang[2])


def read_joint_command(path="/ROS2/JointCommand"):
    """-> dict name->position for the last /joint_command message (empty if none yet)."""
    g = lambda a: og.Controller.attribute(f"{path}/sub.outputs:{a}").get()
    names, pos = g("jointNames"), g("positionCommand")
    return {str(n): float(p) for n, p in zip(names or [], pos or [])}


def build_all(robot, base=None, imu_body=None, want=("clock", "joint_states", "tf", "odom", "imu", "joint_command", "cmd_vel")):
    """Enable the bridge and build every interface independently. Returns {name: "ok" | error}."""
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    status = {}
    steps = {"clock": lambda: clock(), "joint_states": lambda: joint_states(robot), "tf": lambda: tf(robot),
             "odom": lambda: odom(base or robot), "joint_command": lambda: joint_command(), "cmd_vel": lambda: cmd_vel(),
             "imu": lambda: imu(make_imu_sensor(imu_body or base or robot))}
    for name in want:
        try: steps[name](); status[name] = "ok"
        except Exception as ex: status[name] = f"{type(ex).__name__}: {ex}"
    print("ROS 2 interfaces:", {k: ("ok" if v == "ok" else "FAILED") for k, v in status.items()}, flush=True)
    for k, v in status.items():
        if v != "ok": print(f"  {k}: {v}", flush=True)
    return status
