"""Minimal ROS 2 OmniGraph: publishes /joint_states and /tf for the duck, subscribes /joint_command.
Imported by run_tricks.py --ros2. Needs isaacsim.ros2.bridge (see isaac-sim-ros2-bridge skill)."""
import omni.graph.core as og

def build(robot_prim, graph="/ROS2"):
    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": graph, "evaluator_name": "execution"}, {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("pub", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ("tf", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
        ],
        keys.CONNECT: [("tick.outputs:tick", "pub.inputs:execIn"), ("tick.outputs:tick", "tf.inputs:execIn"),
                       ("time.outputs:simulationTime", "pub.inputs:timeStamp"),
                       ("time.outputs:simulationTime", "tf.inputs:timeStamp")],
        keys.SET_VALUES: [("pub.inputs:topicName", "joint_states"),
                          ("pub.inputs:targetPrim", robot_prim),
                          ("tf.inputs:parentPrim", robot_prim), ("tf.inputs:targetPrims", [robot_prim])],
    })


def build_cmdvel(graph="/ROS2Cmd", topic="cmd_vel"):
    """Subscribe geometry_msgs/Twist on /cmd_vel; read with read_cmdvel() -> (vx, vy, wz)."""
    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": graph, "evaluator_name": "execution"}, {
        keys.CREATE_NODES: [("tick", "omni.graph.action.OnPlaybackTick"),
                            ("sub", "isaacsim.ros2.bridge.ROS2SubscribeTwist")],
        keys.CONNECT: [("tick.outputs:tick", "sub.inputs:execIn")],
        keys.SET_VALUES: [("sub.inputs:topicName", topic)],
    })
    return graph


def read_cmdvel(graph="/ROS2Cmd"):
    g = lambda a: og.Controller.attribute(f"{graph}/sub.outputs:{a}").get()
    lin, ang = g("linearVelocity"), g("angularVelocity")
    return float(lin[0]), float(lin[1]), float(ang[2])
