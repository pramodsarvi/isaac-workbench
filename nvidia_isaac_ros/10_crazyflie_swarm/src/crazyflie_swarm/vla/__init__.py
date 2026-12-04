"""Language-commanded VLA layer for the Crazyflie (SmolVLA -> velocity setpoint -> safety governor -> existing cascaded
PID controller). Everything here except `isaac_env.py` and `policy_server.py` is pure numpy (+PIL): CPU-tested, no Isaac /
torch / lerobot / cflib imports."""
