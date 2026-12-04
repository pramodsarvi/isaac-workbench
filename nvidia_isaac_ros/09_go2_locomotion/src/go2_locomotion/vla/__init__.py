"""Language-commanded VLA layer on top of the RL walking policy (SmolVLA -> (vx, vy, wz) -> safety governor -> policy).
Everything here except `isaac_env.py` and `policy_server.py` is pure numpy (+PIL): CPU-testable, no Isaac / torch / lerobot."""
