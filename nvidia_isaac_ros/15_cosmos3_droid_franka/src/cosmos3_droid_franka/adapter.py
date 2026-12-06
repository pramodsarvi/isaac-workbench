"""Cosmos3-Nano-Policy-DROID as an action-chunk backend. `predict(images, state, task) -> float[CHUNK, 8]` is the only model
dependency (real: cosmos_backend.py, unwritten; tests: a scripted stand-in). The adapter validates the shape and passes the
chunk through contract.clip_chunk, so a bad output can never command a jump or leave the joint limits."""
import numpy as np

from cosmos3_droid_franka import contract as C


class CosmosAdapter:
    def __init__(self, predict, safe_speed=C.SAFE_SPEED):
        self.predict, self.safe_speed, self.calls = predict, safe_speed, 0

    def reset(self):
        self.calls = 0

    def act(self, images, state, task):
        missing = [c for c in C.CAMERAS if c not in images]
        assert not missing, f"missing cameras {missing}"
        raw = np.asarray(self.predict(images, np.asarray(state, np.float32), task), np.float64)
        assert raw.ndim == 2 and raw.shape[1] == C.ACTION_DIM and len(raw) >= 1, f"model returned {raw.shape}, want (N, {C.ACTION_DIM})"
        self.calls += 1
        return C.clip_chunk(raw, state, self.safe_speed)
