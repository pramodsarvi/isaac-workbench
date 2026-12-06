"""Real backend: client for the Cosmos3-Nano-Policy-DROID server (UNWRITTEN, deliberately).

The server (cosmos-framework: `python -m cosmos_framework.scripts.action_policy_server_robolab --port 8000`) speaks the OpenPI
WebSocket protocol with RoboLab's MsgPack/NumPy transport. The request/response field names and shapes are NOT documented on
the pages we read; they live in RoboLab `policies/cosmos3/client.py`, which has not been read yet. Implement `predict` from that
file (do not guess the schema), including how the 3 cameras are composed (LeRobot docs: wrist on top, two exteriors below).
"""


def make_predict(url="ws://localhost:8000"):
    raise NotImplementedError("read NVlabs/RoboLab policies/cosmos3/client.py and implement the request/response mapping; see HANDOFF.md")
