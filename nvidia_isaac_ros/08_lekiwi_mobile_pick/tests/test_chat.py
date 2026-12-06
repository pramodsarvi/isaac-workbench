"""Chat front end: command classification and dispatch onto FetchApp (mock backend, no Isaac)."""
import pytest

from lekiwi_mobile_pick.app.chat import ChatSession, classify
from lekiwi_mobile_pick.app.executor import Executor
from lekiwi_mobile_pick.app.runlog import RunLog
from lekiwi_mobile_pick.app.service import FetchApp


@pytest.mark.parametrize("line,kind", [
    ("", "empty"), ("   ", "empty"), ("quit", "quit"), ("Exit", "quit"), ("help", "help"), ("?", "help"),
    ("stop", "stop"), ("CANCEL", "stop"), ("estop", "estop"), ("reset", "reset"), ("status", "status"),
    ("check shelf A", "instruction"), ("stop the lemon", "instruction"),
])
def test_classify(line, kind):
    assert classify(line).kind == kind


@pytest.fixture
def chat(mock_robot, room, catalog, app_cfg, tmp_path):
    ex = Executor(mock_robot, room, catalog, dict(app_cfg["executor"], pace=False), log=RunLog("mock"),
                  mount=None)
    app = FetchApp(mock_robot, room, catalog, ex, RunLog("mock"), threaded=False)
    said = []
    return ChatSession(app, say=said.append), said, app


def test_instruction_queues(chat):
    s, said, app = chat
    s.dispatch("go to shelf B")
    assert said[-1].startswith("queued: goto")
    assert len(app.pending) == 1


def test_unknown_object_clarifies_without_queue(chat):
    s, said, app = chat
    s.dispatch("bring me the stapler")
    assert "stapler" in said[-1] and not app.pending


def test_stop_drops_queue_without_latching(chat):
    s, said, app = chat
    s.dispatch("check shelf A")
    s.dispatch("go home")
    assert s.interrupt("stop") is True
    assert not app.pending and not app.robot.estopped
    assert s.interrupt("go home") is False


def test_estop_then_reset(chat):
    s, said, app = chat
    s.dispatch("estop")
    assert app.robot.estopped
    s.dispatch("go home")
    assert "E-stop" in said[-1] and not app.pending
    s.dispatch("reset")
    assert not app.robot.estopped
    s.dispatch("go home")
    assert app.pending


def test_reset_puts_robot_home(chat, room):
    s, said, app = chat
    app.robot.set_pose([1.0, 1.0, 0.5])
    s.dispatch("reset")
    assert abs(app.robot.get_pose()[0] - room.home.pose[0]) < 1e-6


def test_quit_and_status(chat):
    s, said, app = chat
    s.dispatch("status")
    assert said[-1].startswith("pose")
    s.dispatch("quit")
    assert s.quit


def test_run_queued_instruction_end_to_end(chat):
    s, said, app = chat
    s.dispatch("go to shelf B")
    r = app.process_next()
    assert r["outcome"] == "success"
