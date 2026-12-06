"""Chat loop on the mock backend (CPU): line parsing, dispatch to SorterApp, reset, stop, e-stop, FIFO."""
import os
import time

import numpy as np
import pytest

from desk_sorter.app.chat import ChatSession, LineQueue, parse_line
from desk_sorter.app.executor import Executor
from desk_sorter.app.runlog import RunLog
from desk_sorter.app.service import SorterApp
from desk_sorter.app.tasks import Cell
from desk_sorter.app.world import MockWorld
from desk_sorter.robot import MockRobot, SafeRobot
from roarm import objects as O

CAT, HELD = O.load_catalog()
CELL = Cell.load()
LAYOUT = {"lemon": ((0.20, 0.0), O.yaw_quat(0.0)), "marker": ((0.17, -0.12), O.yaw_quat(0.0))}


@pytest.mark.parametrize("line, kind", [("", "empty"), ("  ", "empty"), ("quit", "quit"), ("Exit", "quit"),
                                        ("help", "help"), ("STOP", "stop"), ("reset", "reset"), ("reset.", "reset"),
                                        ("status", "status"), ("estop", "estop"), ("reset estop", "unlatch"),
                                        ("put the pen in the tray", "instruction"),
                                        ("reset the lemon", "instruction")])
def test_parse_line(line, kind):
    assert parse_line(line)[0] == kind


@pytest.fixture
def chat(tmp_path):
    world = MockWorld(CAT, CELL, LAYOUT)
    robot = SafeRobot(MockRobot(), CELL.safety)
    log = RunLog("test", directory=str(tmp_path))
    ex = Executor(robot, world, CELL, CAT, log=log, pace=False)
    app = SorterApp(robot, world, CELL, CAT, ex, log)
    out = []

    def reset():
        world.pose = MockWorld(CAT, CELL, LAYOUT).pose
        world.held = None

    s = ChatSession(app, reset_fn=reset, say=out.append)
    yield s, app, world, out
    app.close()


def test_instruction_runs_and_reports(chat):
    s, app, world, out = chat
    assert s.handle("put the lemon in bin 2")
    assert app.wait_idle(60)
    s.pump()
    assert world.where("lemon") == 2
    assert any("lemon" in m and "bin 2" in m for m in out)
    assert any(m.startswith("lemon: success") for m in out)


def test_clarification_is_printed_not_queued(chat):
    s, app, world, out = chat
    s.handle("put the stapler in bin 2")
    assert out and not app.pending and world.where("lemon") == "table"


def test_help_status_empty_and_quit(chat):
    s, app, world, out = chat
    assert s.handle("") and s.handle("help") and s.handle("status")
    assert "reset" in out[0] and "backend=" in out[1]
    assert s.handle("quit") is False


def test_reset_restores_scene(chat):
    s, app, world, out = chat
    s.handle("put the lemon in bin 2")
    assert app.wait_idle(60) and world.where("lemon") == 2
    s.handle("reset")
    assert world.where("lemon") == "table" and any("scene reset" in m for m in out)


def test_stop_clears_queue_and_estop_latches(chat):
    s, app, world, out = chat
    s.handle("estop")
    assert app.robot.estopped
    s.handle("put the lemon in bin 1")
    assert any("E-stop" in m for m in out) and not app.pending
    s.handle("unlatch")
    assert not app.robot.estopped
    s.handle("stop")
    assert any("queue cleared" in m for m in out)


def test_line_queue_fifo(tmp_path):
    lq = LineQueue(str(tmp_path / "logs" / "chat.fifo")).start(stdin=False)
    t0 = time.time()
    while not os.path.exists(lq.fifo_path) and time.time() - t0 < 5:
        time.sleep(0.05)
    with open(lq.fifo_path, "w") as f:
        f.write("pick the lemon\nquit\n")
    got = []
    while len(got) < 2 and time.time() - t0 < 5:
        x = lq.get_nowait()
        got.append(x) if x is not None else time.sleep(0.05)
    assert got == ["pick the lemon", "quit"]
