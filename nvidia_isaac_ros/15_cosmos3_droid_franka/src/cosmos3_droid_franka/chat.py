"""Interactive text-instruction session for the fake sim (CPU). Pure Python, no Isaac Sim / GPU / model imports.

Commands (stdin or logs/chat.fifo): any instruction | reset | stop | help | quit
`Session.handle(line)` parses one command; `Session.tick()` advances a running task by one policy chunk (the same
rollout.iter_task as run_task: Qwen/Fake planner -> Cosmos/scripted policy -> checker, with retries) and returns False when idle,
so the caller's main loop can keep stepping the sim / rendering while waiting. The VLM planner still validates every request
(unknown colours dropped, steps rebuilt from contract.instruction), so typed text never reaches the policy raw.
"""
import os
import queue
import sys
import threading

from cosmos3_droid_franka import contract as C
from cosmos3_droid_franka import fake_sim as F
from cosmos3_droid_franka.rollout import iter_task

HELP = "instruction (e.g. 'pick up the red cube, then the blue cube') | reset | stop | help | quit"


class Session:
    def __init__(self, act, vlm, seed=C.EVAL_SEED_MIN, reset=lambda: None, say=print, retries=1):
        self.act, self.vlm, self.policy_reset, self.say, self.retries = act, vlm, reset, say, retries
        self.seed, self.task, self.env = seed, None, None
        self._reset_scene()

    def _reset_scene(self):
        self.task = None
        self.env = F.FakeFranka().reset(F.sample_layout(self.seed))
        self.policy_reset()

    @property
    def busy(self):
        return self.task is not None

    def handle(self, line):
        """-> "quit" to end the session, else None."""
        text, low = line.strip(), line.strip().lower()
        if not low:
            return None
        if low in ("quit", "exit", "q"):
            return "quit"
        if low == "help":
            self.say(HELP)
        elif low == "stop":
            if self.task is not None:
                self.task = None
                self.env.release()
                self.policy_reset()
            self.say("stopped")
        elif low == "reset":
            self.seed += 1
            self._reset_scene()
            self.say(f"scene reset (seed {self.seed}), cubes: {', '.join(sorted(self.env.cubes))}")
        elif self.task is not None:
            self.say("busy; 'stop' first")
        else:
            self.say(f"planning: {text!r}")
            self.task = iter_task(self.env, self.act, self.vlm, text, self.policy_reset, self.retries)
        return None

    def tick(self):
        """Advance the running task by one event. -> True if a task was running."""
        if self.task is None:
            return False
        try:
            ev = next(self.task)
        except StopIteration:
            self.task = None
            return True
        k = ev["event"]
        if k == "plan":
            if ev["plan"]:
                self.say("plan: " + " -> ".join(ev["plan"]))
            else:
                self.say("no valid steps in that request (known colours: " + ", ".join(sorted(C.COLOURS)) + ")")
        elif k == "verdict":
            self.say(f"{ev['colour']} (attempt {ev['attempt']}): checker {'yes' if ev['vlm_says_ok'] else 'NO'}, sim says {ev['sim']}")
        elif k == "done":
            self.task = None
            self.say(f"done. delivered: {ev['delivered'] or 'nothing'}; left on table: {ev['remaining']}")
        return True


class Inbox:
    """Stdin reader thread + FIFO reader thread feeding one queue (same pattern as 07_so101_vla/scripts/chat_sim.py)."""

    def __init__(self, fifo_path=None, stdin=None):
        self.q = queue.Queue()
        threading.Thread(target=self._stdin, args=(stdin or sys.stdin,), daemon=True).start()
        if fifo_path:
            threading.Thread(target=self._fifo, args=(fifo_path,), daemon=True).start()

    def _stdin(self, f):
        for line in f:
            self.q.put(line.strip())

    def _fifo(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            os.mkfifo(path)
        with os.fdopen(os.open(path, os.O_RDWR), "rb", buffering=0) as f:   # O_RDWR: no EOF between writers
            buf = b""
            while True:
                buf += f.read(4096)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self.q.put(line.decode(errors="replace").strip())

    def drain(self):
        while True:
            try:
                yield self.q.get_nowait()
            except queue.Empty:
                return
