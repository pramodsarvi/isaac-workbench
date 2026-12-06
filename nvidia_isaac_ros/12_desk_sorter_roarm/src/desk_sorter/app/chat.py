"""Interactive text chat for the desk sorter: parse a typed line, dispatch it to SorterApp, report progress.

No Isaac, no hardware: works with any SorterApp (mock backend in the tests). The entry point is
`scripts/chat_sim.py` (stdin + logs/chat.fifo feed `LineQueue`; the loop calls `ChatSession.handle` and `pump`).
Commands: any instruction | reset | stop | help | quit. Everything else goes to SorterApp.submit (the same planner as
the web UI, so clarifications, kits and the e-stop latch behave identically).
"""
import os
import queue
import sys
import threading

HELP = ("instruction (e.g. 'put the lemon in bin 2') | status | reset (new scene, queue cleared) | "
        "stop (clear queue, no e-stop) | estop / unlatch (e-stop on / off) | help | quit")
COMMANDS = {"quit": "quit", "exit": "quit", "q": "quit", "help": "help", "?": "help", "stop": "stop", "reset": "reset",
            "status": "status", "estop": "estop", "unlatch": "unlatch", "reset estop": "unlatch"}


def parse_line(line):
    """-> (kind, text): kind in quit|help|stop|reset|status|estop|unlatch|empty|instruction."""
    s = (line or "").strip()
    if not s:
        return "empty", ""
    k = COMMANDS.get(s.lower().rstrip(".!"))
    return (k, "") if k else ("instruction", s)


class LineQueue:
    """Lines from stdin and a FIFO (echo "pick the lemon" > logs/chat.fifo) in one thread-safe queue."""

    def __init__(self, fifo_path=None):
        self.q = queue.Queue()
        self.fifo_path = fifo_path

    def start(self, stdin=True):
        if stdin:
            threading.Thread(target=self._stdin, daemon=True).start()
        if self.fifo_path:
            threading.Thread(target=self._fifo, daemon=True).start()
        return self

    def put(self, line):
        self.q.put(line)

    def get_nowait(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def _stdin(self):
        for line in sys.stdin:
            self.q.put(line.strip())

    def _fifo(self):
        os.makedirs(os.path.dirname(self.fifo_path), exist_ok=True)
        if not os.path.exists(self.fifo_path):
            os.mkfifo(self.fifo_path)
        fd = os.open(self.fifo_path, os.O_RDWR)   # read+write keeps the pipe open between writers (no EOF)
        with os.fdopen(fd, "rb", buffering=0) as f:
            buf = b""
            while True:
                chunk = f.read(4096)
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self.q.put(line.decode(errors="replace").strip())


class ChatSession:
    """handle(line) -> False when the user quit. pump() prints new app messages and finished picks.

    reset_fn(): puts the world in a fresh scene (backend specific, supplied by the entry point); may be None."""

    def __init__(self, app, reset_fn=None, say=None):
        self.app, self.reset_fn = app, reset_fn
        self.say = say or (lambda m: print(f"[chat] {m}", flush=True))
        self._msg_t = max([m["t"] for m in app.messages], default=0.0)
        self._last_hist = app.history[0] if app.history else None

    def handle(self, line):
        kind, text = parse_line(line)
        a = self.app
        if kind == "empty":
            return True
        if kind == "quit":
            return False
        if kind == "help":
            self.say(HELP)
        elif kind == "status":
            s = a.status()
            self.say(f"backend={s['backend']} estopped={s['estopped']} busy={s['current'] is not None} "
                     f"queued={len(s['queue'])} on table: {s['visible']}")
        elif kind == "stop":
            a.clear_queue("stop")
            self.say("queue cleared (a pick already running finishes)")
        elif kind == "estop":
            a.estop("chat")
        elif kind == "unlatch":
            a.reset_estop()
        elif kind == "reset":
            self.reset()
        else:
            plan = a.submit(text)
            if plan.get("clarification"):
                self.say(plan["clarification"])
            elif plan.get("tasks"):
                self.say("running: " + ", ".join(f"{t['object']} -> bin {t['bin']}" for t in plan["tasks"]))
        self.pump()
        return True

    def reset(self):
        a = self.app
        if a.current is not None:
            self.say("busy: 'stop' and wait for the arm first")
            return
        a.clear_queue("reset")
        if self.reset_fn is None:
            self.say("this backend has no scene reset")
            return
        self.reset_fn()
        a.home()
        self.say(f"scene reset. on table: {a.world.visible()}")

    def pump(self):
        """Print app messages and pick results that appeared since the last call (never blocks)."""
        for m in list(self.app.messages):
            if m["t"] > self._msg_t:
                self._msg_t = m["t"]
                self.say(m["text"])
        new = []
        for h in list(self.app.history):               # newest first, capped at 50: stop at the last one printed
            if h is self._last_hist:
                break
            new.append(h)
        if new:
            self._last_hist = new[0]
        for h in reversed(new):
            self.say(f"{h.get('object')}: {h.get('outcome')} {h.get('detail', '')}".rstrip())
