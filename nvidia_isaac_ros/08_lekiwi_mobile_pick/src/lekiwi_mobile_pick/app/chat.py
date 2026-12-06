"""Interactive chat front end for the fetch & inventory app (logic only, CPU-testable; no Isaac imports).

scripts/chat_sim.py owns the stdin/FIFO reader threads and the sim main loop; this module decides what a typed line means
and drives FetchApp. Instructions are NOT interpreted here: they go to app.submit(), i.e. the existing rule-based
parser (app/parser.py; a small command grammar over 02's object aliases and room.yaml places, no free-text language
understanding). With executor policy "vla" the same parsed task runs with 07's policy server for the arm pick.

Commands: <instruction> | reset | stop | estop | status | help | quit
  stop   cancel the running task + queue (no e-stop latch); safe to call from a reader thread via interrupt()
  estop  latch the robot e-stop (needs 'reset' before new tasks)
  reset  cancel, clear e-stop, put the robot back at the home pose (odometry + sim root). Objects on the table are
         NOT respawned (the sim backend has no object reset yet).
"""
import dataclasses

QUIT = ("quit", "exit", "q")

HELP = ("instruction (e.g. 'bring me the lemon from the kitchen table', 'check shelf A', 'go to shelf B') | "
        "reset | stop | estop | status | help | quit")


@dataclasses.dataclass
class Command:
    kind: str          # empty | quit | help | stop | estop | reset | status | instruction
    arg: str = ""


def classify(line):
    text = (line or "").strip()
    low = text.lower()
    if not low:
        return Command("empty")
    if low in QUIT:
        return Command("quit")
    if low in ("help", "?"):
        return Command("help")
    if low in ("stop", "cancel", "abort"):
        return Command("stop")
    if low in ("estop", "e-stop", "emergency"):
        return Command("estop")
    if low in ("reset", "home reset"):
        return Command("reset")
    if low == "status":
        return Command("status")
    return Command("instruction", text)


class ChatSession:
    """Maps lines to FetchApp calls. dispatch() runs on the main (sim) thread; interrupt() may run on any thread."""

    def __init__(self, app, say=print):
        self.app, self.say = app, say
        self.quit = False

    def interrupt(self, line):
        """Reader-thread hook: act at once on stop/estop (the main thread is busy inside run_task). True if handled."""
        c = classify(line)
        if c.kind == "stop":
            self.app.cancel()
        elif c.kind == "estop":
            self.app.estop("chat")
        else:
            return False
        return True

    def dispatch(self, line):
        c = classify(line)
        if c.kind == "empty":
            return c
        if c.kind == "quit":
            self.quit = True
        elif c.kind == "help":
            self.say(HELP)
        elif c.kind == "stop":
            self.app.cancel()
            self.say("stopped")
        elif c.kind == "estop":
            self.app.estop("chat")
            self.say("e-stop latched; 'reset' to clear")
        elif c.kind == "reset":
            self.app.cancel()
            if self.app.robot.estopped:
                self.app.reset_estop()
            self.app.robot.set_pose(self.app.room.home.pose)
            self.app.executor.docked_at = None
            self.say("reset: queue cleared, e-stop cleared, robot put back at home (objects not respawned)")
        elif c.kind == "status":
            s = self.app.status()
            cur = s["current"]
            self.say(f"pose {s['pose']} holding={s['holding']} estopped={s['estopped']} "
                     f"current={cur and (cur.get('kind'), cur.get('object'), cur.get('place'), cur.get('phase'))} "
                     f"queued={len(s['queue'])}")
        else:
            p = self.app.submit(c.arg)
            if p["clarification"]:
                self.say(p["clarification"])
            else:
                self.say("queued: " + "; ".join(f"{t['kind']} {t['object'] or ''} @ {t['place']}".replace("  ", " ")
                                               for t in p["tasks"]))
        return c
