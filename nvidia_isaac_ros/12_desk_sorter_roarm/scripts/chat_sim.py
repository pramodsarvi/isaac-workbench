"""Give the desk sorter text instructions while it (and the Isaac Sim GUI, with --backend sim) stays open.

  python scripts/chat_sim.py                       mock robot + mock world: no Isaac, no hardware (CPU)
  python scripts/chat_sim.py --backend sim         Isaac Sim (GPU box; use ./run.sh --chat --backend sim to source env.sh)
  python scripts/chat_sim.py --backend serial --port /dev/ttyUSB0 --world camera    real arm (UNVERIFIED)

Type in this terminal, or from any other shell:   echo "put the lemon in bin 2" > logs/chat.fifo
Commands: any instruction | status | reset | stop | estop | unlatch | help | quit
Same as `run_app.py --chat` (all run_app options apply); the web UI stays up on --ui-port.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [os.path.join(HERE, "run_app.py"), "--chat"] + [a for a in sys.argv[1:] if a != "--chat"]
exec(compile(open(sys.argv[0]).read(), sys.argv[0], "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
