"""Indoor drone inventory scan app (Phase D). CPU-only for the mock backend.

  python scripts/scan_app.py --plan --n 2                 # print the route plan (time, sorties, warnings), validate
  python scripts/scan_app.py --run --n 3                  # fly a full mock mission headless -> reports/*.json/.md
  python scripts/scan_app.py --web --n 2 --port 8095      # web UI (start, live map, LAND ALL, E-STOP, report)
  python scripts/scan_app.py --run --backend cflib --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702
Options: --config (default config/warehouse.yaml), --camera sim|aideck, --drain 2.0 (mock: battery drains 2x, shows
the low-battery return), --speed (web: mock time factor, default 4x), --land-at T (mock: LAND ALL at t=T s, demo).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from crazyflie_swarm.scan import inventory, warehouse  # noqa: E402
from crazyflie_swarm.scan.planner import Planner, validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=warehouse.DEFAULT_CONFIG)
    ap.add_argument("--n", type=int, default=1)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true"); g.add_argument("--run", action="store_true"); g.add_argument("--web", action="store_true")
    ap.add_argument("--backend", default="mock", choices=["mock", "cflib"])
    ap.add_argument("--uris", nargs="*", default=[])
    ap.add_argument("--positioning", default="lighthouse", choices=["lighthouse", "flow"])
    ap.add_argument("--camera", default=None, help="sim | aideck (overrides the map's camera)")
    ap.add_argument("--drain", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--land-at", type=float, default=None)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = None
    if a.camera:
        import yaml
        with open(a.config) as f:
            cfg = yaml.safe_load(f)
        cfg["camera"] = a.camera
    wh = warehouse.load(cfg or a.config)

    def make_backend(n):
        if a.backend == "mock":
            from crazyflie_swarm.scan.backends import MockSwarm
            return MockSwarm(wh, n, drain=a.drain)
        from crazyflie_swarm.scan.backends import AIDeckStream, CflibSwarm
        if len(a.uris) != n:
            sys.exit(f"--backend cflib needs {n} --uris")
        cams = None
        if os.environ.get("AIDECK_HOSTS"):                    # comma-separated AI-deck IPs, one per drone
            cams = [AIDeckStream(h) for h in os.environ["AIDECK_HOSTS"].split(",")]
        return CflibSwarm(wh, a.uris, a.positioning, camera_sources=cams)

    if a.plan or not (a.run or a.web):
        pl = Planner(wh)
        m = pl.plan(a.n)
        bad = validate(wh, m, pl.grid)
        print(json.dumps(m.summary(), indent=1))
        print("validation:", "OK" if not bad else bad)
        return
    if a.run:
        from crazyflie_swarm.scan.runner import Runner
        pl = Planner(wh)
        m = pl.plan(a.n)
        bad = validate(wh, m, pl.grid)
        if bad:
            sys.exit(f"plan failed validation: {bad[:5]}")
        print(f"plan: {a.n} drone(s), {m.summary()['n_photos']} photos, {m.summary()['n_sorties']} sorties, est {m.est_s:.0f} s")
        b = make_backend(a.n)
        r = Runner(wh, b, m, pl, log=lambda e: e["event"] in ("land_all", "estop", "return_home", "sortie_start",
                                                               "drone_done") and print(e))
        stop = None
        if a.land_at is not None:
            def stop():
                if r.t >= a.land_at and not r.aborted:
                    r.land_all(f"operator (--land-at {a.land_at})")
                return False
        t0 = time.time()
        rep = r.run(realtime=0.0 if a.backend == "mock" else 1.0, stop=stop)
        js, md = inventory.save(rep, a.out or os.path.join(warehouse.PROJECT, "reports"))
        print(f"flown {rep['mission']['flight_s']} s (est {rep['mission']['est_s']} s) in {time.time() - t0:.0f} s wall; "
              f"min separation {rep['mission']['min_separation_m']} m")
        print(inventory.to_markdown(rep))
        print("saved", js, md)
        return
    from crazyflie_swarm.scan.service import ScanApp
    from crazyflie_swarm.scan.web import serve
    app = ScanApp(wh, make_backend, a.backend, out_dir=a.out, realtime=a.speed if a.backend == "mock" else 1.0)
    print(f"web UI on http://127.0.0.1:{a.port}  (backend {a.backend})")
    serve(app, port=a.port)


if __name__ == "__main__":
    main()
