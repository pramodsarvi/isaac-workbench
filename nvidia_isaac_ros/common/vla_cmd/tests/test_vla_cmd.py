"""CPU tests for the shared vla_cmd package (no Isaac, torch or lerobot). Run: python -m pytest common/vla_cmd/tests"""
import json
import os
import sys
import threading
import urllib.error
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from vla_cmd import episode as E, expert as X, http as H, language as L, lerobot_convert as LC, rollout as R  # noqa: E402
from vla_cmd.kinsim import KinSim  # noqa: E402
from vla_cmd.spec import CMD_HZ, IMG, STATE_DIM, RobotSpec  # noqa: E402

DUCK = RobotSpec("duck", 0.25, 0.15, 0.1, 0.8)
NAV = RobotSpec("nav", 0.4, 0.4, 0.0, 1.5, env_layout=("vx", "yaw", 0.065))
MICRO = RobotSpec("micro", 0.4, 0.4, 0.3, 1.0)
SPECS = [DUCK, NAV, MICRO]


# ---- spec
def test_spec_normalise_roundtrip_and_clip():
    for s in SPECS:
        c = s.denormalise([1, 1, 1])
        assert c[0] == s.vx_fwd and c[2] == s.yaw
        assert np.allclose(s.denormalise(s.normalise([0.1, 0.0, 0.2])), s.clip_cmd([0.1, 0.0, 0.2]))
    assert DUCK.clip_cmd([-1, 0, 0])[0] == -0.15           # asymmetric backward limit
    assert np.all(np.abs(DUCK.normalise([9, 9, 9])) <= 1)


def test_spec_denormalise_rejects_nan_and_overrange():
    assert np.all(DUCK.denormalise([np.nan, 5, -5]) == [0, 0.1, -0.8])


def test_navbot_env_layout_has_leg_and_no_vy():
    assert list(NAV.to_env_cmd([0.2, 0.5, 0.3])) == [0.2, 0.3, 0.065]
    assert not NAV.holonomic and DUCK.holonomic
    assert list(DUCK.to_env_cmd([0.1, 0.05, 0.2])) == [0.1, 0.05, 0.2]


# ---- language
def test_parse_roundtrip_train_and_heldout():
    rng = np.random.default_rng(0)
    for split in ("train", "heldout"):
        for kind in L.kinds(True):
            for _ in range(10):
                it = L.sample_intent(rng, True, kind)
                text = L.render(it, split, rng)
                p = L.parse(text)
                assert p is not None and p.kind == kind and p.colour == it.colour, (split, text, p)
                if kind not in ("stop", "go_to"):
                    assert p.speed == it.speed, text


def test_heldout_phrasings_disjoint_from_train():
    train = {v for vs in L.VERBS.values() for v in vs} | {g.format(c="red") for g in L.GOTO}
    held = {v for vs in L.HELD.values() for v in vs} | {g.format(c="red") for g in L.HELD_GOTO}
    assert not train & held


def test_parse_unknown_and_colourless():
    assert L.parse("dance") is None and L.parse("go to the ball") is None


def test_nonholonomic_never_samples_strafe():
    for seed in range(60):
        assert "strafe" not in X.sample_scenario(seed, NAV).intent.kind


# ---- scenario / expert
def test_scenario_deterministic_and_target_visible():
    a, b = X.sample_scenario(5, DUCK, kind="go_to"), X.sample_scenario(5, DUCK, kind="go_to")
    assert a == b
    body = X.world_to_body([0, 0, a.start_yaw], a.balls[a.intent.colour])
    assert abs(np.arctan2(body[1], body[0])) < np.radians(DUCK.cam_fov_deg / 2)


def test_expert_directions():
    p = np.zeros(3)
    c = lambda k: X.command(DUCK, L.Intent(k), p, {})  # noqa: E731
    assert c("forward")[0] > 0 and c("backward")[0] < 0 and c("strafe_left")[1] > 0 and c("strafe_right")[1] < 0
    assert c("turn_left")[2] > 0 and c("turn_right")[2] < 0 and not c("stop").any()


def test_goto_turns_first_when_ball_behind_then_stops():
    it = L.Intent("go_to", "red")
    behind = X.command(DUCK, it, np.zeros(3), {"red": (-1.5, 0.1)})
    assert abs(behind[0]) < 1e-9 and behind[2] != 0
    assert not X.command(DUCK, it, np.zeros(3), {"red": (0.1, 0)}).any()


def test_expert_noise_does_not_touch_labels_and_blocks_vy_for_nonholonomic():
    sc = X.sample_scenario(3, NAV, kind="forward")
    e = X.Expert(NAV, sc, noise=0.5, seed=1)
    for _ in range(30):
        lab, ex = e.act(np.zeros(3))
        assert np.allclose(lab, NAV.normalise(X.command(NAV, sc.intent, np.zeros(3), sc.balls)))
        assert ex[1] == 0 and np.all(np.abs(ex) <= 1)


# ---- kinsim + scoring + baselines
@pytest.mark.parametrize("spec", SPECS)
def test_scripted_baseline_solves_all_kinds(spec):
    env = KinSim(spec, render=False)
    res = R.evaluate(env, spec, R.ScriptedBaseline(spec), "t", episodes=len(L.kinds(spec.holonomic)) * 6, log=lambda *_: None)
    assert res["success_rate"] == 1.0, {k: v["rate"] for k, v in res["per_kind"].items()}
    res = R.evaluate(env, spec, R.ScriptedBaseline(spec), "t", episodes=len(L.kinds(spec.holonomic)) * 3,
                     split="heldout", log=lambda *_: None)
    assert res["success_rate"] == 1.0                       # rule parser understands held-out phrasing


def test_zero_baseline_only_passes_stop():
    env = KinSim(DUCK, render=False)
    res = R.evaluate(env, DUCK, R.ZeroBaseline(), "z", episodes=24, log=lambda *_: None)
    assert res["per_kind"]["stop"]["rate"] == 1.0
    assert all(v["rate"] == 0 for k, v in res["per_kind"].items() if k != "stop")


def test_wrong_direction_and_fall_fail():
    sc = X.sample_scenario(1, DUCK, kind="forward")
    env = KinSim(DUCK, render=False)

    class Back(R.ZeroBaseline):
        def act(self, *a):
            return np.array([-1.0, 0, 0])
    assert not R.run_episode(env, DUCK, sc, Back())[0]
    env2 = KinSim(DUCK, render=False, fall_prob=1.0)
    assert not R.run_episode(env2, DUCK, sc, R.ScriptedBaseline(DUCK))[0]


def test_go_to_overshoot_fails():
    sc = X.sample_scenario(2, DUCK, kind="go_to")

    class Straight(R.ZeroBaseline):
        def act(self, *a):
            return np.array([1.0, 0, 0])
    assert not R.run_episode(KinSim(DUCK, render=False), DUCK, sc, Straight())[0]


def test_evaluate_seed_guard_and_json(tmp_path):
    env = KinSim(DUCK, render=False)
    with pytest.raises(AssertionError):
        R.evaluate(env, DUCK, R.ZeroBaseline(), "x", episodes=1, first_seed=5)
    out = tmp_path / "o.json"
    R.evaluate(env, DUCK, R.ZeroBaseline(), "x", episodes=8, out_json=str(out), log=lambda *_: None)
    j = json.loads(out.read_text())
    assert j["episodes"] == 8 and len(j["ci95"]) == 2 and "per_kind" in j


def test_wilson():
    lo, hi = E.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert E.wilson(0, 0) == (0.0, 0.0)
    assert E.wilson(100, 100)[1] == pytest.approx(1.0)


def test_kinsim_image_shows_target_colour():
    sc = X.sample_scenario(4, DUCK, kind="go_to")
    env = KinSim(DUCK)
    env.reset(sc)
    img = env.observe()["image"]
    assert img.shape == (IMG, IMG, 3) and img.dtype == np.uint8
    from vla_cmd.kinsim import COLOUR_RGB
    assert (img == np.array(COLOUR_RGB[sc.intent.colour], np.uint8)).all(-1).any()
    assert env.observe()["state"].shape == (STATE_DIM,)


# ---- collection + conversion
def test_collect_writes_only_successes_and_roundtrips(tmp_path):
    env = KinSim(DUCK)
    res = R.collect(env, DUCK, str(tmp_path), 8, first_seed=0, log=lambda *_: None)
    assert res["kept"] + res["rejected"] == 8 and res["kept"] >= 6
    files = sorted(tmp_path.glob("ep_*.npz"))
    assert len(files) == res["kept"]
    ep = E.load_episode(str(files[0]))
    n = len(ep["action"])
    assert len(ep["images"]) == n == len(ep["state"]) and ep["state"].shape[1] == STATE_DIM
    assert np.abs(ep["action"]).max() <= 1 and ep["seed"] < 1000
    fr = list(LC.frames(ep))
    assert len(fr) == n and fr[0]["task"] == ep["instruction"] and fr[0][LC.CAMERA_KEY].shape == (IMG, IMG, 3)
    assert LC.FEATURES["action"]["shape"] == (3,) and LC.FEATURES["observation.state"]["shape"] == (STATE_DIM,)


def test_collect_rejects_eval_seed_range(tmp_path):
    with pytest.raises(AssertionError):
        R.collect(KinSim(DUCK, render=False), DUCK, str(tmp_path), 10, first_seed=995)


def test_collect_labels_are_clean_despite_noise(tmp_path):
    R.collect(KinSim(DUCK, render=False), DUCK, str(tmp_path), 6, first_seed=0, noise=0.5, log=lambda *_: None)
    for f in tmp_path.glob("*.npz"):
        ep = E.load_episode(str(f))
        sc = X.sample_scenario(ep["seed"], DUCK, "train", ep["kind"])
        for t in range(len(ep["action"])):          # label at step t = clean expert command at the recorded pose
            want = DUCK.normalise(X.command(DUCK, sc.intent, ep["poses"][t], sc.balls))
            assert np.allclose(ep["action"][t], want, atol=1e-5)
    assert LC.CAMERA_KEY == "observation.images.camera1"


# ---- http / smoother
def test_smoother_safety():
    s = H.Smoother(alpha=1.0, max_step=0.3, deadband=0.05)
    assert np.allclose(s([np.nan, np.inf, 9]), [0, 0, 0.3])
    assert np.allclose(s([0, 0, 0.01]), [0, 0, 0.0], atol=0.31) and s.prev.shape == (3,)
    s.reset()
    assert not s.prev.any()
    assert s([0.02, 0, 0]).tolist() == [0, 0, 0]


def test_http_roundtrip_with_fake_model():
    seen = {}

    def act(img, state, task):
        seen.update(shape=img.shape, n=len(state), task=task)
        return [0.5, 0.0, -0.5] if "left" not in task else [0, 0, 1]
    srv = H.ThreadingHTTPServer(("127.0.0.1", 0), H.make_handler(act, lambda: seen.update(reset=True)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        pol = H.HttpPolicy(f"http://127.0.0.1:{srv.server_address[1]}", timeout=10)
        pol.reset()
        assert seen["reset"]
        sc = X.sample_scenario(1, DUCK, kind="forward")
        env = KinSim(DUCK)
        env.reset(sc)
        a = pol.act(env.observe(), sc, None)
        assert np.allclose(a, [0.5, 0, -0.5]) and seen["shape"] == (IMG, IMG, 3) and seen["n"] == STATE_DIM
        assert seen["task"] == sc.instruction
        import urllib.request
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(urllib.request.Request(pol.url + "/nope", b"{}"))
        assert ei.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(urllib.request.Request(pol.url + "/act", b"{}"))
        assert ei.value.code == 400
    finally:
        srv.shutdown()


def test_eval_through_http_server_with_oracle_model():
    """A fake 'VLA' that reads only (image-free) state+task text proves the HttpPolicy path end to end on kinsim."""
    def act(img, state, task):
        it = L.parse(task)
        return DUCK.normalise(X.command(DUCK, it, np.zeros(3), {})) if it.kind not in ("go_to",) else np.zeros(3)
    srv = H.ThreadingHTTPServer(("127.0.0.1", 0), H.make_handler(act, lambda: None))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        env = KinSim(DUCK, render=False)
        res = R.evaluate(env, DUCK, H.HttpPolicy(f"http://127.0.0.1:{srv.server_address[1]}"), "h", episodes=7 * 2,
                         log=lambda *_: None)
        for k in ("forward", "backward", "turn_left", "stop", "strafe_left"):
            assert res["per_kind"][k]["rate"] == 1.0, k
        assert res["per_kind"]["go_to"]["rate"] == 0.0
    finally:
        srv.shutdown()


def test_drive_mode_custom_instruction(capsys, tmp_path):
    from vla_cmd import cli
    cli.run("drive", DUCK, str(tmp_path), argv=["--backend", "kin", "--policy", "scripted", "--instruction", "go to the red ball"])
    assert "SUCCESS" in capsys.readouterr().out
    with pytest.raises(ValueError):
        X.sample_scenario(1, NAV, text="strafe left")
    with pytest.raises(ValueError):
        X.sample_scenario(1, DUCK, text="dance")


def test_cli_kin_backend_end_to_end(tmp_path):
    from vla_cmd import cli
    cli.run("collect", DUCK, str(tmp_path), argv=["--backend", "kin", "--episodes", "7", "--out", str(tmp_path / "raw")])
    assert len(list((tmp_path / "raw").glob("ep_*.npz"))) >= 5
    cli.run("evaluate", DUCK, str(tmp_path), argv=["--backend", "kin", "--policy", "scripted", "--episodes", "14", "--name", "s"])
    assert json.load(open(tmp_path / "logs/vla_eval_s.json"))["success_rate"] == 1.0


def test_no_heavy_imports_in_cpu_modules():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import vla_cmd.cli, vla_cmd.rollout, vla_cmd.lerobot_convert, vla_cmd.serve;"
            "bad=[m for m in ('torch','lerobot','isaacsim','isaaclab','omni','pxr') if m in sys.modules]; assert not bad, bad"
            % os.path.join(os.path.dirname(__file__), "..", ".."))
    subprocess.run([sys.executable, "-c", code], check=True)
