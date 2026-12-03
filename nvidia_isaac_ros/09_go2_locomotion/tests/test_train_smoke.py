"""The exact training setup train.py/play.py use (PPO cfg, 48 obs -> 12 actions) on locorl's CPU FakeLocoEnv:
loss goes down, checkpoints/resume work, policy.pt loads the way play.py loads it and scripts/exports."""
import os, sys, tempfile
import pytest
torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from locorl.fake_env import FakeLocoEnv
from locorl.ppo import ActorCritic, Normalizer, Policy, PPOCfg
from locorl.trainer import train
from go2_locomotion import task as T, robot as R
from go2_locomotion.policy_cfg import PPO


def test_fake_env_train_resume_export():
    torch.manual_seed(0)
    D, A = T.OBS_DIM, len(R.JOINTS)
    env = FakeLocoEnv(num_envs=64, obs_dim=D, act_dim=A, episode_len=20)
    ppo = PPOCfg(**{**PPO.__dict__})            # copy: train.py mutates PPO.lr
    log = []
    with tempfile.TemporaryDirectory() as root:
        train(env, D, A, root, "rough_quick", iters=40, seed=0, log_every=1000, ppo=ppo,
              hooks=lambda it, mr, f: log.append(mr))
        vals = [x for x in log if x == x]
        assert sum(vals[-5:]) / 5 > sum(vals[:5]) / 5, vals
        assert os.path.exists(os.path.join(root, "logs/rough_quick/state.pt"))
        assert not os.path.exists(os.path.join(root, "policies/policy.pt"))     # _quick never replaces the policy
        train(env, D, A, root, "rough", iters=3, seed=0, log_every=1000, ppo=ppo)
        train(env, D, A, root, "rough", iters=2, resume=True, log_every=1000, ppo=ppo)
        st = torch.load(os.path.join(root, "logs/rough/state.pt"))
        assert st["it"] == 4
        pol = Policy(ActorCritic(D, A, PPO.hidden), Normalizer(D))               # as play.py
        pol.load_state_dict(torch.load(os.path.join(root, "policies/policy.pt")))
        assert pol(torch.zeros(2, D)).shape == (2, A)
        torch.jit.script(pol)
