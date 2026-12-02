"""CPU check of the exact training setup train.py uses for Microduck (no Isaac Sim):
asymmetric critic (extra privileged obs), upstream PPO settings (512-256-128, std 1.0, adaptive KL, clipped value loss),
and that the saved policy loads the way play.py loads it.   python tests/test_train_asym.py"""
import os, sys, tempfile, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from locorl.fake_env import FakeLocoEnv
from locorl.ppo import PPOCfg, ActorCritic, Normalizer, Policy
from locorl.trainer import train


class AsymEnv(FakeLocoEnv):
    """Actor sees a noisy position; critic additionally sees the true position and command (privileged)."""
    def _obs(self):
        o = super()._obs()["policy"]; o = o + 0.05 * torch.randn_like(o)
        return {"policy": o, "critic": torch.cat([o, self.x, self.cmd], -1)}


torch.manual_seed(0)
env = AsymEnv(num_envs=128, obs_dim=12, act_dim=2, episode_len=20)
cdim = 12 + 2 + 2
ppo = PPOCfg(hidden=(512, 256, 128), init_std=1.0, lr=1e-3, entropy_coef=0.01, desired_kl=0.01, clipped_value_loss=True)
log = []
with tempfile.TemporaryDirectory() as root:
    best = train(env, 12, 2, root, "walk", iters=60, seed=0, log_every=1000, critic_dim=cdim, ppo=ppo,
                 hooks=lambda it, mr, f: log.append(mr))
    first = sum(x for x in log[:5] if x == x) / 5; last = sum(x for x in log[-5:] if x == x) / 5
    assert last > first, (first, last)
    st = torch.load(os.path.join(root, "logs/walk/state.pt"))
    assert "cnorm" in st and st["net"]["critic.0.weight"].shape[1] == cdim
    pol = Policy(ActorCritic(12, 2, (512, 256, 128), cdim), Normalizer(12))          # exactly how play.py loads it
    pol.load_state_dict(torch.load(os.path.join(root, "policies/policy.pt")))
    assert pol(torch.zeros(3, 12)).shape == (3, 2)
    torch.jit.script(pol)
    # resume keeps the critic normaliser
    train(env, 12, 2, root, "walk", iters=2, resume=True, log_every=1000, critic_dim=cdim, ppo=ppo)
print(f"ASYM TRAIN OK: return {first:.2f} -> {last:.2f}, best {best:.2f}")
