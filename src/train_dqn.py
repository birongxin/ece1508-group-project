"""Train a vanilla DQN on the frozen 2026 candidate-action setup."""

import argparse
import json
import time
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
import torch
from experiment import BASE_DIR, VARIANTS
from run_proposal import proposal_data

ROOT = BASE_DIR / "results/dqn"
DATA = BASE_DIR / "reproduction/data/processed"
SEEDS = (1508, 1509, 1510)
CONFIG = dict(
    gamma=0.99,
    learning_rate=1e-4,
    batch_size=64,
    buffer_size=50000,
    learning_starts=1000,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1000,
    exploration_fraction=0.30,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[64, 64]),
    device="cpu",
)
STEPS = 32768


def train(seed):
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    env = Monitor(proposal_data(DATA).make_env(VARIANTS["candidate"]))
    try:
        assert env.action_space.n == 6
        model = DQN("MlpPolicy", env, seed=seed, **CONFIG)
        start = time.monotonic()

        def progress(locals_, globals_):
            if model.num_timesteps % 4096 == 0:
                print(seed, model.num_timesteps, round(time.monotonic() - start, 1), flush=True)
            return True

        model.learn(total_timesteps=STEPS, callback=progress)
        assert model.num_timesteps == STEPS
        model.save(ROOT / f"dqn-{seed}.zip")
        (ROOT / f"config-{seed}.json").write_text(
            json.dumps(dict(seed=seed, steps=STEPS, **CONFIG), indent=2)
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    for seed in parser.parse_args().seeds:
        train(seed)
