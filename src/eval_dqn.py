"""Use original event accounting, inventory seeds and scaled request generator."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from stable_baselines3 import DQN
from train_dqn import SEEDS, ROOT, DATA, STEPS
from experiment import VARIANTS
from run_proposal import proposal_data, INVENTORIES, scaled_replay
from test_ppo import evaluate


def replay(seed, model_dir=ROOT):
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = proposal_data(DATA)
    model = DQN.load(model_dir / f"dqn-{seed}.zip", device="cpu")
    if model.num_timesteps != STEPS or model.seed != seed or model.action_space.n != 6:
        raise ValueError(f"Unexpected checkpoint for training seed {seed}")
    for split in ["validation", "test"]:
        days = list(data.replay(split))
        cases = [(30, 1.0)]
        if split == "test":
            cases += [(15, 1.0), (45, 1.0), (30, 0.75), (30, 1.25)]
        rows = []
        for cap, scale in cases:
            scenarios = [scaled_replay(day, scale) for day in days]
            actions = []

            def choose(raw, obs, rng):
                a = int(model.predict(obs, deterministic=True)[0].item())
                actions.append(a)
                return a

            block = evaluate(
                data,
                split,
                INVENTORIES,
                choose,
                VARIANTS["candidate"],
                "DQN",
                seed=seed,
                wrapped=True,
                scenarios=scenarios,
                truck_capacity=cap,
            )
            offset = 0
            for row in block:
                end = offset + row["decision_steps"]
                row.update({f"output_{i}": actions[offset:end].count(i) for i in range(6)})
                offset = end
            assert offset == len(actions)
            sub = pd.DataFrame(block).assign(truck_capacity=cap, demand_scale=scale)
            print(
                seed,
                split,
                cap,
                scale,
                sub.groupby("inventory").service_rate_pct.mean().to_dict(),
                flush=True,
            )
            rows.append(sub)
        pd.concat(rows, ignore_index=True).to_csv(ROOT / f"{split}-{seed}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    for seed in args.seeds:
        replay(seed, args.model_dir)
