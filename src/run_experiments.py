import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
import torch

from experiment import BASE_DIR, ProjectData, VARIANTS, paired_greedy_summary, summarize
from test_ppo import baselines, evaluate_model
from train_ppo import checkpoint_path, train


def main():
    parser = argparse.ArgumentParser(description="Train the PPO ablations and evaluate matching day replays.")
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1508, 1509, 1510])
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--splits", choices=("validation", "test"), nargs="+", default=["validation", "test"])
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results")
    parser.add_argument("--reuse-checkpoints", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)

    data = ProjectData()
    scenarios = {split: list(data.replay(split)) for split in args.splits}
    inventories = ("standard", "imbalanced")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, days in scenarios.items():
        rows += baselines(data, split, inventories, days)
        if "fixed-clock" in args.variants:
            rows += baselines(data, split, inventories, days, fixed_clock=True)
    pd.DataFrame(rows).to_csv(args.output / "baselines.csv", index=False)

    for variant in args.variants:
        for seed in args.seeds:
            path = checkpoint_path(variant, seed, args.steps)
            print(f"Evaluating {variant}, seed {seed}, after {args.steps:,} steps", flush=True)
            if args.reuse_checkpoints and path.exists():
                model = PPO.load(path, device="cpu")
            else:
                model = train(data, variant, seed, args.steps)
            for split, days in scenarios.items():
                rows += evaluate_model(data, split, inventories, days, model, variant, seed)
            results = pd.DataFrame(rows)
            results.to_csv(args.output / "per_episode.csv", index=False)
            summarize(results).to_csv(args.output / "summary.csv", index=False)
            paired_greedy_summary(results).to_csv(args.output / "paired_vs_greedy.csv", index=False)
    print(summarize(results).round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
