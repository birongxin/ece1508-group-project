import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
import torch

from experiment import BASE_DIR, ProjectData, Variant, VARIANTS, evaluate_episode, summarize
from policies import FixedRoute, candidate_random_action, fixed_route, greedy_action, wait_action


def evaluate(data, split, inventories, policy, variant, label, seed=None, wrapped=False,
             scenarios=None, truck_capacity=30):
    env = data.make_env(variant, wrapped=wrapped, truck_capacity=truck_capacity)
    if scenarios is None:
        scenarios = list(data.replay(split))
    try:
        return [
            {"split": split, "policy": label, "train_seed": seed,
             **evaluate_episode(env, policy, scenario, inventory)}
            for inventory in inventories for scenario in scenarios
        ]
    finally:
        env.close()


def baselines(data, split, inventories, scenarios, *, fixed_clock=False,
              names=None, truck_capacity=30):
    variant = Variant(tick_minutes=15) if fixed_clock else Variant()
    suffix = " (fixed clock)" if fixed_clock else ""
    policies = {
        "No-op": lambda env, obs, rng: wait_action(env),
        "Random": lambda env, obs, rng: env.action_space.sample(),
        "Greedy": lambda env, obs, rng: greedy_action(env),
        "Candidate Random": lambda env, obs, rng: candidate_random_action(env, rng),
    }
    if names is None or "Fixed Route" in names:
        fleet = data.make_env(variant, wrapped=False, truck_capacity=truck_capacity)
        try:
            policies["Fixed Route"] = FixedRoute(fixed_route(fleet.distances_km))
        finally:
            fleet.close()
    return [
        row for label in (names or tuple(policies))
        for row in evaluate(data, split, inventories, policies[label], variant, label + suffix,
                            scenarios=scenarios, truck_capacity=truck_capacity)
    ]


def evaluate_model(data, split, inventories, scenarios, model, variant, seed=None, *, truck_capacity=30):
    return evaluate(
        data, split, inventories, lambda env, obs, rng: model.predict(obs, deterministic=True)[0],
        VARIANTS[variant], f"PPO {variant}", seed=seed, wrapped=True, scenarios=scenarios,
        truck_capacity=truck_capacity,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate baselines and an optional PPO checkpoint on paired replays.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--inventory", choices=("standard", "imbalanced", "both"), default="both")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="candidate")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results" / "evaluation.csv")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = ProjectData()
    inventories = ("standard", "imbalanced") if args.inventory == "both" else (args.inventory,)
    scenarios = list(data.replay(args.split))
    rows = baselines(data, args.split, inventories, scenarios)
    if args.model:
        if VARIANTS[args.variant].tick_minutes:
            rows += baselines(data, args.split, inventories, scenarios, fixed_clock=True)
        model = PPO.load(args.model, device="cpu")
        rows += evaluate_model(data, args.split, inventories, scenarios, model, args.variant)
    results = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(summarize(results).round(2).to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
