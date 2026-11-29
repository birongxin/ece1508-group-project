import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import torch

from experiment import BASE_DIR, ProjectData, Variant, summarize
from policies import fixed_route
from test_ppo import baselines, evaluate_model
from train_ppo import checkpoint_path, train


INVENTORIES = ("standard", "imbalanced")
VARIANTS_TO_VALIDATE = ("candidate", "features")
REQUIRED_BASELINES = ("No-op", "Fixed Route")
EXTRA_BASELINES = ("Greedy", "Candidate Random")
CAPACITIES = (15, 30, 45)
DEMAND_LEVELS = (.75, 1., 1.25)
STARTING_LOAD = 7


def proposal_data(directory):
    return ProjectData(directory, include_station_capacity=True, initial_truck_load=STARTING_LOAD)


def train_checkpoint(directory, variant, seed, steps, model_dir, log_dir):
    data = proposal_data(directory)
    train(data, variant, seed, steps, model_dir=model_dir, log_dir=log_dir)


def scaled_replay(scenario, scale):
    """Change volume while retaining empirical departure times, OD and ride durations."""
    if scale == 1:
        return scenario
    count = len(scenario.requests)
    target = round(count * scale)
    if count == 0:
        return scenario
    rng = np.random.default_rng(np.random.SeedSequence([scenario.seed, 2026]))
    if target < count:
        indices = rng.choice(count, target, replace=False)
    else:
        additional = rng.choice(count, target - count, replace=True)
        indices = np.concatenate((np.arange(count), additional))
    return replace(scenario, requests=tuple(scenario.requests[index] for index in np.sort(indices)))


def evaluate_case(data, split, days, models, *, capacity=30, scale=1., extras=False):
    scenarios = [scaled_replay(day, scale) for day in days]
    names = REQUIRED_BASELINES + EXTRA_BASELINES if extras else REQUIRED_BASELINES
    rows = baselines(data, split, INVENTORIES, scenarios, names=names, truck_capacity=capacity)
    for (variant, seed), model in models.items():
        rows.extend(evaluate_model(
            data, split, INVENTORIES, scenarios, model, variant, seed, truck_capacity=capacity,
        ))
    results = pd.DataFrame(rows).assign(truck_capacity=capacity, demand_scale=scale)
    keys = ["split", "date", "inventory"]
    if not results.groupby(keys).requests.nunique().eq(1).all():
        raise RuntimeError("The policies did not replay the same request counts")
    return results


def sensitivity_summary(results):
    fields = ["requests", "service_rate_pct", "unmet", "pickup_unmet", "return_unmet",
              "empty_full_fraction", "km", "travel_minutes"]
    return results.groupby(
        ["truck_capacity", "demand_scale", "inventory", "policy"], sort=False
    )[fields].mean().reset_index()


def paired_fixed_route(results):
    fields = ["service_rate_pct", "unmet", "empty_full_fraction", "km", "travel_minutes"]
    keys = ["truck_capacity", "demand_scale", "inventory", "date"]
    fixed = results.loc[results.policy.eq("Fixed Route"), keys + fields]
    paired = results.loc[results.policy.str.startswith("PPO ")].merge(
        fixed, on=keys, suffixes=("", "_fixed"), validate="many_to_one"
    )
    differences = [f"{field}_delta" for field in fields]
    for field, difference in zip(fields, differences):
        paired[difference] = paired[field] - paired[f"{field}_fixed"]
    paired["days_with_fewer_unmet"] = paired.unmet_delta < 0
    return paired.groupby(
        ["truck_capacity", "demand_scale", "inventory", "policy", "train_seed"], sort=False
    ).agg(
        days=("date", "size"), days_with_fewer_unmet=("days_with_fewer_unmet", "sum"),
        **{difference: (difference, "mean") for difference in differences},
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Run the 2026 Bike Share project proposal experiments.")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "datasets" / "2026" / "processed")
    parser.add_argument("--model-dir", type=Path, default=BASE_DIR / "models" / "2026")
    parser.add_argument("--log-dir", type=Path, default=BASE_DIR / "logs" / "2026")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results" / "2026")
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1508, 1509, 1510])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--reuse-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.steps < 512 or args.steps % 512 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive multiple of 512 steps, positive workers and distinct seeds")
    torch.set_num_threads(1)

    data = proposal_data(args.data_dir)
    if data.split["start"] != "2026-07-01" or data.split["end"] != "2026-10-01":
        parser.error("Use processed data for July–September 2026")
    args.output.mkdir(parents=True, exist_ok=True)
    env = data.make_env(Variant(), wrapped=False)
    route = fixed_route(env.distances_km)
    env.close()
    pd.DataFrame({"stop": range(1, len(route) + 1), "station_id": data.stations.station_id.iloc[list(route)].to_numpy()}).to_csv(
        args.output / "fixed_route.csv", index=False
    )

    checkpoints = {
        (variant, seed): checkpoint_path(variant, seed, args.steps, args.model_dir)
        for variant in VARIANTS_TO_VALIDATE for seed in args.seeds
    }
    pending = [key for key, path in checkpoints.items() if not args.reuse_checkpoints or not path.is_file()]
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)), mp_context=get_context("spawn")) as pool:
            tasks = [
                pool.submit(train_checkpoint, args.data_dir, variant, seed, args.steps, args.model_dir, args.log_dir)
                for variant, seed in pending
            ]
            for task in tasks:
                task.result()
    models = {key: PPO.load(path, device="cpu") for key, path in checkpoints.items()}

    print("Replaying validation dates to choose a PPO variant", flush=True)
    validation = evaluate_case(data, "validation", list(data.replay("validation")), models, extras=True)
    validation.to_csv(args.output / "validation_per_episode.csv", index=False)
    summarize(validation).to_csv(args.output / "validation_summary.csv", index=False)
    selection = (validation.loc[validation.train_seed.notna()]
                 .groupby("policy", as_index=False)[["unmet", "km"]].mean()
                 .sort_values(["unmet", "km", "policy"]))
    selection.to_csv(args.output / "validation_selection.csv", index=False)
    winner = selection.policy.iloc[0].removeprefix("PPO ")
    selected = {key: model for key, model in models.items() if key[0] == winner}
    print(f"Selected {winner} on validation; replaying September test dates", flush=True)

    test_days = list(data.replay("test"))
    main_test = evaluate_case(data, "test", test_days, selected, extras=True)
    main_test.to_csv(args.output / "test_per_episode.csv", index=False)
    test_summary = summarize(main_test)
    test_summary.to_csv(args.output / "test_summary.csv", index=False)

    cases = [(capacity, 1.) for capacity in CAPACITIES if capacity != 30]
    cases += [(30, scale) for scale in DEMAND_LEVELS if scale != 1.]
    sensitivity = [main_test.loc[main_test.policy.isin(REQUIRED_BASELINES) | main_test.train_seed.notna()]]
    for capacity, scale in cases:
        print(f"Sensitivity replay with capacity {capacity} and demand {scale:g}x", flush=True)
        sensitivity.append(evaluate_case(data, "test", test_days, selected, capacity=capacity, scale=scale))
    results = pd.concat(sensitivity, ignore_index=True)
    results.to_csv(args.output / "sensitivity_per_episode.csv", index=False)
    sensitivity_summary(results).to_csv(args.output / "sensitivity_summary.csv", index=False)
    paired_fixed_route(results).to_csv(args.output / "paired_vs_fixed_route.csv", index=False)
    (args.output / "run_config.json").write_text(json.dumps({
        "data_split": data.split, "training_seeds": args.seeds, "steps_per_model": args.steps,
        "selected_variant": winner, "selection_metric": "mean unmet on validation, then mean kilometers",
        "initial_truck_load": STARTING_LOAD, "inventory_modes": INVENTORIES,
        "truck_capacities": CAPACITIES, "demand_levels": DEMAND_LEVELS,
        "fixed_route": "Nearest unvisited station cycle from station 0; move toward 50% outside 40–60%",
    }, indent=2) + "\n")
    fields = ["inventory", "policy", "service_rate_pct", "unmet", "empty_full_fraction", "km", "travel_minutes"]
    print(test_summary[fields].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
