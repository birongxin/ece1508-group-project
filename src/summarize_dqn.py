"""Compare each day and seed with the repo's frozen reference using the same split and requests."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
D = BASE / "results/dqn"
REF = BASE / "reproduction/reference_results"
seeds = [1508, 1509, 1510]
case = ["inventory", "truck_capacity", "demand_scale"]
pair = case + ["date", "train_seed"]
metrics = [
    "service_rate_pct",
    "unmet",
    "km",
    "pickup_unmet",
    "return_unmet",
    "training_reward",
    "empty_full_fraction",
    "travel_minutes",
]


def collect(split):
    a = pd.concat([pd.read_csv(D / f"{split}-{s}.csv") for s in seeds], ignore_index=True)
    assert a["split"].eq(split).all() and a.policy.eq("DQN").all()
    assert set(a.train_seed) == set(seeds)
    assert not a.duplicated(pair).any()
    n = 30 if split == "test" else 16
    assert a.groupby(case + ["train_seed"]).size().eq(n).all()
    assert len(a) == n * 3 * (10 if split == "test" else 2)
    assert (a.unmet == a.pickup_unmet + a.return_unmet).all()
    assert np.allclose(a.service_rate_pct, 100 * (a.requests - a.unmet) / a.requests)
    assert (a.filter(regex="^output_").sum(axis=1) == a.decision_steps).all()
    b = pd.read_csv(
        REF / ("sensitivity_per_episode.csv" if split == "test" else "validation_per_episode.csv")
    )
    if split == "test":
        g = pd.read_csv(REF / "test_per_episode.csv")
        b = pd.concat([b, g[g.policy.isin(["Greedy", "Candidate Random"])]], ignore_index=True)
    c = b[b.policy == "PPO candidate"]
    joint = a.merge(c, on=pair, how="outer", validate="one_to_one", suffixes=("_DQN", "_PPO"))
    assert len(joint) == len(a) and (joint.requests_DQN == joint.requests_PPO).all()
    for key in metrics:
        joint[key + "_difference"] = joint[key + "_DQN"] - joint[key + "_PPO"]
    joint[pair + [key + "_difference" for key in metrics]].to_csv(
        D / f"{split}_DQN_minus_PPO.csv", index=False
    )
    table = pd.concat(
        [a.assign(source="new DQN run"), b.assign(source="project reference")], ignore_index=True
    )
    assert table.groupby(case + ["date"]).requests.nunique().eq(1).all()
    out = table.groupby(case + ["policy", "source"])[metrics].mean().reset_index()
    out.to_csv(D / f"{split}_summary.csv", index=False)
    if split == "test":
        standard = out.query("inventory=='standard' and truck_capacity==30 and demand_scale==1")
        standard.to_csv(D / "main_comparison.csv", index=False)
        print(standard.round(4).to_string(index=False))
        small = a.query("inventory=='standard' and truck_capacity==30 and demand_scale==1")
        ss = small.groupby("train_seed")[metrics].mean()
        ss.to_csv(D / "main_per_seed.csv")
        print(ss.round(4))

        pivot = out.pivot(index=case, columns="policy", values="service_rate_pct")[
            ["No-op", "Fixed Route", "PPO candidate", "DQN"]
        ]
        pivot["DQN_minus_PPO_pp"] = pivot.DQN - pivot["PPO candidate"]
        pivot.to_csv(D / "sensitivity.csv")
        print(pivot.round(4).to_string())


if __name__ == "__main__":
    for split in ["validation", "test"]:
        collect(split)
