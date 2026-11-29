from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import BikeShareEnv
from policies import CandidateEnv


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Variant:
    candidates: bool = False
    features: bool = False
    reward: str = "original"
    tick_minutes: int | None = None


VARIANTS = {
    "original": Variant(),
    "candidate": Variant(candidates=True),
    "features": Variant(candidates=True, features=True),
    "unmet": Variant(candidates=True, features=True, reward="unmet"),
    "fixed-clock": Variant(candidates=True, features=True, reward="unmet", tick_minutes=15),
}


@dataclass(frozen=True)
class Scenario:
    day: pd.Timestamp
    requests: tuple

    @property
    def seed(self):
        return self.day.toordinal()


class ProjectData:
    def __init__(self, directory=BASE_DIR / "data" / "processed", *,
                 include_station_capacity=False, initial_truck_load=None):
        try:
            self.stations = pd.read_csv(directory / "stations.csv", dtype={"station_id": str})
            self.od = pd.read_parquet(directory / "od_demand.parquet")
            self.arrivals = pd.read_parquet(directory / "arrival_rates.parquet")
            self.split = json.loads((directory / "split.json").read_text())
        except FileNotFoundError as error:
            raise FileNotFoundError("Run src/data.py to prepare split demand and trip data") from error
        self.directory = directory
        self.include_station_capacity = include_station_capacity
        self.initial_truck_load = initial_truck_load

    def make_env(self, variant, *, wrapped=True, truck_capacity=30):
        env = BikeShareEnv(
            self.stations, self.od, arrival_rates=self.arrivals,
            reward_mode=variant.reward, tick_minutes=variant.tick_minutes, truck_capacity=truck_capacity,
            include_station_capacity=self.include_station_capacity, initial_truck_load=self.initial_truck_load,
        )
        return CandidateEnv(env, candidate_features=variant.features) if wrapped and variant.candidates else env

    def replay(self, split):
        lower, upper = {
            "validation": ("train_end", "validation_end"),
            "test": ("validation_end", "end"),
        }[split]
        trips = pd.read_parquet(self.directory / "trips.parquet", columns=[
            "start_time", "start_station_id", "end_station_id", "duration_hours",
        ])
        trips = trips.loc[(trips.start_time >= self.split[lower]) & (trips.start_time < self.split[upper])]
        indices = {station: i for i, station in enumerate(self.stations.station_id)}

        by_date = dict(tuple(trips.groupby(trips.start_time.dt.normalize())))
        for date in pd.date_range(self.split[lower], self.split[upper], inclusive="left"):
            day = by_date.get(date)
            if day is None:
                yield Scenario(date, ())
                continue
            seconds = (day.start_time - date).dt.total_seconds()
            orders = tuple(zip(
                seconds / 3600,
                day.start_station_id.astype(str).map(indices),
                day.end_station_id.astype(str).map(indices),
                day.duration_hours,
            ))
            yield Scenario(date, orders)


def evaluate_episode(env, policy, scenario, inventory):
    raw = env.unwrapped
    observation, reset_info = env.reset(seed=scenario.seed, options={
        "weekday": scenario.day.dayofweek, "requests": scenario.requests, "inventory_mode": inventory,
    })
    rng = np.random.default_rng(scenario.seed)
    env.action_space.seed(scenario.seed)
    starting_bikes = raw.station_inventories.sum() + raw.current_truck_load
    moved = elapsed = total_reward = 0.0
    steps = idle_steps = 0
    done = False
    while not done:
        action = policy(raw, observation, rng)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        elapsed += info["elapsed_minutes"]
        moved += info["transfer"]
        steps += 1
        idle_steps += int(info["transfer"] == 0)
        done = terminated or truncated

    requests = reset_info["scheduled_requests"]
    if raw.total_completed_trips + raw.total_unmet_requests != requests:
        raise RuntimeError(f"Order accounting mismatch on {scenario.day.date()}")
    ending_bikes = raw.station_inventories.sum() + raw.current_truck_load + raw.bikes_in_transit.sum()
    if ending_bikes != starting_bikes or not np.isclose(elapsed, raw.episode_hours * 60):
        raise RuntimeError(f"Bike conservation or horizon mismatch on {scenario.day.date()}")
    return {
        "date": scenario.day.date().isoformat(), "inventory": inventory,
        "requests": requests, "unmet": raw.total_unmet_requests,
        "pickup_unmet": raw.unmet_pickups, "return_unmet": raw.unmet_returns,
        "service_rate_pct": 100 * raw.total_completed_trips / requests if requests else np.nan,
        "km": raw.total_distance_driven, "travel_minutes": info["travel_minutes"], "bikes_moved": moved,
        "empty_full_fraction": info["empty_full_fraction"], "unsettled_bikes": info["unsettled_bikes"],
        "training_reward": total_reward, "decision_steps": steps, "zero_transfer_step_pct": 100 * idle_steps / steps,
    }


def summarize(results):
    fields = ["unmet", "pickup_unmet", "return_unmet", "service_rate_pct", "km", "bikes_moved",
              "travel_minutes", "empty_full_fraction", "unsettled_bikes", "decision_steps"]
    return results.groupby(["split", "inventory", "policy"], sort=False)[fields].mean().reset_index()


def paired_greedy_summary(results):
    ppo = results[results.policy.str.startswith("PPO ")].copy()
    ppo["baseline"] = np.where(ppo.policy.eq("PPO fixed-clock"), "Greedy (fixed clock)", "Greedy")
    greedy = results[results.policy.isin(["Greedy", "Greedy (fixed clock)"])].rename(
        columns={"policy": "baseline", "unmet": "greedy_unmet", "km": "greedy_km"}
    )
    keys = ["split", "inventory", "date", "baseline"]
    paired = ppo.merge(greedy[keys + ["greedy_unmet", "greedy_km"]], on=keys, validate="many_to_one")
    paired["unmet_delta"] = paired.unmet - paired.greedy_unmet
    paired["km_delta"] = paired.km - paired.greedy_km
    paired["fewer_unmet"] = paired.unmet_delta < 0
    return paired.groupby(["split", "inventory", "policy", "train_seed", "baseline"], sort=False).agg(
        days=("date", "size"), days_with_fewer_unmet=("fewer_unmet", "sum"),
        mean_unmet_delta=("unmet_delta", "mean"), mean_km_delta=("km_delta", "mean"),
    ).reset_index()
