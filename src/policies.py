from dataclasses import dataclass

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class Candidate:
    action: tuple[int, int]
    features: tuple[float, ...]


FEATURE_COUNT = 9


def wait_action(env):
    return env.truck_location_idx, env.wait_level


def expected_flow(env, end):
    """Expected departures and arrivals by station from now to each station's end time."""
    start = env.current_time_hours
    departures = np.zeros(env.num_stations)
    arrivals = np.zeros(env.num_stations)
    for hour in range(int(start), int(np.ceil(end.max()))):
        covered = np.maximum(0, np.minimum(end, hour + 1) - max(start, hour))
        key = env.hour_key(hour)
        departures += covered * env.hourly_origin_rates[key]
        arrivals += covered * env.hourly_destination_rates[key]
    return departures, arrivals


def rank_candidates(env, count):
    """Rank feasible station-transfer pairs with a train-period demand forecast."""
    if env.truck_busy or env.current_time_hours >= env.episode_hours:
        return []
    distance = env.distances_km[env.truck_location_idx]
    eta = distance / env.truck_speed_kmh
    arrival = env.current_time_hours + eta
    reachable = arrival < env.episode_hours
    outgoing_at_arrival, incoming_at_arrival = expected_flow(env, np.minimum(arrival, env.episode_hours))
    inventory = np.clip(env.station_inventories + incoming_at_arrival - outgoing_at_arrival, 0, env.cap)
    outgoing, incoming = expected_flow(env, np.minimum(arrival + 1.5, env.episode_hours))
    forecast = inventory + (incoming - incoming_at_arrival) - (outgoing - outgoing_at_arrival)
    reserve = .10 * env.cap
    load = env.current_truck_load
    midpoint = env.truck_capacity / 2

    def shortage(projected):
        return np.maximum(reserve - projected, 0) + np.maximum(projected - (env.cap - reserve), 0)

    before = shortage(forecast)
    scores = np.full((len(env.transfer_options), env.num_stations), -np.inf)
    transfers = np.zeros_like(scores)
    for level, request in enumerate(env.transfer_options):
        transfer = np.clip(
            request,
            -np.minimum(np.floor(inventory), env.truck_capacity - load),
            np.minimum(np.floor(env.cap - inventory), load),
        )
        transfers[level] = transfer
        balance = abs(load - midpoint) - np.abs(load - transfer - midpoint)
        scores[level] = before - shortage(forecast + transfer) + .10 * balance - .40 * distance
        scores[level, (transfer == 0) | ~reachable] = -np.inf

    ranked = np.argsort(-scores.ravel(), kind="stable")[:count]
    candidates = []
    for index in ranked:
        level, station = divmod(int(index), env.num_stations)
        score = scores[level, station]
        if score <= 0:
            break
        capacity = env.cap[station]
        candidates.append(Candidate((station, level), (
            1, eta[station], inventory[station] / capacity, (capacity - inventory[station]) / capacity,
            (outgoing[station] - outgoing_at_arrival[station]) / capacity,
            (incoming[station] - incoming_at_arrival[station]) / capacity,
            transfers[level, station] / env.truck_capacity, distance[station] / 18, score / env.truck_capacity,
        )))
    return candidates


def greedy_action(env):
    candidates = rank_candidates(env, 1)
    return candidates[0].action if candidates else wait_action(env)


def candidate_random_action(env, rng, count=5):
    actions = [wait_action(env)] + [candidate.action for candidate in rank_candidates(env, count)]
    return actions[rng.integers(len(actions))]


def fixed_route(distances):
    """Build a cycle from station 0 using the nearest unvisited stop."""
    route = [0]
    unvisited = set(range(1, len(distances)))
    while unvisited:
        current = route[-1]
        station = min(unvisited, key=lambda candidate: (distances[current, candidate], candidate))
        route.append(station)
        unvisited.remove(station)
    return tuple(route)


class FixedRoute:
    """Visit the same stops in order and rebalance toward 50% outside a 40–60% band."""

    def __init__(self, route):
        self.next_stop = dict(zip(route, route[1:] + route[:1]))

    def __call__(self, env, observation, rng):
        if env.truck_busy:
            return wait_action(env)
        target = self.next_stop[env.truck_location_idx]
        arrival = env.current_time_hours + env.distances_km[env.truck_location_idx, target] / env.truck_speed_kmh
        if arrival >= env.episode_hours:
            return wait_action(env)
        capacity, bikes = env.cap[target], env.station_inventories[target]
        request = capacity * .5 - bikes if bikes < .4 * capacity or bikes > .6 * capacity else 0
        level = int(np.argmin(np.abs(env.transfer_options - request)))
        return target, level


class CandidateEnv(gym.Wrapper):
    def __init__(self, env, count=5, candidate_features=False):
        super().__init__(env)
        self.count = count
        self.candidate_features = candidate_features
        self.action_space = gym.spaces.Discrete(count + 1)
        if candidate_features:
            self.observation_space = gym.spaces.Box(
                -np.inf, np.inf, (env.observation_space.shape[0] + count * FEATURE_COUNT,), dtype=np.float32
            )

    def _observe(self, observation):
        self.candidates = rank_candidates(self.env, self.count)
        if not self.candidate_features:
            return observation
        features = np.zeros((self.count, FEATURE_COUNT), dtype=np.float32)
        if self.candidates:
            features[:len(self.candidates)] = [candidate.features for candidate in self.candidates]
        return np.concatenate((observation, features.ravel()))

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._observe(observation), info

    def step(self, action):
        index = int(action)
        chosen = self.candidates[index - 1].action if 0 < index <= len(self.candidates) else wait_action(self.env)
        observation, reward, terminated, truncated, info = self.env.step(chosen)
        return self._observe(observation), reward, terminated, truncated, info
