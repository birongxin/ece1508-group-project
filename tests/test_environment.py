import unittest

import numpy as np
import pandas as pd

from src.env import BikeShareEnv
from src.policies import CandidateEnv, FixedRoute, fixed_route, wait_action


STATIONS = pd.DataFrame({
    "station_id": ["A", "B"], "capacity": [2, 2],
    "lat": [43.65, 43.65], "lon": [-79.38, -79.18],
})
OD_COLUMNS = ["weekday", "hour", "start_station_id", "end_station_id", "count", "duration_hours"]


def make_env(**kwargs):
    return BikeShareEnv(STATIONS, pd.DataFrame(columns=OD_COLUMNS), **kwargs)


def finish(env):
    done = False
    reward = 0
    while not done:
        _, step_reward, done, _, _ = env.step(wait_action(env))
        reward += step_reward
    return reward


class BikeShareEnvironmentTests(unittest.TestCase):
    def test_pickup_and_return_change_inventory_at_separate_times(self):
        env = make_env(episode_hours=1)
        env.reset(seed=1, options={"inventories": [1, 0], "requests": [(0.05, 0, 1, 0.5)]})
        env.step(wait_action(env))
        np.testing.assert_array_equal(env.station_inventories, [0, 0])
        self.assertEqual(env.bikes_in_transit.sum(), 1)
        self.assertEqual(env.total_completed_trips, 0)

        finish(env)
        np.testing.assert_array_equal(env.station_inventories, [0, 1])
        self.assertEqual(env.bikes_in_transit.sum(), 0)
        self.assertEqual(env.total_completed_trips, 1)

    def test_full_dock_retries_and_counts_the_failed_return_once(self):
        env = make_env(episode_hours=1)
        orders = [(0.05, 0, 1, 0.05), (0.19, 1, 0, 0.11)]
        env.reset(seed=1, options={"inventories": [1, 2], "requests": orders})
        env.step(wait_action(env))
        self.assertEqual(env.unmet_returns, 1)
        self.assertEqual(env.bikes_in_transit.sum(), 2)

        finish(env)
        self.assertEqual(env.total_completed_trips, 1)
        self.assertEqual(env.total_unmet_requests, 1)
        self.assertEqual(env.bikes_in_transit.sum(), 0)
        np.testing.assert_array_equal(env.station_inventories, [1, 2])

    def test_requests_cross_midnight_without_extending_dispatch(self):
        env = make_env(episode_hours=24)
        env.reset(seed=1, options={"inventories": [1, 1], "requests": [(23.9, 0, 1, 0.5)]})
        finish(env)
        self.assertEqual(env.current_time_hours, 24)
        self.assertEqual(env.last_first_return, 24.4)
        self.assertEqual(env.total_completed_trips, 1)
        self.assertEqual(env.bikes_in_transit.sum(), 0)

    def test_fixed_clock_preserves_in_progress_truck_job_at_cutoff(self):
        env = make_env(episode_hours=0.5, tick_minutes=15)
        env.reset(seed=1, options={"inventories": [1, 1]})
        _, _, done, _, info = env.step((1, 4))
        self.assertFalse(done)
        self.assertTrue(env.truck_busy)
        self.assertAlmostEqual(info["distance_km"], 4.5)
        self.assertEqual(info["transfer"], 0)

        _, _, done, _, info = env.step(wait_action(env))
        self.assertTrue(done)
        self.assertEqual(env.current_time_hours, 0.5)
        self.assertEqual(env.truck_location_idx, 0)
        self.assertEqual(info["transfer"], 0)
        self.assertAlmostEqual(env.total_distance_driven, 9)

    def test_policy_does_not_change_generated_demand_at_hour_boundary(self):
        od = pd.DataFrame([(day, 1, "A", "B", 45, [0.2, 0.5]) for day in range(7)], columns=OD_COLUMNS)
        env = BikeShareEnv(STATIONS, od, episode_hours=1.5)
        env.reset(seed=123, options={"inventories": [1, 1]})
        original = env.requests.copy()
        env.step((1, 4))
        env.reset(seed=123, options={"inventories": [1, 1]})
        self.assertEqual(original, env.requests)
        self.assertGreater(len(original), 0)
        self.assertTrue(all(1 <= time < 1.5 for time, *_ in original))
        finish(env)
        self.assertEqual(env.total_completed_trips + env.total_unmet_requests, len(original))

    def test_rewards_are_accounted_on_the_same_requests(self):
        scores = {}
        for mode in ("original", "unmet"):
            env = make_env(episode_hours=1, reward_mode=mode)
            orders = [(0.1, 0, 1, 0.3), (0.2, 0, 1, 0.3)]
            env.reset(seed=1, options={"inventories": [1, 0], "requests": orders})
            scores[mode] = finish(env)
        self.assertEqual(scores, {"original": -1, "unmet": -3})

    def test_candidate_features_and_no_op_fallback_fit_the_declared_space(self):
        raw = make_env(episode_hours=0.25)
        env = CandidateEnv(raw, candidate_features=True)
        observation, _ = env.reset(seed=1, options={"inventories": [1, 1]})
        self.assertTrue(env.observation_space.contains(observation))
        self.assertFalse(env.candidates)
        observation, _, done, _, info = env.step(5)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(done)
        self.assertEqual(info["transfer"], 0)

    def test_capacity_observation_preserves_the_default_observation(self):
        raw = STATIONS.assign(capacity=[2, 4])
        od = pd.DataFrame(columns=OD_COLUMNS)
        original = BikeShareEnv(raw, od)
        expanded = BikeShareEnv(raw, od, include_station_capacity=True)
        options = {"inventories": [1, 2]}
        old_obs, _ = original.reset(seed=1, options=options)
        new_obs, _ = expanded.reset(seed=1, options=options)
        np.testing.assert_array_equal(new_obs[:-2], old_obs)
        np.testing.assert_array_equal(new_obs[-2:], [.5, 1.])
        self.assertTrue(expanded.observation_space.contains(new_obs))

    def test_fixed_route_keeps_stop_order_when_inventory_changes(self):
        stations = STATIONS.assign(capacity=[30, 30])
        raw = BikeShareEnv(stations, pd.DataFrame(columns=OD_COLUMNS), initial_truck_load=7)
        route = fixed_route(raw.distances_km)
        self.assertEqual(route, (0, 1))
        policy = FixedRoute(route)
        for bikes, expected in ((2, 10), (15, 0), (28, -10)):
            observation, _ = raw.reset(seed=1, options={"inventories": [15, bikes]})
            station, level = policy(raw, observation, None)
            self.assertEqual(station, 1)
            self.assertEqual(raw.transfer_options[level], expected)
        raw.step((station, level))
        self.assertEqual(policy(raw, observation, None)[0], 0)

    def test_observed_travel_minutes_exclude_service_time(self):
        env = make_env(episode_hours=1.5, speed_kmh=18, initial_truck_load=0)
        env.reset(seed=1, options={"inventories": [1, 1]})
        env.step((1, env.wait_level))
        self.assertAlmostEqual(env.total_travel_minutes, env.total_distance_driven / 18 * 60)
        self.assertAlmostEqual(env.current_time_hours * 60 - env.total_travel_minutes, env.decision_minutes)



if __name__ == "__main__":
    unittest.main()
