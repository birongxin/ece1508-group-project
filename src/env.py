from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass
class TruckJob:
    station: int
    requested: int
    arrival_hour: float
    finish_hour: float
    arrived: bool = False


class BikeShareEnv(gym.Env):
    """Simulate truck dispatches and independently scheduled bike-share requests."""

    metadata = {"render_modes": []}

    def __init__(self, stations, od, truck_capacity=30, episode_hours=24,
                 speed_kmh=18, transfer_levels=(-10, -5, 0, 5, 10),
                 demand_scale=1.0, decision_minutes=15, seed=1508,
                 arrival_rates=None, reward_mode="original", tick_minutes=None,
                 inventory_mode="standard", retry_minutes=5, include_station_capacity=False,
                 initial_truck_load=None):
        super().__init__()
        if min(truck_capacity, episode_hours, speed_kmh, decision_minutes, retry_minutes) <= 0:
            raise ValueError("Capacity, horizon, speed, service duration and retry interval must be positive")
        if tick_minutes is not None and tick_minutes <= 0:
            raise ValueError("Tick duration must be positive")
        if demand_scale < 0 or reward_mode not in {"original", "unmet"}:
            raise ValueError("Use nonnegative demand and either original or unmet reward")

        self.stations_df = stations.reset_index(drop=True).copy()
        self.num_stations = len(stations)
        self.station_ids = self.stations_df.station_id.astype(str).tolist()
        self.station_index = {station: index for index, station in enumerate(self.station_ids)}
        self.cap = self.stations_df.capacity.to_numpy(dtype=int)
        if len(self.station_index) != self.num_stations or not len(self.cap) or (self.cap < 1).any():
            raise ValueError("Station IDs must be unique, with positive capacities")

        coordinates = np.radians(self.stations_df[["lat", "lon"]].to_numpy(float))
        lat, lon = coordinates.T
        dlat = lat[:, None] - lat
        dlon = lon[:, None] - lon
        haversine = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon / 2) ** 2
        self.distances_km = 6371 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))

        self.truck_capacity = truck_capacity
        self.initial_truck_load = truck_capacity // 2 if initial_truck_load is None else initial_truck_load
        if not 0 <= self.initial_truck_load <= truck_capacity:
            raise ValueError("Initial truck load must fit the truck")
        self.station_capacity_features = self.cap / self.cap.max() if include_station_capacity else np.empty(0)
        self.episode_hours = episode_hours
        self.truck_speed_kmh = speed_kmh
        self.transfer_options = np.asarray(transfer_levels, dtype=int)
        self.wait_level = self.transfer_options.tolist().index(0)
        self.demand_scale = demand_scale
        self.decision_minutes = decision_minutes
        self.tick_minutes = tick_minutes
        self.retry_hours = retry_minutes / 60
        self.reward_mode = reward_mode
        self.inventory_mode = inventory_mode
        self.initial_seed = seed
        self.action_space = spaces.MultiDiscrete([self.num_stations, len(transfer_levels)])
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (5 * self.num_stations + 6 + len(self.station_capacity_features),), dtype=np.float32
        )
        self._build_profiles(od, arrival_rates)

    def _build_profiles(self, od, arrival_rates):
        self.hourly_origin_rates = np.zeros((7, 24, self.num_stations))
        self.hourly_destination_rates = np.zeros_like(self.hourly_origin_rates)
        routes = {}
        for row in od.itertuples(index=False):
            origin = self.station_index.get(str(row.start_station_id))
            dest = self.station_index.get(str(row.end_station_id))
            rate = row.count * self.demand_scale
            if origin is None or dest is None or rate <= 0:
                continue
            key = int(row.weekday), int(row.hour)
            durations = np.atleast_1d(np.asarray(getattr(row, "duration_hours", 0.25), dtype=float))
            durations = durations[np.isfinite(durations) & (durations > 0)]
            if not durations.size:
                durations = np.array([0.25])
            self.hourly_origin_rates[key][origin] += rate
            if arrival_rates is None:
                self.hourly_destination_rates[key][dest] += rate
            routes.setdefault(key, []).append((origin, dest, durations, rate))

        self.hourly_routes = {}
        for key, entries in routes.items():
            origins, destinations, durations, weights = zip(*entries)
            weights = np.asarray(weights)
            self.hourly_routes[key] = (origins, destinations, durations, weights / weights.sum(), weights.sum())

        if arrival_rates is not None:
            for row in arrival_rates.itertuples(index=False):
                dest = self.station_index.get(str(row.end_station_id))
                if dest is not None:
                    self.hourly_destination_rates[int(row.weekday), int(row.hour), dest] += (
                        row.count * self.demand_scale
                    )

    def hour_key(self, hour):
        day_offset, hour_of_day = divmod(int(hour), 24)
        return (self.start_weekday + day_offset) % 7, hour_of_day

    @property
    def truck_busy(self):
        return self.truck_job is not None

    def _obs(self):
        hour = self.current_time_hours
        key, next_key = self.hour_key(hour), self.hour_key(int(hour) + 1)
        outgoing = self.hourly_origin_rates[key]
        incoming = self.hourly_destination_rates[key]
        upcoming = self.hourly_origin_rates[next_key] + self.hourly_destination_rates[next_key]
        location = np.zeros(self.num_stations)
        location[self.truck_location_idx] = 1
        angle = 2 * np.pi * hour / 24
        remaining = self.truck_job.finish_hour - hour if self.truck_busy else 0
        return np.concatenate([
            self.station_inventories / self.cap,
            outgoing / max(outgoing.max(), 1),
            incoming / max(incoming.max(), 1),
            upcoming / max(upcoming.max(), 1),
            location,
            [self.current_truck_load / self.truck_capacity, np.sin(angle), np.cos(angle),
             hour / self.episode_hours, self.truck_busy, remaining / self.episode_hours],
            self.station_capacity_features,
        ]).astype(np.float32)

    def _generate_requests(self):
        requests = []
        for elapsed_hour in range(int(np.ceil(self.episode_hours))):
            profile = self.hourly_routes.get(self.hour_key(elapsed_hour))
            if profile is None:
                continue
            origins, destinations, durations, probabilities, rate = profile
            interval = min(1, self.episode_hours - elapsed_hour)
            size = self.np_random.poisson(rate * interval)
            times = elapsed_hour + np.sort(self.np_random.uniform(0, interval, size))
            indices = self.np_random.choice(len(origins), size, p=probabilities)
            for time, index in zip(times, indices):
                samples = durations[index]
                duration = samples[self.np_random.integers(len(samples))]
                requests.append((time, origins[index], destinations[index], duration))
        return requests

    def reset(self, seed=None, options=None):
        if seed is None and self._np_random is None:
            seed = self.initial_seed
        super().reset(seed=seed)
        options = options or {}
        # Keep inventory randomness independent of demand replay and policy actions.
        inventory_rng = np.random.default_rng(self.np_random.integers(2**63))
        self.start_weekday = options.get("weekday", int(self.np_random.integers(7)))
        if "inventories" in options:
            inventories = np.asarray(options["inventories"], dtype=int)
        else:
            mode = options.get("inventory_mode", self.inventory_mode)
            if mode == "standard":
                fill = inventory_rng.uniform(.3, .7)
                fractions = np.clip(inventory_rng.normal(fill, .14, self.num_stations), .05, .95)
            elif mode == "imbalanced":
                fractions = inventory_rng.beta(.8, .8, size=self.num_stations)
            else:
                raise ValueError(f"Unknown inventory mode: {mode}")
            inventories = np.floor(self.cap * fractions).astype(int)
        if inventories.shape != self.cap.shape or ((inventories < 0) | (inventories > self.cap)).any():
            raise ValueError("Starting inventories must fit every station")
        self.station_inventories = inventories.copy()

        self.requests = options["requests"] if "requests" in options else self._generate_requests()
        self.request_cursor = 0
        self.returns = []
        self.waiting = []
        self.event_id = count()
        self.last_first_return = 0.0
        self.bikes_in_transit = np.zeros(self.num_stations, dtype=int)
        self.current_truck_load = self.initial_truck_load
        self.truck_location_idx = 0
        self.truck_job = None
        self.current_time_hours = 0.0
        self.total_completed_trips = 0
        self.unmet_pickups = 0
        self.unmet_returns = 0
        self.total_distance_driven = 0.0
        self.total_travel_minutes = 0.0
        self.imbalance_count = int(np.count_nonzero((inventories == 0) | (inventories == self.cap)))
        self.imbalance_station_hours = 0.0
        self.imbalance_clock = 0.0
        return self._obs(), {"station_ids": self.station_ids, "scheduled_requests": len(self.requests)}

    @property
    def total_unmet_requests(self):
        return self.unmet_pickups + self.unmet_returns

    def _update_imbalance_time(self, time):
        time = min(time, self.episode_hours)
        self.imbalance_station_hours += (time - self.imbalance_clock) * self.imbalance_count
        self.imbalance_clock = time

    def _change_inventory(self, station, amount, time):
        self._update_imbalance_time(time)
        old = self.station_inventories[station]
        updated = old + amount
        capacity = self.cap[station]
        self.imbalance_count += int(updated == 0 or updated == capacity) - int(old == 0 or old == capacity)
        self.station_inventories[station] = updated

    def _process_requests(self, until, settling=False):
        """Process events on a half-open interval, with returns before tied pickups."""
        while True:
            pickup = self.requests[self.request_cursor][0] if self.request_cursor < len(self.requests) else np.inf
            dropoff = self.returns[0][0] if self.returns else np.inf
            retry = self.waiting[0][0] if self.waiting and not settling else np.inf
            time = min(pickup, dropoff, retry)
            if time >= until:
                break
            if time == dropoff or time == retry:
                first_attempt = time == dropoff
                _, event_id, destination = heappop(self.returns if first_attempt else self.waiting)
                if self.station_inventories[destination] < self.cap[destination]:
                    self._change_inventory(destination, 1, time)
                    self.bikes_in_transit[destination] -= 1
                    self.total_completed_trips += int(first_attempt)
                else:
                    self.unmet_returns += int(first_attempt)
                    heappush(self.waiting, (time + self.retry_hours, event_id, destination))
                continue

            _, origin, destination, duration = self.requests[self.request_cursor]
            self.request_cursor += 1
            if self.station_inventories[origin] == 0:
                self.unmet_pickups += 1
                continue
            self._change_inventory(origin, -1, time)
            self.bikes_in_transit[destination] += 1
            arrival = time + duration
            heappush(self.returns, (arrival, next(self.event_id), destination))
            self.last_first_return = max(self.last_first_return, arrival)

    def _dispatch(self, action):
        station, level = map(int, action)
        arrival = self.current_time_hours + self.distances_km[self.truck_location_idx, station] / self.truck_speed_kmh
        self.truck_job = TruckJob(
            station, int(self.transfer_options[level]), arrival, arrival + self.decision_minutes / 60
        )

    def _transfer(self, job):
        station, requested = job.station, job.requested
        signed = int(np.clip(
            requested,
            -min(self.station_inventories[station], self.truck_capacity - self.current_truck_load),
            min(self.current_truck_load, self.cap[station] - self.station_inventories[station]),
        ))
        self._change_inventory(station, signed, job.arrival_hour)
        self.current_truck_load -= signed
        self.truck_location_idx = station
        job.arrived = True
        return abs(signed), .01 * abs(requested - signed)

    def step(self, action):
        start = self.current_time_hours
        if start >= self.episode_hours:
            raise RuntimeError("Reset the environment before taking another step")
        if not self.truck_busy:
            self._dispatch(action)
        job = self.truck_job
        step_end = job.finish_hour if self.tick_minutes is None else start + self.tick_minutes / 60
        end = min(step_end, self.episode_hours)
        before_completed = self.total_completed_trips
        before_unmet = self.total_unmet_requests

        distance = travel_time = transfer_cost = 0.0
        moved = 0
        if not job.arrived:
            travel_end = min(end, job.arrival_hour)
            travel_time = travel_end - start
            distance = travel_time * self.truck_speed_kmh
            self._process_requests(travel_end)
            if job.arrival_hour <= end and job.arrival_hour < self.episode_hours:
                moved, transfer_cost = self._transfer(job)

        self._process_requests(end)
        self.current_time_hours = end
        self._update_imbalance_time(end)
        terminated = end >= self.episode_hours
        if end >= job.finish_hour or terminated:
            self.truck_job = None
        if terminated:
            # Settle first return attempts for today's pickups after dispatch closes.
            # Full docks have no new departures during settlement, so retries can stay queued.
            settlement_end = np.nextafter(max(self.episode_hours, self.last_first_return), np.inf)
            self._process_requests(settlement_end, settling=True)

        completed = self.total_completed_trips - before_completed
        unmet = self.total_unmet_requests - before_unmet
        self.total_distance_driven += distance
        self.total_travel_minutes += travel_time * 60
        cost = .025 * distance + .0005 * travel_time * 60 + transfer_cost
        service_reward = completed - 2 * unmet if self.reward_mode == "original" else -3 * unmet
        info = {
            "completed_trips": completed,
            "unmet_requests": unmet,
            "distance_km": distance,
            "elapsed_minutes": (end - start) * 60,
            "truck_load": self.current_truck_load,
            "transfer": moved,
            "action_cost": cost,
        }
        if terminated:
            info.update(
                episode_completed=self.total_completed_trips, episode_unmet=self.total_unmet_requests,
                distance_total_km=self.total_distance_driven, travel_minutes=self.total_travel_minutes,
                empty_full_fraction=self.imbalance_station_hours / (self.num_stations * self.episode_hours),
                unsettled_bikes=int(self.bikes_in_transit.sum()),
            )
        return self._obs(), float(service_reward - cost), bool(terminated), False, info


if __name__ == "__main__":
    from experiment import ProjectData, Variant

    env = ProjectData().make_env(Variant())
    try:
        env.reset(seed=1508)
        env.action_space.seed(1508)
        done = False
        while not done:
            _, _, done, _, info = env.step(env.action_space.sample())
        print(info)
    finally:
        env.close()
