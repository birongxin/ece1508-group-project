"""Regression checks for the 2026 candidate DQN comparison."""

import csv
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parents[1] / "reproduction" / "dqn"


def read_rows(name):
    with (RESULTS / name).open(newline="") as source:
        return list(csv.DictReader(source))


class DQNResults(unittest.TestCase):
    def test_seed_means_and_failures(self):
        seeds = read_rows("main_per_seed.csv")
        self.assertCountEqual([r["train_seed"] for r in seeds], ["1508", "1509", "1510"])
        main = next(r for r in read_rows("main_comparison.csv") if r["policy"] == "DQN")
        for field in ("service_rate_pct", "km", "unmet", "pickup_unmet", "return_unmet"):
            self.assertAlmostEqual(sum(float(r[field]) for r in seeds) / len(seeds), float(main[field]))
        for row in seeds:
            self.assertAlmostEqual(
                float(row["pickup_unmet"]) + float(row["return_unmet"]), float(row["unmet"])
            )

    def test_ten_matched_scenarios(self):
        rows = read_rows("sensitivity.csv")
        keys = [(r["inventory"], int(r["truck_capacity"]), float(r["demand_scale"])) for r in rows]
        self.assertCountEqual(
            keys,
            [
                (inv, cap, scale)
                for inv in ("standard", "imbalanced")
                for cap, scale in ((15, 1.0), (30, 1.0), (45, 1.0), (30, 0.75), (30, 1.25))
            ],
        )
        for row in rows:
            self.assertAlmostEqual(
                float(row["DQN"]) - float(row["PPO candidate"]), float(row["DQN_minus_PPO_pp"])
            )
