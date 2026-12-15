# Bike Share Toronto rebalancing

This local research project compares a truck dispatch PPO policy with no dispatch, uniform random dispatch, a forecast-based greedy rule, and random selection from ranked candidates.

## Deep Q-Network comparison (2026)

See the [DQN experiment](reproduction/dqn/README.md) for training, evaluation and results across three seeds and ten scenarios. On the standard September replay, DQN served 81.23% of requests and PPO served 82.64%.

## Open and run locally

Open this repository folder in Visual Studio Code. The workspace selects `.venv/bin/python`. Use **Tasks: Run Task** to prepare data, verify the simulator, replay baselines, or run the PPO ablations.

For a fresh macOS or Linux environment, run the following from the repository root with Python 3.13.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Extract the July, August and September 2025 CSVs from the [Toronto Open Data 2025 ridership archive](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/) into `data/`. The station registry is included. The raw files, processed datasets, checkpoints, and results stay local.

```bash
.venv/bin/python src/data.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/test_ppo.py --split validation
.venv/bin/python src/train_ppo.py --variant candidate --steps 2048
.venv/bin/python src/run_experiments.py --steps 32768
```

Evaluate one checkpoint with `src/test_ppo.py --model models/candidate-1508-2048.zip --variant candidate`. Use a different `--output` directory for an independent run. The experiment runner writes `results/per_episode.csv`, `results/summary.csv`, and `results/paired_vs_greedy.csv`. The episode table includes seeds and dates. Checkpoints are named by variant, training seed, and rollout budget.

## Data, simulation and evaluation

- July 1–August 15 provides training trips, the 50 busiest stations, weekday/hour demand rates, and empirical ride durations. August 16–31 is the validation period and September is the test period. Replay uses observed timestamps and durations for trips within the selected stations. These recorded rides serve as simulated requests.
- A generated training day samples departures within each hour from its fitted Poisson rate. The simulator schedules return events only after successful pickups. A full dock counts as a failed first return and the rider retries at the same station every five minutes. The bike stays in transit while waiting. Dispatch stops at 24 hours. The first attempted returns of the day's pickups are settled after midnight when needed. Each replay day starts with its own initial inventory.
- Historical start-of-day bike counts were unavailable for this run. Standard scenarios draw station-level inventories around a shared network fill level. The imbalanced scenarios draw a wider spread of station inventories. Every policy receives the same starting inventories and order sequence for each date and scenario.
- Service rate is the fraction of requests with a successful pickup and first return. Reports include missed pickups, missed first returns, kilometers, total bikes moved, and pending bikes at settlement. The main comparisons use unmet requests and kilometers together.

## PPO ablations

| Variant | Action space | Candidate features | Reward | Clock |
|---|---|---|---|---|
| `original` | Any station and transfer level | Base observation | Completed minus twice unmet minus dispatch cost | Dispatch duration |
| `candidate` | Wait or one of up to five ranked moves | Base observation | Same as original | Dispatch duration |
| `features` | Same candidates | ETA, inventory, docks, predicted flows, transfer, distance and score | Same as original | Dispatch duration |
| `unmet` | Same candidates | Same features | Minus three times unmet minus dispatch cost | Dispatch duration |
| `fixed-clock` | Same candidates | Same features | Same as unmet | 15-minute ticks |

Greedy takes the first ranked move, and Candidate Random samples valid ranks plus waiting. At fixed time intervals, an active truck job advances until travel and service finish. The experiment evaluates corresponding baselines for each clock. The default run uses 32,768 steps each for training seeds 1508, 1509 and 1510, then replays paired validation and test days under both inventory scenarios.

## Final 2026 proposal run

Download the [official 2026 Toronto ridership archive](https://opendata.toronto.ca/toronto.parking.authority/bike-share-toronto-ridership-data/bikeshare-ridership-2026.zip) into `datasets/2026/`. In VS Code, run **Bike Share: Prepare 2026 proposal data** and then **Bike Share: Run 2026 proposal experiments**. The same commands are available in the terminal.

```bash
.venv/bin/python src/data.py \
  --trip-archive datasets/2026/bikeshare-ridership-2026.zip \
  --output-dir datasets/2026/processed --start 2026-07-01 \
  --train-end 2026-08-16 --validation-end 2026-09-01 --end 2026-10-01
.venv/bin/python src/run_proposal.py --reuse-checkpoints
```

The 2026 run uses July 1–August 15 for training, August 16–31 for validation, and September 1–30 for the held-out replay. The two PPO variants include each station's normalized capacity as a separate observation feature. Validation selects the variant with the lowest average unmet demand across dates, initial inventory scenarios and training seeds. Average kilometres break ties. All three checkpoints for that variant are evaluated on September.

The fixed route is a nearest-unvisited cycle from station 0 over the 50 training-selected stations. The same cycle and thresholds apply to every replay day. At dispatch, if the next station is outside the 40–60% occupancy band, the rule requests the legal transfer level closest to half full. The truck starts with 7 bikes at all capacities so that total starting fleet size is comparable in the 15-, 30- and 45-bike experiments.

Demand sensitivity uses 0.75×, 1× and 1.25× the empirical replay volume. Reduced demand uses a seeded subset. Increased demand adds seeded copies of historical requests with their original departure times, routes and durations. Each sensitivity comparison varies one parameter at a time and evaluates the frozen PPO checkpoints under the same order sequence and starting inventory as the baselines.

The formal runs write `test_summary.csv`, `test_per_episode.csv`, `paired_vs_fixed_route.csv`, `sensitivity_summary.csv`, `validation_selection.csv`, `fixed_route.csv` and `run_config.json` in `results/2026/`. The metrics include service rate, missed pickups, failed first returns, empty-or-full station-hours, and truck travel distance and minutes. The 2025 development outputs are in the original directories.
