# Deep Q-Network on the 2026 replay

The DQN policy uses the candidate wrapper, original reward and base observation from the selected PPO variant. Action 0 waits and actions 1–5 select a heuristic rank. Each decision refreshes the list. An unavailable rank maps to waiting.

## Reproduce from the repository root

Use Python 3.12 with the dependencies in [the reproduction guide](../README.md). Training writes fresh checkpoints to `results/dqn/`. The evaluation reads those local checkpoints and writes the validation and test episodes there. The tracked summaries in this folder stay unchanged.

```bash
python -m unittest discover -s tests -v
python src/train_dqn.py
python src/eval_dqn.py
python src/summarize_dqn.py
```

Training and evaluation both accept `--seeds 1508` for a single run. To evaluate previously saved checkpoints named `dqn-1508.zip`, `dqn-1509.zip` and `dqn-1510.zip`, use `python src/eval_dqn.py --model-dir PATH`. Summarization requires all three seeds. Checkpoints are generated locally.

## Protocol

Each network trains on 32,768 decisions with seeds 1508, 1509 and 1510. The discount per dispatch is 0.99. The two hidden layers have 64 units each. The replay buffer holds 50,000 transitions. After 1,000 warm-up steps the learner takes one gradient step every four environment steps with batch size 64 and learning rate 0.0001. The target network updates every 1,000 steps. Epsilon decreases from 1.0 to 0.05 over 30% of training. Evaluation takes the highest predicted Q-value.

Validation spans August 16–31, with both inventory conditions. September testing crosses two inventory conditions with five capacity and demand settings, yielding 900 daily records across three seeds. The original simulator checks order accounting and bike conservation. The summary script matches DQN to the existing PPO reference by date, seed, inventory, capacity and demand, then checks the request totals. Training uses one DQN configuration. PPO had a prior two-variant validation comparison. A performance difference cannot be attributed to GAE alone.

## Results

In the standard 30-bike, original-demand case, daily service averaged 81.23% for DQN and 82.64% for PPO. DQN drove 5.41 fewer kilometres and left 47.19 more requests unmet per day. Differences use unrounded means. Service measures successful pickup and first return. Each day and training seed has equal weight.

- [Standard comparison](main_comparison.csv) and [DQN by seed](main_per_seed.csv)
- [Ten conditions](sensitivity.csv), with DQN minus PPO in percentage points
- [All test means](test_summary.csv) and [validation means](validation_summary.csv)

The other policies come from the original [reference results](../reference_results/). The new runs use the same [processed inputs](../data/processed/). Local per-episode files also include the network output counts before fallback to waiting. Small numerical differences can occur across platforms.
