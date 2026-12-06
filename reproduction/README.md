# ECE1508 Bike Share Toronto reproduction files

This branch contains the checkpoints and reference outputs for independent evaluation of the 2026 project. Its experiment code is the same as [commit c2a68aa](https://github.com/birongxin/ece1508-group-project/tree/c2a68aa11e23c3a151eead4a929cef4865606525).

## Run the evaluation

Clone this branch and run the following from the repository root with Python 3.12.

```bash
git clone --branch reproduce-2026 https://github.com/birongxin/ece1508-group-project.git
cd ece1508-group-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1
python -m pip install -r reproduction/requirements-replay.txt
python src/run_proposal.py \
  --data-dir reproduction/data/processed \
  --model-dir reproduction/checkpoints \
  --output results/2026-independent \
  --reuse-checkpoints
```

On Linux, use `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1` if you want the same CPU-only PyTorch wheel as the reference run. All six checkpoints are included, so the runner can repeat model selection across both variants and three training seeds without retraining. Verify files from the reproduction folder with `(cd reproduction && shasum -a 256 -c SHA256SUMS)`.

## Compare results

Compare the new output with the CSV and configuration files in `reproduction/reference_results/`. Validation should select the candidate variant with seeds 1508, 1509 and 1510. September service rates for standard inventory round to 82.64% for PPO, 74.38% for Fixed Route and 72.80% for No-op. The sensitivity table covers ten conditions. For numeric checks, use the CSV values and allow for small rounding differences across platforms.

## Data source

City of Toronto, [Bike Share Toronto Ridership Data](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/). The processed inputs cover July through September 2026, with stations selected from the training period. Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/). The archive URL and SHA-256 are recorded in `provenance.json`.
