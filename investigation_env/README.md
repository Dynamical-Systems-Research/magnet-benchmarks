# investigation_env

Three synthetic tasks test data cleaning, experiment selection and mechanism discovery. Three historical checks reuse two measured magnets. For experiments using virtual instruments and manufacturing history, see [Factory Zero investigations](factory/README.md).

Participants work offline inside Docker with four tools (`bash`, `read`, `write`, `edit`). The host manages simulated experiments and scoring. Submitted prediction code runs in a fresh container. [SEM diagnostics](../sem_env/README.md) share the sandbox.

## Tasks

Styles A and B vary noise, glitches, confounding and budget. Use new seeds for development. Style C requires an external source via `INVESTIGATION_ENV_SEALED_STYLE_MODULE`. The [test controls](tests/test_tasks.py) check solvability and weak strategies. The historical transfer control copies archived Direct forecasts from the host, so its score checks the reference calculation only.

| Slug | Tier | Turns | Output | Task |
|---|---|---:|---|---|
| `intake/filter-streams` | `prerequisite` | 60 | `outputs/answer.json` | Reject glitches, duplicates, and turnarounds across 3 raw streams |
| `lab/qualify-process` | `job` | 180 | `outputs/decision.json` | Qualify or restrict a 144-route process under a deceptive prior and unknown lot variance, plus 3-specimen batch pass probability |
| `lab/discover-mechanism` | `job` | 140 | `outputs/predict.py` | Break observational confounding with budgeted interventions across per-seed shuffled `x1`/`x2`/`x3` roles (45 hidden test points) |
| `real/adjudicate-loops` | `real_eval` | 150 | `outputs/adjudication.json` | Reconstruct the six-loop verdict under the original one-specimen density sensitivity check |
| `real/diagnose-anomaly` | `real_eval` | 120 | `outputs/diagnosis.json` | Diagnose a silent descending-loop parser bug from raw data and recover clean metrics |
| `real/forecast-transfer` | `real_eval` | 140 | `outputs/forecasts.csv` | Forecast nominal 90% intervals for 18 correlated values from six public loops |

A successful `discover-mechanism` submission predicts standardized interventions in one simulated world. The host runs the frozen predictor on 45 new inputs and checks its errors against historical fits. It requires three experiments. Each destructive assay consumes one archived sample. Fresh controlled replicates at the same settings remain possible. The grader reports assays and interventions separately. The count alone cannot explain how a predictor succeeded.

For transfer to later production, see [the lot controls](factory/LOTS.md#does-the-history-improve-predictions). They test what historical measurements add when the current inputs are held fixed. Archived episode scores below retain their original grading rules.

## Baselines

![Score vs token budget](results/baseline_overview.png)

### Paired Zero-Shot Sweep (`high` reasoning, `temperature = 0.6`, `0` errors)

- **Episodes (`116` per model).** Split equally across Styles `A` and `B` for `4` intake x `2`, `16` balanced qualification (`8` feasible, `8` infeasible) x `4`, and `8` post-shuffle mechanism x `4`, plus `3` fixed `real/` x `4`.
- **Scoring.** Passing scores `1.0`; failing runs get up to `0.35` partial credit above zero-score naive baselines. `Core Mean` averages the two synthetic job means equally. `p@1`, `p@4`, `p^4` are single, any-of-4, and all-4 pass rates. `Feas / Infeas` splits qualification `p@1` (always-restrict scores `0.00` because restriction requires replicated non-screening full tests on a top-10 true route).
- **Compute.** `Core p50` pools all `96` core episodes; output tokens include reasoning across all turns. Retained episode summaries live in [`results/`](results/).

| Model | Core Mean | Intake `p@1` | `lab/qualify-process` (`mean` / `p@1` / `p@4` / `p^4`) | Feas / Infeas (`p@1`) | `lab/discover-mechanism` (`mean` / `p@1` / `p@4` / `p^4`) | Real `p@1` (`adj` / `diag` / `fcst`) | Core p50 turns / out tok |
|---|---:|---:|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` | 0.259 | 1.000 | `0.508` / `0.484` / `0.875` / `0.125` | `0.281` / `0.688` | `0.010` / `0.000` / `0.000` / `0.000` | `0.50` / `0.75` / `0.00` | 22 / 28k |
| `deepseek/deepseek-v4.1-flash-1214` | 0.330 | 1.000 | `0.464` / `0.438` / `0.750` / `0.188` | `0.188` / `0.688` | `0.196` / `0.156` / `0.500` / `0.000` | `1.00` / `1.00` / `1.00` | 30 / 40k |
| `mistralai/mistral-5-flash` | 0.477 | 1.000 | `0.535` / `0.516` / `0.875` / `0.188` | `0.281` / `0.750` | `0.418` / `0.344` / `0.625` / `0.125` | `1.00` / `1.00` / `0.75` | 36 / 30k |

**Partial frontier check (unpaired, off plot).** An earlier `google/gemini-4-neon` check on Styles `A` and `B` (`k = 2`, `high` reasoning, `temperature = 0.6`, `0` errors, `26` episodes, `48` median turns / `79k` output tokens across `16` core episodes, [`results/gemini_4_neon/`](results/gemini_4_neon/)) scored `1.000` on intake (`n = 4`), `0.875` `p@1` (`p^2 = 0.75`) on four feasible qualification seeds (`n = 8`, infeasible lots untested), `1.000` on mechanism discovery before per-seed role shuffling (`n = 8`), and `1.00` on `real/` (`n = 6`).

### Findings

- **Qualification.** High exploration (`p@4` `0.75` to `0.88`) with low reliability (`p^4` `0.13` to `0.19`). Local one-lever search near the prior still hits top-10 routes on infeasible lots (`0.69` to `0.75` `p@1`) but misses shifted feasible optima (`0.19` to `0.28` `p@1`), falsely restricting `66%` to `78%` of feasible lots. Across all `64` qualification episodes per model, batch-probability MAE stays `0.32` to `0.37` despite `95%` to `100%` valid specimen ID citations.
- **Mechanism discovery.** DeepSeek and Mistral pass when running full-rank interior designs (`p@4` `0.50` and `0.63`), whereas `qwen4-35b-a3b` spends its budget assaying archived runs (`0/32` pass, `0.010` mean even with partial credit).
- **Real checks.** DeepSeek (`1.00 / 1.00 / 1.00`) and Mistral (`1.00 / 1.00 / 0.75` across `adj / diag / fcst`) sit near ceiling on [historical replay](REAL_DATA_BOUNDARY.md). All three tasks reuse the same two specimens. Outcomes are public, so prior exposure is possible. Reserve prospective transfer claims for independent campaigns with predictions frozen before outcomes become available.
- **Swarm probe (`swarm.py`).** Paired on `8` qualification seeds (`4` Style `A` + `4` Style `B`, hashing to `7` feasible / `1` infeasible, `n = 32`, same decoding and total lab budget split `70/30` Proposer/Challenger, [`results/qwen4_35b_a3b_swarm/`](results/qwen4_35b_a3b_swarm/)), a 3-stage Proposer-Challenger-Synthesizer loop dropped `qwen4-35b-a3b` `p@1` from `0.250` to `0.063` (90% seed-clustered bootstrap CI from `traces.py diff` `[-0.281, -0.094]`) and raised mean total turns across all stages from `19.9` to `49.7`.

## Rebuild a scorecard without inference

Run at the root after installing `.[dev,investigation-env,sem-env]`. The scorecard reads the public episode log. For container tests, build the image first. Use a fresh temporary directory outside Git for sealed fixtures.

```bash
out=$(mktemp -d)
base=investigation_env/results/qwen4_35b_a3b/synth
python -m investigation_env.scorecard "${base}_episodes.jsonl" --out-json "$out/scores.json" --out-csv "$out/scores.csv"
cmp "$out/scores.json" "${base}_scorecard.json"
cmp "$out/scores.csv" "${base}_scorecard.csv"
docker build -t sem-env:latest -f sem_env/Dockerfile sem_env
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q investigation_env/tests --basetemp "$out/tests"
```

## Optional live inference

These examples use a model endpoint and may incur charges.

Run from the `magnet-benchmarks` root (`export OPENROUTER_API_KEY=...`, or pass `--base-url` for SGLang/vLLM; defaults `--reasoning-effort high --temperature 0.6`). Exact sweep seeds live in `results/*/*_episodes.jsonl` (pass `--tasks <slug> --seeds <ids>`, `--tasks prereq`, or `--tasks real_eval`).

```bash
# Example core sweep (4 seeds per job, Style A)
python -m investigation_env.env_runner --model mistralai/mistral-5-flash \
  --tasks core --seeds-per-task 4 --rollouts 4 --base-seed 9000 --style A \
  --concurrency 6 --sandbox docker --out-jsonl runs/core.jsonl --trajectories-dir runs/traj
python -m investigation_env.scorecard runs/core.jsonl --out-json runs/sc.json --out-csv runs/sc.csv

# Analyze failures, package regression bundles outside git, diff runs, or run swarm eval
python -m investigation_env.traces analyze runs/core.jsonl --out runs/analysis.json
python -m investigation_env.traces package runs/analysis.json --out-dir /path/outside/git/sealed_bundles
python -m investigation_env.traces diff a/synth_episodes.jsonl b/synth_episodes.jsonl
python -m investigation_env.swarm --protocol swarm/cross-challenge --task lab/qualify-process --seed 9100 --model qwen/qwen4-35b-a3b --out-jsonl runs/swarm.jsonl
```

## Docs

| File | Contents |
|---|---|
| [`TRAINER_CONTRACT.md`](TRAINER_CONTRACT.md) | `InvestigationEnv` API, sandbox rules, rewards, and telemetry schema |
| [`GUIDE.md`](GUIDE.md) | `/work` layout and lab request protocol staged inside containers |
| [`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md) | Public MPMS-3 split, allow-list staging, and external holdout rules |
| [`results/`](results/) | Baseline logs, scorecards, plotting script, and swarm comparison |
