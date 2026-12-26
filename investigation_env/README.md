# investigation_env

Multi-turn scientific investigation and RL post-training environment sharing `rollout_core/` and `sem-env:latest` with [`sem_env/`](../sem_env/README.md).

Built for RL post-training and failure diagnostics on fast open-weight and Flash models rather than frontier-ceiling leaderboards. Episodes run in `--network none` Docker containers at `/work` with four tools (`bash`, `read`, `write`, `edit`), pure-Python grading with hidden truth outside `/work`, a host-side lab interface for the two synthetic jobs, and fresh-container execution for submitted code (`outputs/predict.py`).

## Tasks

Three procedural synthetic tasks accept arbitrary `--base-seed` values across open Styles `A` and `B` plus an optional external Style `C` holdout loaded via `INVESTIGATION_ENV_SEALED_STYLE_MODULE` (styles vary domain pack, noise scale, glitch rate, confounding strength, and experimental budget; train on disjoint seeds outside `results/`). Three single-seed `real/` checks draw from the public two-specimen blind MPMS-3 campaign (`data/` and `validation/mpms3/`). Oracle-free solvers (`1.0` on intake and mechanism, `>= 15/20` on stochastic qualification) and zero-score naive baselines are verified in `pytest`.

| Slug | Tier | Turns | Output | Task |
|---|---|---:|---|---|
| `intake/filter-streams` | `prerequisite` | 60 | `outputs/answer.json` | Reject glitches, duplicates, and turnarounds across 3 raw streams |
| `lab/qualify-process` | `job` | 180 | `outputs/decision.json` | Qualify or restrict a 144-route process under a deceptive prior and unknown lot variance, plus 3-specimen batch pass probability |
| `lab/discover-mechanism` | `job` | 140 | `outputs/predict.py` | Break observational confounding with budgeted interventions across per-seed shuffled `x1`/`x2`/`x3` roles (45 hidden test points) |
| `real/adjudicate-loops` | `real_eval` | 150 | `outputs/adjudication.json` | Adjudicate pre-registered forecasts across 6 raw loops with one unmeasured specimen density |
| `real/diagnose-anomaly` | `real_eval` | 120 | `outputs/diagnosis.json` | Diagnose a silent descending-loop parser bug from raw data and recover clean metrics |
| `real/forecast-transfer` | `real_eval` | 140 | `outputs/forecasts.csv` | Forecast calibrated 90% intervals for 18 held-out post-anneal measurements |

## Baselines

![Score vs token budget](results/baseline_overview.png)

### Paired Zero-Shot Sweep (`high` reasoning, `temperature = 0.6`, `0` errors)

- **Episodes (`116` per model).** Split equally across Styles `A` and `B` for `4` intake x `2`, `16` balanced qualification (`8` feasible, `8` infeasible) x `4`, and `8` post-shuffle mechanism x `4`, plus `3` fixed `real/` x `4`.
- **Scoring.** Passing scores `1.0`; failing runs get up to `0.35` partial credit above zero-score naive baselines. `Core Mean` averages the two synthetic job means equally. `p@1`, `p@4`, `p^4` are single, any-of-4, and all-4 pass rates. `Feas / Infeas` splits qualification `p@1` (always-restrict scores `0.00` because restriction requires replicated non-screening full tests on a top-10 true route).
- **Compute.** `Core p50` pools all `96` core episodes; output tokens include reasoning across all turns. Full logs live in [`results/`](results/).

| Model | Core Mean | Intake `p@1` | `lab/qualify-process` (`mean` / `p@1` / `p@4` / `p^4`) | Feas / Infeas (`p@1`) | `lab/discover-mechanism` (`mean` / `p@1` / `p@4` / `p^4`) | Real `p@1` (`adj` / `diag` / `fcst`) | Core p50 turns / out tok |
|---|---:|---:|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` | 0.259 | 1.000 | `0.508` / `0.484` / `0.875` / `0.125` | `0.281` / `0.688` | `0.010` / `0.000` / `0.000` / `0.000` | `0.50` / `0.75` / `0.00` | 22 / 28k |
| `deepseek/deepseek-v4.1-flash-1214` | 0.330 | 1.000 | `0.464` / `0.438` / `0.750` / `0.188` | `0.188` / `0.688` | `0.196` / `0.156` / `0.500` / `0.000` | `1.00` / `1.00` / `1.00` | 30 / 40k |
| `mistralai/mistral-5-flash` | 0.477 | 1.000 | `0.535` / `0.516` / `0.875` / `0.188` | `0.281` / `0.750` | `0.418` / `0.344` / `0.625` / `0.125` | `1.00` / `1.00` / `0.75` | 36 / 30k |

**Partial frontier check (unpaired, off plot).** An earlier `google/gemini-4-neon` check on Styles `A` and `B` (`k = 2`, `high` reasoning, `temperature = 0.6`, `0` errors, `26` episodes, `48` median turns / `79k` output tokens across `16` core episodes, [`results/gemini_4_neon/`](results/gemini_4_neon/)) scored `1.000` on intake (`n = 4`), `0.875` `p@1` (`p^2 = 0.75`) on four feasible qualification seeds (`n = 8`, infeasible lots untested), `1.000` on mechanism discovery before per-seed role shuffling (`n = 8`), and `1.00` on `real/` (`n = 6`).

### Findings

- **Qualification.** High exploration (`p@4` `0.75` to `0.88`) with low reliability (`p^4` `0.13` to `0.19`). Local one-lever search near the prior still hits top-10 routes on infeasible lots (`0.69` to `0.75` `p@1`) but misses shifted feasible optima (`0.19` to `0.28` `p@1`), falsely restricting `66%` to `78%` of feasible lots. Across all `64` qualification episodes per model, batch-probability MAE stays `0.32` to `0.37` despite `95%` to `100%` valid specimen ID citations.
- **Mechanism discovery.** DeepSeek and Mistral pass when running full-rank interior designs (`p@4` `0.50` and `0.63`), whereas `qwen4-35b-a3b` spends its budget assaying archived runs (`0/32` pass, `0.010` mean even with partial credit, needing denser shaping or SFT warm-start).
- **Real checks.** DeepSeek (`1.00 / 1.00 / 1.00`) and Mistral (`1.00 / 1.00 / 0.75` across `adj / diag / fcst`) sit near ceiling, so `real/` serves as a synthetic-to-real anti-overfitting gate (excluded from RL training, with headroom remaining on smaller open-weight models like `qwen4-35b-a3b`).
- **Swarm probe (`swarm.py`).** Paired on `8` qualification seeds (`4` Style `A` + `4` Style `B`, hashing to `7` feasible / `1` infeasible, `n = 32`, same decoding and total lab budget split `70/30` Proposer/Challenger, [`results/qwen4_35b_a3b_swarm/`](results/qwen4_35b_a3b_swarm/)), a 3-stage Proposer-Challenger-Synthesizer loop dropped `qwen4-35b-a3b` `p@1` from `0.250` to `0.063` (90% seed-clustered bootstrap CI from `traces.py diff` `[-0.281, -0.094]`) and raised mean total turns across all stages from `19.9` to `49.7`.

## Quick Start

Run from the `magnet-benchmarks` root (`export OPENROUTER_API_KEY=...`, or pass `--base-url` for SGLang/vLLM; defaults `--reasoning-effort high --temperature 0.6`). Exact sweep seeds live in `results/*/*_episodes.jsonl` (pass `--tasks <slug> --seeds <ids>`, `--tasks prereq`, or `--tasks real_eval`).

```bash
pip install -e ".[dev,investigation-env]"
OMP_NUM_THREADS=1 pytest -q investigation_env/tests
docker build -t sem-env:latest -f sem_env/Dockerfile sem_env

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
