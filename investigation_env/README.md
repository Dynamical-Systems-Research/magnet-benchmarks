# investigation_env

Multi-turn scientific investigation and RL post-training environment inside `magnet-benchmarks`, sharing `rollout_core/` with [`sem_env/`](../sem_env/README.md).

Agents run budgeted virtual experiments, disentangle confounded process logs, and audit raw magnetometry files inside `--network none` Docker containers at `/work` using four tools (`bash`, `read`, `write`, `edit`). The two synthetic jobs use host-side experimental mailboxes while intake and `real/` tasks use static files. Ground truth stays outside `/work`, grading is pure Python, and submitted code (`outputs/predict.py`) executes inside a fresh `--network none` container.

## Scope and Design

`investigation_env` targets RL post-training and failure diagnostics for fast open-weight and Flash models rather than frontier-ceiling evaluation. The intake gate and two core jobs are procedurally generated from arbitrary `--base-seed` values (train on disjoint seeds outside the logged evaluation seeds) across distinct domain, noise, and budget presets (open Styles `A` and `B`, plus an optional user-supplied Style `C` holdout loaded via env var). All synthetic tasks are verified in `pytest` by oracle-free reference solvers (using only workspace inputs and mailbox responses, scoring `1.0` on intake and mechanism discovery and `>= 15/20` on stochastic qualification) and zero-score naive baselines. A deterministic trace miner (`trace_miner.py`) packages failed episodes into standalone grader-regression bundles (inputs, prompt, and passing/failing outputs, written outside git by default so private traces are never committed) and computes paired bootstrap diffs across runs.

## Task Layout

One procedural intake gate (`prerequisite`), two procedural synthetic core jobs (`job`), and three single-instance `real/` transfer checks (`1` seed each) built from one public two-specimen Cornell MPMS-3 campaign (`data/` and `validation/cornell/`).

| Slug | Tier | Turn cap | Deliverable | What it tests |
|---|---|---:|---|---|
| `intake/filter-instrument-stream` | `prerequisite` | 60 | `outputs/answer.json` | Filter glitches, duplicate logger blocks, and sweep turnarounds across three raw streams |
| `investigation/closed-loop-qualification` | `job` | 180 | `outputs/decision.json` | Qualify or restrict a 144-route interacting process (balanced feasible and infeasible strata in expectation) under a deceptive prior and unknown lot variance, reporting a decision and estimated 3-specimen batch pass probability |
| `investigation/discover-response-mechanism` | `job` | 140 | `outputs/predict.py` | Break observational confounding with budgeted prospective interventions while `x1`/`x2`/`x3` column roles shuffle per seed (graded by variance-reduction skill on 45 hidden points) |
| `real/adjudicate-loops` | `real_eval` | 150 | `outputs/adjudication.json` | Adjudicate pre-registered forecasts across six raw loops when one specimen's density is unmeasured |
| `real/diagnose-anomaly` | `real_eval` | 120 | `outputs/diagnosis.json` | Diagnose a silent descending-loop parser bug from raw magnetometry data and recover clean metrics |
| `real/forecast-transfer` | `real_eval` | 140 | `outputs/forecasts.csv` | Forecast calibrated 90% intervals for 18 held-out post-anneal measurements |

## Baseline Results

![Score vs token budget](results/baseline_overview.png)

### Paired Zero-Shot Sweep (`high` reasoning, `temperature = 0.6`)

All three models ran the exact same `116` episodes (`0` infrastructure errors), split equally across Styles `A` and `B` for `4` intake instances x `2` rollouts, `16` balanced qualification instances (`8` feasible, `8` infeasible) x `4`, and `8` post-shuffle mechanism instances x `4`, plus the `3` single-seed `real/` instances x `4`. `Core Mean` is the equal-task average of the two synthetic job `mean` scores, where passing scores `1.0` and failing runs receive up to `0.35` partial credit above naive baselines. Binary pass metrics report single-rollout (`p@1`), any-of-four (`p@4`), and all-four (`p^4`) rates; `Feas / Infeas` splits qualification `p@1` by true feasibility (naive always-restrict scores `0.00` because restriction requires replicated full-test, non-screening evidence on one of the top-10 true routes). `Core p50 turns / out tok` pools all `96` core episodes, with output tokens including reasoning tokens across all turns. Full logs, per-style scorecards, and seed lists live in [`results/`](results/) (compare any two runs with 90% seed-clustered bootstrap CIs via `trace_miner.py diff`).

| Model | Core Mean | Intake `p@1` | Qualification (`mean` / `p@1` / `p@4` / `p^4`) | Feas / Infeas (`p@1`) | Mechanism (`mean` / `p@1` / `p@4` / `p^4`) | Real `p@1` (`adj` / `diag` / `fcst`) | Core p50 turns / out tok |
|---|---:|---:|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` | 0.259 | 1.000 | `0.508` / `0.484` / `0.875` / `0.125` | `0.281` / `0.688` | `0.010` / `0.000` / `0.000` / `0.000` | `0.50` / `0.75` / `0.00` | 22 / 28k |
| `deepseek/deepseek-v4.1-flash-1214` | 0.330 | 1.000 | `0.464` / `0.438` / `0.750` / `0.188` | `0.188` / `0.688` | `0.196` / `0.156` / `0.500` / `0.000` | `1.00` / `1.00` / `1.00` | 30 / 40k |
| `mistralai/mistral-5-flash` | 0.477 | 1.000 | `0.535` / `0.516` / `0.875` / `0.188` | `0.281` / `0.750` | `0.418` / `0.344` / `0.625` / `0.125` | `1.00` / `1.00` / `0.75` | 36 / 30k |

### Partial Frontier Check (Unpaired, Kept Off Plot)

An earlier partial check of `google/gemini-4-neon` on Styles `A` and `B` (`k = 2`, `high` reasoning, `temperature = 0.6`, `0` infrastructure errors, `26` episodes total, `48` median turns / `79k` median output tokens pooled across its `16` core episodes, saved in [`results/gemini_4_neon/`](results/gemini_4_neon/)) scored `1.000` on intake (`n = 4`), `0.875` `p@1` (`p^2 = 0.75`) on four feasible qualification seeds (`n = 8`, infeasible lots untested), `1.000` on mechanism discovery before per-seed `x1`/`x2`/`x3` role shuffling was added (`n = 8`), and `1.00` across the three `real/` checks (`n = 6`).

### Diagnostic Notes

- **Qualification RL signal and failure mode.** All three models show wide exploration reach (`p@4` of `0.75` to `0.88`) alongside low reliability (`p^4` of `0.13` to `0.19`). Local one-lever search near the deceptive prior often still reaches a top-10 true route and replicates its failure on infeasible lots (`0.69` to `0.75` `p@1`), but misses the narrow shifted qualifying region on feasible lots (`0.19` to `0.28` `p@1`), causing false restrictions on `66%` to `78%` of feasible lots and mean absolute errors of `0.32` to `0.37` on estimated 3-specimen batch pass probability despite citing valid mailbox specimen IDs (`95%` to `100%`).
- **Mechanism discovery headroom and cold-start floor.** `deepseek-v4.1-flash` and `mistral-5-flash` passed when they ran full-rank prospective interior designs (`p@4` of `0.50` and `0.63`), whereas `qwen4-35b-a3b` spent its budget assaying archived runs (`0/32` pass, `0.010` mean even with current partial credit, requiring denser shaping or SFT warm-start).
- **Synthetic-to-real transfer checks.** Because `deepseek-v4.1-flash` (`1.00 / 1.00 / 1.00`) and `mistral-5-flash` (`1.00 / 1.00 / 0.75` across `adj / diag / fcst`) are already near ceiling on the three public `real/` cases, those cases serve mainly as synthetic-to-real anti-overfitting gates (excluded from synthetic RL training, with positive headroom remaining for smaller open-weight models like `qwen4-35b-a3b`).
- **Optional live-swarm probe.** Paired on `8` qualification seeds (`4` Style `A` plus `4` Style `B`, hashing to `7` feasible and `1` infeasible; `n = 32` rollouts, same `high` reasoning / `temperature = 0.6` settings, saved in [`results/qwen4_35b_a3b_live_swarm/`](results/qwen4_35b_a3b_live_swarm/)) within the same total lab budget (70/30 Proposer/Challenger split), a three-stage Proposer-Challenger-Synthesizer protocol (`live_swarm.py`) lowered `qwen4-35b-a3b` `p@1` from `0.250` to `0.063` (90% seed-clustered bootstrap CI from `trace_miner.py diff` `[-0.281, -0.094]`) and increased mean total turns across all three stages from `19.9` to `49.7`.

## Quick Start

Run from the `magnet-benchmarks` repository root (`export OPENROUTER_API_KEY=...`, or pass `--base-url` for SGLang or vLLM). `env_runner` defaults to `--reasoning-effort high --temperature 0.6`. Reproduce the `116`-episode sweep per task and style via `--tasks <slug> --seeds <id1,id2,...>` using the seeds recorded in `results/*/synth_episodes.jsonl` and `real_episodes.jsonl` (or `--tasks prereq` and `--tasks real_eval`).

```bash
pip install -e ".[dev,investigation-env]"
OMP_NUM_THREADS=1 pytest -q investigation_env/tests
# Build the shared container image used by sem_env and investigation_env
docker build -t sem-env:latest -f sem_env/Dockerfile sem_env

# Small example core run (4 seeds per task on Style A)
python -m investigation_env.env_runner \
  --model mistralai/mistral-5-flash \
  --tasks core --seeds-per-task 4 --rollouts 4 --base-seed 9000 --style A \
  --concurrency 6 --sandbox docker \
  --out-jsonl runs/core_a.jsonl --trajectories-dir runs/traj_a

python -m investigation_env.scorecard runs/core_a.jsonl \
  --out-json runs/scorecard.json --out-csv runs/scorecard.csv
```

Export failed episodes into standalone grader-regression bundles (re-gradable with `grade_instance`), compute paired bootstrap diffs, or run optional multi-worker protocols.

```bash
python -m investigation_env.trace_miner mine runs/core_a.jsonl --out runs/mined.json
python -m investigation_env.trace_miner package runs/mined.json --out-dir /path/outside/git/sealed_mined
python -m investigation_env.trace_miner diff baseline/synth_episodes.jsonl candidate/synth_episodes.jsonl
python -m investigation_env.live_swarm --protocol swarm/live-cross-challenge --task investigation/closed-loop-qualification --seed 9100 --model qwen/qwen4-35b-a3b --out-jsonl runs/swarm.jsonl
```

## Navigation

| Document | Contents |
|---|---|
| [`TRAINER_CONTRACT.md`](TRAINER_CONTRACT.md) | `InvestigationEnv` API, sandbox guarantees, reward contract, and telemetry schema |
| [`GUIDE.md`](GUIDE.md) | Workspace layout and experimental mailbox protocol staged inside `/work` |
| [`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md) | Public Cornell MPMS-3 split, allow-list staging, and external holdout rules |
| [`results/`](results/) | Baseline scorecards, episode logs, plotting script, and live-swarm comparison |
