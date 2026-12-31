# sem_env

[![Characterization Skills](https://img.shields.io/badge/Blog-Scientist--Steered_Characterization_Skills-2563EB?style=flat-square)](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills)
[![SEM Dataset](https://img.shields.io/badge/HF_Dataset-magnet--benchmarks--sem-0D9488?style=flat-square)](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem)
[![License](https://img.shields.io/badge/License-Apache_2.0_%2F_CC_BY_4.0-475569?style=flat-square)](../LICENSE)

Multi-turn multimodal evaluation and RL environment for scanning electron microscopy (SEM) microstructure characterization inside `magnet-benchmarks`.

`sem_env` turns our open [characterization workflow](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) ([`SKILL.md`](../skills/sem-grain-mapping/SKILL.md) and [`RUBRIC.md`](../skills/sem-grain-mapping/RUBRIC.md)) into 28 deterministically graded multi-turn tasks, backed by a 2.5D faceted synthetic simulator and 154 real CC BY 4.0 micrographs from [`Dynamical-Systems/magnet-benchmarks-sem`](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem).

[Material qualification](../investigation_env/factory/QUALIFICATION.md) uses the same image generator to test what a grain measurement changes.

![Score vs token budget](results/baseline_overview.png)

Each row describes a recorded model and harness. The synthetic score uses Style A (`base_seed=3000`). Core 20 `p@1` counts episodes scoring at least 0.80. On real images (`base_seed=6000`), the grader checks physical consistency and abstention. No dense reference masks exist. Pair 2 varies by run, and the two tables use different tools and repetition counts. Compare only matched conditions.

The [episode logs](results/) contain the retained attempts. Two synthetic scorecards also include superseded attempts in gross spend. The [reconstruction below](#rebuild-historical-spend) accounts for those attempts without scoring them twice.

### Native CLI (`n=2` per core task, `high` reasoning)

| Model | `job` (8) | `skill` (12) | Core 20 (`p@1`) | Calibration (8) | Core p50 turns / out tok | Core mean wall | Real `SEM-038/036` | Real `SEM-043/041` |
|---|---|---|---|---|---|---|---|---|
| `gemini-4-neon` | **0.880** | **0.973** | **0.935** (`0.82`) | 8 / 8 | 34 / 46k | 506 s | 1.00 | 1.00 |
| `gpt-6.2-sol` | 0.827 | 0.957 | 0.905 (`0.75`) | 8 / 8 | 19 / 18k | 514 s | 1.00 | 1.00 |
| `claude-sonnet-5-5` | 0.671 | 0.740 | 0.712 (`0.53`) | 8 / 8 | 26 / 13k | 185 s | 0.15 | 1.00 |

### Sandboxed four-tool loop (`n=4` per task, `high` reasoning)

| Model | `job` (8) | `skill` (12) | Core 20 (`p@1`) | Calibration (8) | Core p50 turns / out tok | Core mean wall | Real `SEM-038/036` | Real pair 2 |
|---|---|---|---|---|---|---|---|---|
| `muse-glimmer-1.5` | **0.527** | 0.703 | 0.633 (`0.38`) | 8 / 8 | 57 / **21k** | 551 s | **1.00** | 0.18 (`043/041`) |
| `deepseek-v4.1-flash` | 0.518 | 0.731 | **0.645** (`0.46`) | 8 / 8 | 58 / 39k | 878 s | 0.19 | 0.15 (`046/047`) |
| `mistral-5-flash` | 0.412 | **0.744** | 0.611 (`0.49`) | 8 / 8 | 58 / 24k | 1105 s | **1.00** | 0.18 (`046/047`) |
| `qwen4-35b-a3b` | 0.409 | 0.705 | 0.587 (`0.38`) | 8 / 8 | 53 / 33k | 363 s | 0.47 | 0.17 (`046/047`) |
| `inkling-2-mini` | 0.093 | 0.430 | 0.295 (`0.17`) | 7 / 8 | 60 / 26k | 377 s | 0.18 | 0.00 (`046/047`) |

## How It Works

- **Isolated long-horizon sandbox.** Episodes run in `--network none` Docker containers at `/work` with four tools (`bash`, `read`, `write`, `edit`) and [`GUIDE.md`](GUIDE.md), spanning 30 to 180 turns and 0 to 80+ images. The reference four-tool loop handles message assembly, image pruning, and a 230k context compaction ceiling; custom trainers wrap `SemEnv` directly.
- **Deterministic grading.** Pure Python checks grade calibration, exclusions, grain boundaries, porous Hilliard line-intercept consistency, cross-scale agreement, and flat-control abstention while keeping ground truth outside `/work`.
- **Synthetic-to-real split.** Use synthetic styles A and B for development. A separate Style C requires an external source. The 154 released micrographs split by specimen into 60 plumbing and 94 evaluation frames ([`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md)).

## Task Layout

Use **Core 20** (`--tasks core`, `8` `job` plus `12` `skill` tasks) for capability benchmarking and RL training, and `--tasks prereq` for the 8 calibration checks. Full definitions live in [`tasks.py`](tasks.py).

| Capability tier | Preset | Tasks | Turn caps | What it tests |
|---|---|---|---|---|
| `job` | `--tasks job` | 8 | 80 to 180 | Full-frame fracture mapping (`clean`, `mixed`, `detector-pair`, `specimen-two-field`), full review, and guided or unprompted repair under false peer critiques |
| `skill` | `--tasks skill` | 12 | 45 to 60 | Visual seam discrimination (`5` tasks), Hilliard line-intercepts, report consistency auditing, and mask error detection (`split`, `merged`, `exclusions`, `fine-grains`, `accept-or-reject`) |
| `prerequisite` | `--tasks prereq` | 8 | 30 to 80 | Scale-bar reading, metadata conflicts, surface triage, overlap grouping, detector registration, size stats, narrow-field weighting, and flat abstention |

## Quick Start

```bash
pip install -e ".[dev,sem-env]"
docker build -t sem-env:latest -f sem_env/Dockerfile sem_env
python -m pytest -q sem_env/tests
```

### Rebuild historical spend

DeepSeek had five superseded attempts (0.239621 USD) and Mistral had thirteen (0.767705 USD). The original gross totals of 2.6315 and 4.8248 USD include those attempts. The 112 retained episodes per model cost 2.391859 and 4.057131 USD respectively. These are recorded run costs, without independent billing verification.

Each `synth_superseded_costs.jsonl` contains only the attempt keys and costs recovered from the original run log. Prepend it **once** to the matching retained file. The existing scorer sums all costs and selects the last successful record per key. Keep these rows out of any measurement of scientific performance. With the retained file alone, the cost is for the retained episodes only.

```bash
set -eu
out=$(mktemp -d)
for model in deepseek_v41_flash mistral_5_flash; do
  base="sem_env/results/$model/synth"
  cat "${base}_superseded_costs.jsonl" "${base}_episodes.jsonl" > "$out/$model.jsonl"
  python -m sem_env.scorecard "$out/$model.jsonl" --out-json "$out/$model.json" --out-csv "$out/$model.csv"
  cmp "$out/$model.csv" "${base}_scorecard.csv"
  cmp "$out/$model.json" "${base}_scorecard.json"
done
```

### Optional live inference

The following examples send requests to a model provider and may incur charges.

```bash
# Run Core 20 synthetic sweep against OpenRouter, SGLang, or vLLM (--base-url)
python -m sem_env.env_runner --model qwen/qwen4-35b-a3b --tasks core --seeds-per-task 2 --rollouts 2 --base-seed 3000 --out-jsonl runs/episodes.jsonl
python -m sem_env.scorecard runs/episodes.jsonl --out-json runs/scorecard.json --out-csv runs/scorecard.csv

# Run real_eval transfer check (fetch public dataset via releases/sem/README.md; override path with MAGNET_SEM_CACHE_DIR)
python -m sem_env.env_runner --model qwen/qwen4-35b-a3b --tasks intake/read-data-bar,intake/triage-surface,intake/find-overlapping-fields,mapping/abstain-on-flat-control,mapping/specimen-two-field --seeds-per-task 2 --base-seed 6000 --use-real --real-split real_eval --out-jsonl runs/real.jsonl
```

Wrap `SemEnv` directly from any serving stack (SGLang, vLLM) or RL trainer, using `run_openrouter_episode` in [`env_runner.py`](env_runner.py) as the reference loop.

```python
from sem_env.env_runner import SemEnv

env = SemEnv(task="mapping/fracture-mixed", seed=3000, style="A", sandbox_mode="docker")
init = env.reset()  # messages, tools, turn_cap
step_out = env.step({"name": "read", "arguments": {"path": "GUIDE.md"}})
result = env.grade()  # score in [0, 1], passed, hard_fails, parts, tags
env.close()
```

## Reporting

- Report `job_mean_score` (8 tasks) and `core_mean_score` (Core 20) from `scorecard.py`, separated by harness block.
- Keep `real_eval` separate from synthetic scores and report it by micrograph pair.
- State seeds, style, harness, and episode counts alongside median turns, output tokens, and wallclock.

## Navigation

| Document | Contents |
|---|---|
| [`TRAINER_CONTRACT.md`](TRAINER_CONTRACT.md) | `SemEnv` API, horizon and capability tiers, reward formulas, and `episodes.jsonl` schema |
| [`GUIDE.md`](GUIDE.md) | Plain microscopy instructions and `summary.json` schema staged inside `/work` |
| [`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md) | Public real-micrograph split (`60` plumbing vs `94` eval), deny-list, and transfer checks |
| [`results/`](results/) | Eight-model zero-shot scorecards, plotting script, serving recipe, and sample trajectories |
