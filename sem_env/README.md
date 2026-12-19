# sem_env

[![Characterization Skills](https://img.shields.io/badge/Blog-Scientist--Steered_Characterization_Skills-2563EB?style=flat-square)](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills)
[![SEM Dataset](https://img.shields.io/badge/HF_Dataset-magnet--benchmarks--sem-0D9488?style=flat-square)](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem)
[![License](https://img.shields.io/badge/License-Apache_2.0_%2F_CC_BY_4.0-475569?style=flat-square)](../LICENSE)

Multi-turn multimodal evaluation and RL environment for scanning electron microscopy (SEM) microstructure characterization inside `magnet-benchmarks`.

Automated materials qualification requires deciding whether a micrograph field is measurable and producing reproducible grain-size evidence rather than guessing a final label. `sem_env` turns our open [characterization workflow](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) ([`SKILL.md`](../skills/sem-grain-mapping/SKILL.md) and [`RUBRIC.md`](../skills/sem-grain-mapping/RUBRIC.md)) into 28 deterministically graded multi-turn tasks backed by a 2.5D faceted synthetic simulator (`Styles A` and `B`, plus sealed holdout `Style C`) and 154 real CC BY 4.0 micrographs from [`Dynamical-Systems/magnet-benchmarks-sem`](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem).

![Zero-shot baseline overview](results/baseline_overview.png)

Zero-shot baselines across seven models on synthetic Style A (`base_seed=3000`, `0` infra errors) and separate real-micrograph transfer (`real_eval`, `base_seed=6000`, `10` episodes per model). Native CLI runs use `2` episodes per Core task (`1` per Gate task, `48` synthetic total) while sandboxed 4-tool loop runs use `4` episodes per task (`112` synthetic total). Compare models within each harness block; turns, output tokens, and wallclock are listed as reported by each harness. On real micrographs, `gates cleared` means deterministic physical and bundle checks passed rather than full visual topology review. Full scorecards and serving settings live in [`results/`](results/).

### Native CLI (`n=2` per Core task, `high` reasoning)

| Model | `job` (8) | `skill` (12) | Core 20 (`p@1`) | Gate 8 | Core p50 turns / tok | Core mean wall | Real `SEM-038/036` | Real `SEM-043/041` |
|---|---|---|---|---|---|---|---|---|
| `gemini-4-neon` | **0.880** | **0.973** | **0.935** (`0.82`) | 8 / 8 | 34 / 46k | 506 s | 1.00 (gates cleared) | 1.00 (gates cleared) |
| `gpt-6.2-sol` | 0.827 | 0.957 | 0.905 (`0.75`) | 8 / 8 | 19 / 18k | 514 s | 1.00 (gates cleared) | 1.00 (gates cleared) |
| `claude-sonnet-5-5` | 0.671 | 0.740 | 0.712 (`0.53`) | 8 / 8 | 26 / 13k | 185 s | 0.15 (failed) | 1.00 (gates cleared) |

### Sandboxed 4-tool loop (`n=4` per task, `high` reasoning)

| Model | `job` (8) | `skill` (12) | Core 20 (`p@1`) | Gate 8 | Core p50 turns / tok | Core mean wall | Real `SEM-038/036` | Real `SEM-046/047` |
|---|---|---|---|---|---|---|---|---|
| `deepseek-v4.1-flash` | **0.518** | 0.731 | **0.645** (`0.46`) | 8 / 8 | 58 / 39k | 878 s | 0.19 (failed) | 0.15 (failed) |
| `mistral-5-flash` | 0.412 | **0.744** | 0.611 (`0.49`) | 8 / 8 | 58 / 24k | 1105 s | 1.00 (gates cleared) | 0.18 (failed) |
| `qwen4-35b-a3b` | 0.409 | 0.705 | 0.587 (`0.38`) | 8 / 8 | 53 / 33k | 363 s | 0.47 (failed) | 0.17 (failed) |
| `inkling-2-mini` | 0.093 | 0.430 | 0.295 (`0.17`) | 7 / 8 | 60 / 26k | 377 s | 0.18 (failed) | 0.00 (failed) |

## How It Works

- **Isolated long-horizon sandbox.** Episodes run in `--network none` Docker containers at `/work` with four tools (`bash`, `read`, `write`, `edit`) and plain instructions in [`GUIDE.md`](GUIDE.md), spanning 30 to 180 turns, 0 to 80+ images, and up to a 230k context compaction ceiling.
- **Deterministic process-level grading.** Pure Python (`< 1 s` per episode, zero VLM judges) verifies calibration, exclusions, grain boundaries, porous Hilliard line-intercept consistency, cross-scale agreement, and clean abstention on unetched controls while hiding ground truth outside `/work`.
- **Clean synthetic-to-real split.** Train and iterate only on synthetic `Styles A` and `B`. Reserve the 154 public real micrographs strictly for plumbing and out-of-domain transfer checks ([`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md)).

## Task Layout

Lead with **Core 20** (`--tasks core`, `8` `job` plus `12` `skill` tasks) for unsaturated capability benchmarking and RL training. Keep **Gate 8** (`--tasks prereq`) as a fast calibration and stack-regression check. Full task definitions live in [`tasks.py`](tasks.py).

| Capability tier | Preset | Tasks | Turn caps | What it tests |
|---|---|---|---|---|
| `job` | `--tasks job` | 8 | 80 to 180 | Full-frame fracture mapping (`clean`, `mixed`, `detector-pair`, `specimen-two-field`), full review, and guided or unprompted repair under false peer critiques |
| `skill` | `--tasks skill` | 12 | 45 to 60 | Visual seam discrimination (`5` tasks), Hilliard line-intercepts, report consistency auditing, and mask error detection (`split`, `merged`, `exclusions`, `fine-grains`, `accept-or-reject`) |
| `prerequisite` | `--tasks prereq` | 8 | 30 to 80 | Scale-bar reading, metadata conflicts, surface triage, overlap grouping, detector registration, size stats, narrow-field weighting, and flat abstention |

## Quick Start

```bash
pip install -e ".[dev,sem-env]"
pytest sem_env/tests/test_sem_env.py
docker build -t sem-env:latest -f sem_env/Dockerfile sem_env

# Run Core 20 synthetic sweep against OpenRouter, SGLang, or vLLM (--base-url)
python -m sem_env.env_runner --model qwen/qwen4-35b-a3b --tasks core --seeds-per-task 2 --rollouts 2 --base-seed 3000 --out-jsonl runs/episodes.jsonl
python -m sem_env.scorecard runs/episodes.jsonl --out-json runs/scorecard.json --out-csv runs/scorecard.csv

# Run out-of-domain real_eval transfer check (fetch public dataset via releases/sem/README.md; override path with MAGNET_SEM_CACHE_DIR)
python -m sem_env.env_runner --model qwen/qwen4-35b-a3b --tasks intake/read-data-bar,intake/triage-surface,intake/find-overlapping-fields,mapping/abstain-on-flat-control,mapping/specimen-two-field --seeds-per-task 2 --base-seed 6000 --use-real --real-split real_eval --out-jsonl runs/real.jsonl
```

Wrap `SemEnv` directly from any serving stack (SGLang, vLLM) or RL trainer, using `run_openrouter_episode` in [`env_runner.py`](env_runner.py) as the reference loop for message assembly, image attachment, and context compaction.

```python
from sem_env.env_runner import SemEnv

env = SemEnv(task="mapping/fracture-mixed", seed=3000, style="A", sandbox_mode="docker")
init = env.reset()  # messages, tools, turn_cap
step_out = env.step({"name": "read", "arguments": {"path": "GUIDE.md"}})
result = env.grade()  # score in [0, 1], passed, hard_fails, parts, tags
env.close()
```

## Reporting

- Headline `job_mean_score` (8 tasks) and `core_mean_score` (Core 20) from `scorecard.py`, separated by harness block.
- Report Gate 8 as `n/8` tasks at mean score `>= 0.95`.
- Report `real_eval` separately by micrograph pair and never average it with synthetic scores.
- Always state exact seeds, style, harness, and episode counts alongside median tokens, turns, and wallclock.

## Navigation

| Document | Contents |
|---|---|
| [`TRAINER_CONTRACT.md`](TRAINER_CONTRACT.md) | `SemEnv` API, horizon and capability tiers, reward formulas, and `episodes.jsonl` schema |
| [`GUIDE.md`](GUIDE.md) | Plain microscopy instructions and `summary.json` schema staged inside `/work` |
| [`REAL_DATA_BOUNDARY.md`](REAL_DATA_BOUNDARY.md) | Public real-micrograph split (`60` plumbing vs `94` eval), deny-list, and transfer checks |
| [`results/`](results/) | Seven-model zero-shot scorecards, plotting script, serving recipe, and sanitized sample trajectories |
