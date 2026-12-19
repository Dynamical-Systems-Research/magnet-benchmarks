# Trainer Contract

`sem_env` exposes a thin, framework-agnostic Python interface for multi-turn multimodal evaluation and RL rollout collection without custom training wrappers.

## Environment interface

```python
from sem_env.env_runner import SemEnv

env = SemEnv(
    task="mapping/fracture-mixed",
    seed=3000,
    style="A",
    sandbox_mode="docker",
    docker_image="sem-env:latest",
    use_real=False,
    real_split="real_eval",
)
init = env.reset()
# init keys: messages, tools, turn_cap

step_out = env.step({"name": "read", "arguments": {"path": "GUIDE.md"}})
# step_out keys: text (str), images (list[bytes] JPEG <= 1024x684), done (bool)

result = env.grade()
# result keys: score (float in [0, 1]), passed (bool), hard_fails (list[str]), parts (dict), tags (list[str])
env.close()
```

`SemEnv` executes tool calls and grades `/work/outputs/`; it does not assemble chat messages, encode base64 vision turns, or compact context. See `run_openrouter_episode` in `sem_env/env_runner.py` for the reference OpenAI-compatible loop (`--base-url`, `--api-key-env`). Five tasks support `use_real=True` (`intake/read-data-bar`, `intake/triage-surface`, `intake/find-overlapping-fields`, `mapping/abstain-on-flat-control`, `mapping/specimen-two-field`).

## Sandbox and step semantics

- Working directory is mounted at `/work` with `--network none`, CPU pinning, memory cap, and PID limits.
- Only four tools exist (`bash`, `read`, `write`, `edit`). All file paths are confined inside `/work`.
- `read` on an image returns a concise dimension note plus JPEG preview bytes sized to fit `1024 x 684` at quality 90 (rejecting extreme aspect ratios with tiling guidance).
- `step_out["done"]` is `True` only when the tool-call budget (`turn_cap`) is reached. Otherwise the trainer ends the episode when the model stops emitting tool calls and then calls `env.grade()`.
- Ground truth stays strictly in the host process outside `/work`. No seed, label mask, PNG text metadata, or truth file ever enters `/work`.

## Horizon and capability tiers

Each task carries both a horizon length (`tier`: `short`, `medium`, `long`) and a reporting capability tier (`capability_tier`: `job`, `skill`, `prerequisite`). Use `--tasks core` (`8` `job` plus `12` `skill` = `20` tasks) for RL training and capability evaluation, and `--tasks prereq` (`8` `prerequisite` tasks) as a fast calibration gate.

| Horizon (`tier`) | Tasks | Turn cap |
|---|---|---|
| `short` | Data bar reading, metadata conflict, detector registration, size distribution, narrow-field weighting, report consistency | 30 to 45 |
| `medium` | Surface triage, overlap grouping, all 5 seam classifiers, line intercepts, focused critiques, guided repairs (`apply-critique`, `fix-exclusions`) | 45 to 80 |
| `long` | Full review, unprompted second-pass repair, flat abstention, clean, mixed, detector-pair, and `specimen-two-field` fracture mapping | 80 to 180 |

## Reward contract

- Every synthetic task returns a scalar `score` in `[0.0, 1.0]` and a boolean `passed` requiring `score >= 0.80` plus task-specific scientific gates (intercept band, over-split, over-merge, disconnected slivers).
- Classification tasks use chance-normalized balanced accuracy (`max(0, (BA - 1/K) / (1 - 1/K))`), so any constant-class predictor scores `0.0`.
- Critique tasks use set F1 or pairwise cluster F1, penalizing both empty predictions and list-everything predictions.
- Synthetic mapping tasks combine Panoptic Quality (`0.65`), exclusion IoU (`0.20`), and interior report plus porous Hilliard intercept consistency (`0.15`), with hard-fail zeros on footer leakage, missing files, broken pixel accounting, thin carved moats, schema parity drift, severe fragmentation, and periodic lattice cheating (`FFT ratio >= 500` or Panoptic Quality `< 0.15`).
- Real `mapping/specimen-two-field` uses a gated self-consistency formula (`grade_real_specimen_two_field` in `eval_real.py`) combining `0.20` frame-check fraction across 10 objective checks (scale, footer, pixel accounting, zero moats, non-periodicity, 4-connectivity, non-degeneracy, detector-aware boundary edge anchoring, annealed Rubric G2 fine-tail bounds, and Rubric G5 bundle parity and power flag), gated `0.40` cross-scale `D_A50_reported_um` agreement (`1.0` inside `<= 35%` spread, linear decay to `0.0` at `>= 70%`), and consistency-gated `0.40` specimen report parity. Failing any frame check caps score below `0.20`, coarse over-merging above `4.16 um` caps score at `0.60` and withholds `passed`, disagreeing maps score strictly below `0.60`, and `passed` requires `score == 1.0`.
- Repair tasks score `max(0, (Q_after - Q_base) / max(1e-4, Q_target - Q_base))` and log boundary drift outside faulted regions (`untouched_drift_px`), so copying unchanged scores `0.0` and obeying false peer critiques degrades score below `0.35`.

## Style splits and sealed holdout

- Styles `A` and `B` are open in `sem_env/generator/fracture_world.py` for training and local validation.
- Style `C` is loaded externally via `SEM_ENV_SEALED_STYLE_MODULE` pointing to a Python file defining `get_sealed_style_config()`.

## Telemetry schema

Each line of `episodes.jsonl` records `task`, `family`, `tier`, `capability_tier`, `use_real`, `seed`, `style`, `rollout_idx`, `model`, `provider`, `score`, `passed`, `hard_fails`, `tags`, `parts`, `turns`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `cached_tokens`, `images_seen`, `peak_context_tokens`, `compactions`, `truncated`, `finish_reason`, `error`, `cost_usd`, `wall_s`, `tool_wall_s`, and `trajectory_file`.

- `completion_tokens` includes `reasoning_tokens`.
- `prompt_tokens` is summed across all turns in the episode.
- `wall_s` is end-to-end episode wallclock (inference plus sandbox); `tool_wall_s` isolates cumulative sandbox tool execution time.
