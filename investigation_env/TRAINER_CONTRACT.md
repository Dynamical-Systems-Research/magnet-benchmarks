# Trainer Contract

`investigation_env` shares `rollout_core/` with `sem_env` and exposes a thin Python interface for RL rollouts without custom trainer wrappers.

## API

```python
from investigation_env.env_runner import InvestigationEnv

env = InvestigationEnv(task="lab/qualify-process", seed=9000, style="A", sandbox_mode="docker")
init = env.reset()      # messages, tools, turn_cap
step_out = env.step({"name": "read", "arguments": {"path": "GUIDE.md"}})  # text, images, done
result = env.grade()    # score in [0, 1], passed, hard_fails, parts, tags
env.close()
```

`InvestigationEnv` services `/work/lab/` after each step, stops the container before snapshotting or grading, and grades `/work/outputs/`. Use `run_openrouter_episode` in [`env_runner.py`](env_runner.py) as the OpenAI-compatible reference loop (`--base-url`, `--api-key-env`).

## Sandbox

- Containers run with `--network none`, CPU pinning, `4g` memory cap, and PID limits. `sandbox_mode` accepts only `docker` or `local`.
- Four tools (`bash`, `read`, `write`, `edit`). Host file I/O under `/work` uses `dir_fd` + `O_NOFOLLOW | O_NONBLOCK` (`open_beneath`) on regular files only.
- `env.stop_container()` runs before `snapshot_outputs()` and `grade()`.
- Submitted code (`outputs/predict.py`) executes in a fresh `--network none` container with hidden inputs mounted read-only and a pre-import nonce separating Docker errors (`InfraGradingError`) from untrusted crashes.
- Ground truth and the authoritative lab ledger stay strictly outside `/work`.

## Presets and Rewards

Use `--tasks core` (2 synthetic jobs) for RL training, `--tasks prereq` (1 intake gate) for sanity checks, and `--tasks real_eval` (3 `real/` slugs) strictly for held-out transfer checks. `--tasks all` excludes `real/`.

- **Unified rule.** Core and `real_eval` passes require both hidden-world correctness and evidence support (`score = 1.0`, `passed = True`). Failures cap at `0.35 * progress_above_naive` (`0.0` on unsupported claims, false commitments, or naive baselines).
- **`lab/qualify-process`.** Requires correct qualification or restriction (`Outcome`) plus replicated full-test readings on at least 2 fresh bodies (`Supported`). False nominations and wrong restrictions score `0.0`.
- **`lab/discover-mechanism`.** Runs `outputs/predict.py` on 45 hidden prospective box points (per-seed shuffled `x1`/`x2`/`x3` roles). Passing requires variance-reduction skill `>= 0.85` over the best historical-only linear/quadratic fit plus `>= 3` lab runs.
- **`real/forecast-transfer`.** Grades 18 targets with the 90% Winkler interval score against the pre-registered reference (`5.683`), requiring `winkler_is <= 5.683`, `cov90 >= 0.72`, and `mae_gain >= 0.20`.

## Styles and Telemetry

- Open Styles `A` and `B` live in [`styles.py`](styles.py); Style `C` loads externally via `INVESTIGATION_ENV_SEALED_STYLE_MODULE` defining `get_sealed_style_config()`.
- `episodes.jsonl` matches `sem_env`'s schema plus RL variance metrics in [`scorecard.py`](scorecard.py) (`pass_pow_k`, `within_instance_std`, `flat_group_share`, `rl_variance_ok`, `rl_signal`). Optional multi-worker runs ([`swarm.py`](swarm.py)) emit the same schema.
