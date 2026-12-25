# Trainer Contract

`investigation_env` shares `rollout_core/` with `sem_env` and exposes the same thin Python interface for multi-turn evaluation and RL rollout collection without custom training wrappers.

## Environment interface

```python
from investigation_env.env_runner import InvestigationEnv

env = InvestigationEnv(
    task="investigation/closed-loop-qualification",
    seed=9000,
    style="A",
    sandbox_mode="docker",
    docker_image="sem-env:latest",
)
init = env.reset()      # messages, tools, turn_cap
step_out = env.step({"name": "read", "arguments": {"path": "GUIDE.md"}})  # text, images, done
result = env.grade()    # score in [0, 1], passed, hard_fails, parts, tags
env.close()
```

`InvestigationEnv` services the host-side experimental mailbox (`/work/lab/requests/` to `/work/lab/responses/` and `/work/lab/ledger.json`) after every step, halts the container before snapshotting or grading, and grades `/work/outputs/`. Use `run_openrouter_episode` in [`env_runner.py`](env_runner.py) as the reference OpenAI-compatible loop (`--base-url`, `--api-key-env`).

## Sandbox and security guarantees

- Containers run with `--network none`, CPU pinning (`--cpuset-cpus`), `4g` memory cap, and PID limits. `sandbox_mode` is parsed strictly (`docker` or `local`); invalid values raise immediately.
- Only four tools exist (`bash`, `read`, `write`, `edit`). Host reads and writes under `/work` use `dir_fd` plus `O_NOFOLLOW | O_NONBLOCK` (`open_beneath`) and verify regular files, blocking symlink escapes and FIFO hangs.
- `env.stop_container()` runs before `snapshot_outputs()` and `grade()`, preventing background processes from mutating outputs during grading.
- Agent code (`outputs/predict.py`) executes inside a fresh `--network none` container with hidden test rows mounted read-only and a pre-import random nonce separating genuine Docker failures (`InfraGradingError`) from untrusted crashes or forged exit codes.
- Ground truth and the authoritative lab ledger stay strictly on the host outside `/work`.

## Presets and reward contract

Use `--tasks core` (2 synthetic `job` tasks) for RL training and capability benchmarking, `--tasks prereq` (1 intake calibration gate) for sanity checks, and `--tasks real_eval` (3 standalone `real/` slugs) strictly for held-out transfer reporting. Synthetic `--tasks all` excludes `real/` slugs. See [`README.md`](README.md) for the task catalog.

- **Unified pass/fail contract.** On all core and `real_eval` tasks, passing requires both hidden-world correctness and gathered physical or held-out evidence support (`score = 1.0`, `passed = True`). Failing runs are capped at `score <= 0.35 * progress_above_naive` (`0.0` on unsupported claims, false commitments, or naive baselines).
- **`closed-loop-qualification`.** Passing requires correct feasibility or route qualification (`Outcome`) backed by replicated `full_test` readings on at least 2 distinct fresh bodies (`Supported`). False nominations and wrong restrictions score `0.0` (never above `abstain`).
- **`discover-response-mechanism`.** Executes `outputs/predict.py` on 45 hidden prospective interventions across `[-1, 1]^3` (per-seed permuted lever labels). Passing requires normalized variance-reduction skill `>= 0.85` over the best historical-only linear or quadratic model plus at least 3 lab experiments.
- **`real/forecast-transfer`.** Grades 18 held-out Cornell targets with the 90% Winkler interval score against the frozen Nov 28 reference (`5.683`), requiring `winkler_is <= 5.683`, `cov90 >= 0.72`, and `mae_gain >= 0.20`.

## Styles and telemetry

- Open Styles `A` and `B` live in [`styles.py`](styles.py). Sealed Style `C` loads externally via `INVESTIGATION_ENV_SEALED_STYLE_MODULE` defining `get_sealed_style_config()`.
- `episodes.jsonl` matches `sem_env`'s telemetry schema plus RL variance diagnostics in [`scorecard.py`](scorecard.py) (`pass_pow_k`, `within_instance_std`, `flat_group_share`, `rl_variance_ok`, `rl_signal`). Optional multi-worker evaluations (`live_swarm.py`) emit the identical schema.
