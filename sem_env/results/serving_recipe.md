# Serving and Baseline Recipe

All seven zero-shot baselines in `sem_env/results/` were collected inference-only with zero training updates on identical synthetic (`base_seed=3000`, `Style A`) and real-micrograph transfer (`base_seed=6000`, `real_eval`) seeds.

Because the two cohorts run under different agent harnesses, compare models within each harness block rather than pooling raw scores, turn counts, or token totals across blocks.

## Sandboxed 4-tool loop (open models)

Each open model ran `28` tasks x `2` seeds x `2` rollouts (`112` synthetic episodes, `80` Core 20 plus `32` Gate 8) plus `10` real-micrograph transfer episodes (`5` tasks x `2` seeds x `1` rollout) inside `sem_env.env_runner`.

| Model | Provider | Temperature | Top-p | Max tokens | Reasoning effort | Concurrency |
|---|---|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1214` | `StepFun` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `mistralai/mistral-5-flash` | `Mistral` | omitted (`none`) | omitted (`none`) | `16384` | `high` | `24` synth / `10` real |
| `qwen/qwen4-35b-a3b` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `thinkingmachines/inkling-2-mini` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |

Sampling and sandbox details.

- `mistralai/mistral-5-flash` controls `top_p` internally when reasoning effort is enabled, so `--temperature none --top-p none` omits both fields cleanly.
- Every episode runs in an isolated `--network none --rm --init` container (`sem-env:latest`, `4g` memory cap, `512` PID limit, `180 s` per-command timeout) with four tools (`bash`, `read`, `write`, `edit`).
- Vision previews returned by `read` are JPEG thumbnails constrained to `1024 x 684` (quality 90) with batched history pruning (keeping the 6 most recent images whenever active images exceed 12) and a `230000`-token context compaction ceiling.

## Native CLI reference cohort (medium frontier models)

Three medium frontier models were run through their first-party headless coding CLIs at `high` reasoning against the exact same staged workspace (`GUIDE.md`, task prompt, and `inputs/`) and graded with the exact same `SemEnv.grade()` verifier (`20` Core tasks x `2` seeds x `1` rollout plus `8` Gate tasks x `1` seed x `1` rollout = `48` synthetic episodes, plus `10` `real_eval` episodes per model).

| Model | First-party CLI | Reasoning setting | Synthetic episodes | Real episodes |
|---|---|---|---|---|
| `gemini-4-neon` | Antigravity CLI (`agy`) | `high` | `48` (`40` Core + `8` Gate) | `10` |
| `gpt-6.2-sol` | Codex CLI (`codex`) | `high` | `48` (`40` Core + `8` Gate) | `10` |
| `claude-sonnet-5-5` | Claude Code CLI (`claude`) | `high` | `48` (`40` Core + `8` Gate) | `10` |

Notes on native CLI telemetry.

- Turn counts, output tokens, and wallclock are recorded as reported by each CLI and are not normalized across harnesses.
- Codex headless `--json` output omits image-view events from stdout, so image-view counts are not directly comparable for `gpt-6.2-sol`.
- All three native CLI runs were verified at `0` infrastructure errors and `0%` truncation across all `174` episodes.

## Real-micrograph transfer notes

All seven `real_eval` runs were graded with the upgraded deterministic rubric checks in `sem_env/eval_real.py` (detector-aware edge contrast without Sobel bias, Rubric G2 fine-tail bounds on annealed stages, Rubric G5 bundle parity and power flag, and coarse over-merge ceiling).

- `SEM-038/SEM-036` (`seed=8401`, as-sintered SE pair) is the common like-for-like real two-field pair across all seven models.
- `seed=8400` evaluated `SEM-046/SEM-047` (annealed RBSD pair) for the 4-tool open cohort and `SEM-043/SEM-041` (as-sintered SE pair) for the native CLI cohort following the two-field pair-selector update. The full 19-pair table is now frozen in `REAL_EVAL_TWO_FIELD_PAIRS_V1` inside `sem_env/eval_real.py`.
- Passing deterministic gates on `real_eval` confirms physical and bundle consistency rather than full visual whole-grain topology acceptance.
- Three real `intake/triage-surface` frames (`SEM-003` at `71.8 um` over `0.85 um` milled powder, plus `SEM-127` at `82.9 um` and `SEM-138` at `103.6 um` on porous `750 C` fractures) were unanimously flagged as unmeasurable by all three frontier models against the v1 field-width label rule. V1 labels remain frozen while those three frames undergo expert review.

## Running against local SGLang or vLLM

`sem_env.env_runner` accepts `--base-url` and `--api-key-env` so the same rollout loop runs unmodified against any OpenAI-compatible serving endpoint.

```bash
python -m sem_env.env_runner \
  --model Qwen/Qwen4-35B-A3B \
  --base-url http://127.0.0.1:8000/v1 \
  --api-key-env OPENAI_API_KEY \
  --tasks core \
  --seeds-per-task 2 \
  --rollouts 2 \
  --base-seed 3000 \
  --style A \
  --concurrency 24 \
  --sandbox docker \
  --docker-image sem-env:latest \
  --out-jsonl runs/local_core.jsonl

python -m sem_env.scorecard runs/local_core.jsonl \
  --out-json runs/local_core_scorecard.json \
  --out-csv runs/local_core_scorecard.csv
```

## Regenerating the baseline figure

The two-panel zero-shot baseline figure reads directly from the committed JSONL logs with no hardcoded numbers.

```bash
python sem_env/results/plot_baselines.py \
  --native "Gemini 4 Neon=sem_env/results/gemini_4_neon/synth_episodes.jsonl" \
  --native "GPT 6.2 Sol=sem_env/results/gpt_6_2_sol/synth_episodes.jsonl" \
  --native "Claude Sonnet 5.5=sem_env/results/claude_sonnet_5_5/synth_episodes.jsonl" \
  --model "DeepSeek-V4.1-Flash=sem_env/results/deepseek_v41_flash/synth_episodes.jsonl" \
  --model "Mistral-5-Flash=sem_env/results/mistral_5_flash/synth_episodes.jsonl" \
  --model "Qwen4-35B-A3B=sem_env/results/qwen4_35b_a3b/synth_episodes.jsonl" \
  --model "Inkling-2-Mini=sem_env/results/inkling_2_mini/synth_episodes.jsonl" \
  --out-png sem_env/results/baseline_overview.png \
  --out-svg sem_env/results/baseline_overview.svg \
  --out-pdf sem_env/results/baseline_overview.pdf
```
