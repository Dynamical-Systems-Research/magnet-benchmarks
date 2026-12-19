# Serving and Baseline Recipe

All eight zero-shot baselines in `sem_env/results/` were collected inference-only on identical synthetic (`base_seed=3000`, `Style A`) and real-micrograph transfer (`base_seed=6000`, `real_eval`) seeds. Compare models within each harness block rather than pooling scores, turn counts, or token totals across blocks.

## Sandboxed four-tool loop (open models)

Each open model ran `28` tasks x `2` seeds x `2` rollouts (`112` synthetic episodes, `80` core plus `32` calibration) plus `10` real-micrograph transfer episodes (`5` tasks x `2` seeds x `1` rollout) inside `sem_env.env_runner`.

| Model | Provider | Temperature | Top-p | Max tokens | Reasoning effort | Concurrency |
|---|---|---|---|---|---|---|
| `meta/muse-glimmer-1.5` | `DeepInfra` | `1.0` | `0.95` | `16384` | `high` | `6` synth / `6` real |
| `deepseek/deepseek-v4.1-flash-1214` | `StepFun` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `mistralai/mistral-5-flash` | `Mistral` | omitted (`none`) | omitted (`none`) | `16384` | `high` | `24` synth / `10` real |
| `qwen/qwen4-35b-a3b` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `thinkingmachines/inkling-2-mini` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |

- `meta/muse-glimmer-1.5` uses its model-card sampling defaults (`temperature=1.0`, `top_p=0.95`, `reasoning_effort=high`) on `DeepInfra` (`concurrency=6` avoids upstream 429 limits on long-horizon runs).

- `mistralai/mistral-5-flash` controls `top_p` internally when reasoning effort is enabled, so `--temperature none --top-p none` omits both fields.
- Episodes run in isolated `--network none --rm --init` containers (`sem-env:latest`, `4g` memory cap, `512` PID limit, `180 s` per-command timeout) with four tools (`bash`, `read`, `write`, `edit`).
- `read` returns JPEG previews constrained to `1024 x 684` (quality 90) with history pruning (keeping the 6 most recent images once active images exceed 12) and a `230000`-token context compaction ceiling.

## Native CLI cohort

Three models ran through first-party headless coding CLIs at `high` reasoning on the same staged workspace (`GUIDE.md`, task prompt, `inputs/`) and identical `SemEnv.grade()` scorer (`20` core tasks x `2` seeds plus `8` calibration tasks x `1` seed = `48` synthetic episodes, plus `10` `real_eval` episodes per model).

| Model | First-party CLI | Reasoning | Synthetic episodes | Real episodes |
|---|---|---|---|---|
| `gemini-4-neon` | Antigravity CLI (`agy`) | `high` | `48` (`40` core + `8` calibration) | `10` |
| `gpt-6.2-sol` | Codex CLI (`codex`) | `high` | `48` (`40` core + `8` calibration) | `10` |
| `claude-sonnet-5-5` | Claude Code CLI (`claude`) | `high` | `48` (`40` core + `8` calibration) | `10` |

- Turn counts, output tokens, and wallclock are reported natively by each CLI and are not normalized across harnesses.
- Codex headless `--json` omits image-view events from stdout, so image-view counts are unreported for `gpt-6.2-sol`.
- All `174` native CLI episodes completed with `0` infrastructure errors and `0%` truncation.

## Real-micrograph transfer notes

All eight `real_eval` runs were scored with `sem_env/eval_real.py` (detector-aware edge contrast without Sobel bias, fine-tail size bounds on annealed stages, bundle and table parity, and a `4.16 um` coarse over-merge ceiling).

- `SEM-038/SEM-036` (`seed=8401`, as-sintered SE pair) is the common real two-field pair across all eight models.
- `seed=8400` evaluated `SEM-043/SEM-041` (as-sintered SE pair) for the native CLI cohort and `muse-glimmer-1.5`, and `SEM-046/SEM-047` (annealed RBSD pair) for the earlier four open models; the 19-pair table is frozen in `REAL_EVAL_TWO_FIELD_PAIRS_V1` inside `sem_env/eval_real.py`.
- Three real `intake/triage-surface` frames (`SEM-003` at `71.8 um` over `0.85 um` powder, `SEM-127` at `82.9 um`, and `SEM-138` at `103.6 um` on porous `750 C` fractures) were flagged unmeasurable by all three native CLI models and `muse-glimmer-1.5` against the v1 field-width rule; v1 labels remain frozen pending review.

## Running against local SGLang or vLLM

`sem_env.env_runner` accepts `--base-url` and `--api-key-env` for any OpenAI-compatible serving endpoint.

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

## Regenerating the reward curve figure

```bash
python sem_env/results/plot_baselines.py \
  --native "Gemini 4 Neon=sem_env/results/gemini_4_neon/synth_episodes.jsonl" \
  --native "GPT 6.2 Sol=sem_env/results/gpt_6_2_sol/synth_episodes.jsonl" \
  --native "Claude Sonnet 5.5=sem_env/results/claude_sonnet_5_5/synth_episodes.jsonl" \
  --model "Muse-Glimmer-1.5=sem_env/results/muse_glimmer_1_5/synth_episodes.jsonl" \
  --model "DeepSeek-V4.1-Flash=sem_env/results/deepseek_v41_flash/synth_episodes.jsonl" \
  --model "Mistral-5-Flash=sem_env/results/mistral_5_flash/synth_episodes.jsonl" \
  --model "Qwen4-35B-A3B=sem_env/results/qwen4_35b_a3b/synth_episodes.jsonl" \
  --model "Inkling-2-Mini=sem_env/results/inkling_2_mini/synth_episodes.jsonl" \
  --out-png sem_env/results/baseline_overview.png \
  --out-svg sem_env/results/baseline_overview.svg \
  --out-pdf sem_env/results/baseline_overview.pdf
```
