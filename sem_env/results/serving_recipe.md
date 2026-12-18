# Serving and Baseline Recipe

All four zero-shot baselines in `sem_env/results/` were collected inference-only with zero training updates on identical seeds (`base_seed=3000`, `Style A`, `28` tasks x `2` seeds x `2` rollouts = `112` synthetic episodes per model; `base_seed=6000`, `real_eval`, `5` tasks x `2` seeds x `1` rollout = `10` real-micrograph transfer episodes per model).

## Model and provider settings

| Model | Provider | Temperature | Top-p | Max tokens | Reasoning effort | Concurrency |
|---|---|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1214` | `StepFun` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `mistralai/mistral-5-flash` | `Mistral` | omitted (`none`) | omitted (`none`) | `16384` | `high` | `24` synth / `10` real |
| `qwen/qwen4-35b-a3b` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |
| `thinkingmachines/inkling-2-mini` | `PrimeIntellect` | `0.6` | `0.95` | `16384` | `high` | `24` synth / `10` real |

Notes on sampling and routing.

- `mistralai/mistral-5-flash` controls `top_p` internally when reasoning effort is enabled, so `--temperature none --top-p none` omits both fields cleanly.
- Every episode runs in an isolated `--network none --rm --init` container (`sem-env:latest`, `4g` memory cap, `512` PID limit, `180 s` per-command timeout).
- Vision previews returned by `read` are JPEG thumbnails constrained to `1024 x 684` (quality 90) with batched history pruning (keeping the 6 most recent images whenever active images exceed 12) and a `230000`-token context compaction ceiling.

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
  --model "DeepSeek-V4.1-Flash=sem_env/results/deepseek_v41_flash/synth_episodes.jsonl" \
  --model "Mistral-5-Flash=sem_env/results/mistral_5_flash/synth_episodes.jsonl" \
  --model "Qwen4-35B-A3B=sem_env/results/qwen4_35b_a3b/synth_episodes.jsonl" \
  --model "Inkling-2-Mini=sem_env/results/inkling_2_mini/synth_episodes.jsonl" \
  --out-png sem_env/results/baseline_overview.png \
  --out-svg sem_env/results/baseline_overview.svg \
  --out-pdf sem_env/results/baseline_overview.pdf
```
