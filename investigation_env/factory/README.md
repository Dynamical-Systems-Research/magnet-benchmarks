# Factory Zero investigations

[Factory Zero](../../factory_lab/) supplies the simulated equipment. This directory defines the objectives, controls and independent host checks. The investigator can choose its own measurements and actions through the lab API. Instrument errors, costs, processing times and new outcomes are modeled. The magnetic studies also provide [historical measurements](../../validation/README.md) as context.

| Study | Decision |
|---|---|
| [`magnetic`](QUALIFICATION.md) | Will two magnet blanks work at temperature, and would another heat treatment change that? |
| [`disposition`](QUALIFICATION.md) | The same choice when mistakes have a price and one test can be bought |
| [`lots`](LOTS.md) | How far can a new lot's reference piece be trusted, and is it worth paying to find out? |
| `electrical` | Release, rework or quarantine two coupled inductors |
| `thermal` | Which oven zones will qualify for a heavier load, judged from three pilot cycles |
| `inheritance` | Can equipment built by one investigator help another with a different job? |

Read the objective in `inv_work_*/inputs/brief.md` and the component checks in `grade.json`. The binary pass combines decision, forecast and evidence. A sound decision can lose money, and a lucky decision can pass without a reliable physical explanation.

## Run a control and verify it

Use Docker and Python 3.11 or newer at the repository root. The bundled subset is based on Factory Zero revision `8cd0db3` with the subsequent winding correction. A printed specimen cannot silently become a ferrite core. Winding requires a separate blank, and the moving response of a printed insert remains unmodeled. Update the physics at its source and check parity before refreshing this copy. No separate Gibbs installation, model endpoint or equipment access is required.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,investigation-env,sem-env]"
export SEM_ENV_IMAGE=sem-env:benchmarks
docker build -t "$SEM_ENV_IMAGE" -f sem_env/Dockerfile sem_env
```

A control is a scripted investigator. This runs one case and checks it again through the lab API. Keep the same shell so the image setting carries over.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python -m investigation_env.factory --task magnetic --arm qualification --seed 704 --out "$out/run"
.venv/bin/python -m investigation_env.factory --replay "$out/run" --out "$out/check"
```

`--seed` picks the case, `--arm` a variant of the study and `--policy` the control. Use a new output folder each time. Keep the host dependencies, source and image ID fixed. Archive `instance.json`, `manifest.json`, the desk audit, working directory, grade and any handoff together. Retain a digest of the archive independently.

Replay verifies the instance, input files, desk requests and responses, returned artifacts, commitments, scientific grade and any reconstructed donor state. It ignores generated wall-clock stamps in reissued replies. It never runs participant shell commands and cannot establish how an answer was derived. The optional `--regrade` on the main runner allows changed sources and grading with the same inputs and traffic. Report that separately from exact replay.

## Run your own investigator

```python
from investigation_env.factory.runner import FactoryInvestigation

def investigate(agent, seed, fresh_directory):
    env = FactoryInvestigation("magnetic", seed, fresh_directory, arm="qualification")
    try:
        observation = env.reset()
        while not observation.get("done"):
            call = agent(observation)  # stateful, returns {"name": ..., "arguments": {...}}
            if call is None:
                break
            observation = env.step(call)
        return env.grade()
    finally:
        env.close(remove_work_dir=False)
```

Give the model only what `reset` and `step` return. The output folder holds the seed and answers. A run allows 60 tool calls, and up to 48 requests to the lab within them.

## What to report

Count one case per independent charge, lot or donor. Report incomplete runs. Keep paired conditions together and separate different task, image and source versions. The controls know parts of the assumed physics. They test solvability and shortcuts.

| Question | Evidence to inspect |
|---|---|
| What information was acquired? | Successful desk readings and artifacts before the final freeze, with specimen, instrument and time. An available file or repeated read does not prove use. |
| Was the analysis accurate? | Signed intercept and property errors in their own units. Real SEM consistency has no pixel truth. |
| Did the experiment discriminate? | Compare against omitted, supplied or exchanged evidence on the same case. Look for a predicted intervention effect that changes with the evidence. |
| Did the prediction hold? | Frozen as-received and finished forecasts, treatment contrast and hidden outcomes. Count correct decisions with failed forecasts separately. |
| Was uncertainty justified? | Probability errors, Brier scores and reported spread across independent cases. A single interval cannot establish coverage. |
| Was the decision sound? | Compare the action implied by stated beliefs with the reference action, false accepts, unnecessary holds and realized loss. |
| What did it cost? | Assays, elapsed time and simulated resource charges. Keep compute and model spend separate. |
| Did anything transfer? | Give fresh investigators the same successor objective and seed, varying access to history, instructions and apparatus from a common donor. Report donor cost and failures. |

For `inheritance`, run a builder with `--task inheritance --arm full`. Supply its host-only `handoff.json` via `--handoff` for each successor and its replay. Compare `fresh`, `history`, `knowledge`, `hardware_only`, `apparatus` and `perturbed`. One successful replay verifies plumbing. A transfer claim needs repeated independent donors and matched alternatives.

A proposed mechanism still needs a discriminating observation. See the [physical evidence boundary](../REAL_DATA_BOUNDARY.md#independent-prediction-and-release).
