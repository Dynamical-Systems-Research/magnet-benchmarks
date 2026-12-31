# Lot variation

A plant has made six lots. In some plants a small reference piece predicts the blanks from its lot well, and in others poorly. A new lot arrives with its own reference and two blanks. Ship them, finish them with a heat treatment, or supply fallback stock?

The question is whether earlier production changes how much the investigator trusts this reference and what it pays to measure. All new observations are synthetic. Both magnetic limits apply at 20 °C. Finishing can raise or lower coercivity.

## What the investigator gets

- **Earlier lots.** Six references with four blanks each, tested before and after finishing.
- **The new lot.** A certified reference, press records and a fracture micrograph beside each blank.
- **The lab.** Density measurements, and up to two magnetic tests on offcuts, one after the other, at 14 days and 515 simulated USD each. The deadline is 30 days.

## How it is scored

The reference calculation knows the simulated law, true intercepts, densities and press records. It conditions on the investigator’s eligible trim readings. It approximates measurement errors in log units and values one more assay at a time. A two-test strategy can have a different value.

| Field | Meaning |
|---|---|
| `excess_usd` | Decision regret under the reference + estimated one-test opportunity costs + other diagnostics, in simulated USD |
| `doubt` | Mean log ratio of stated relative Hci spread to reference spread. Negative means narrower |
| `passed` | Forecast arrays and positive error bars supplied, both probabilities within 0.15 of reference, coherent action within 2% of the failure penalty of reference optimum, valid final freeze, intact blanks and deadline met |
| `loss_usd` | Realized simulated cost, including diagnostics. Report separately from expected loss |

The pass checks completeness of physical estimates. Report their errors, Brier scores, false accepts, assays and cost alongside it. `excess_usd` is a model-dependent diagnostic. Its reference has privileged information and is not an attainable lower bound on every investigator’s loss.

## Run it

Follow the [setup](README.md#run-a-control-and-verify-it) first.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python -m investigation_env.factory.lots_run --seed 31 --policy fitted --out "$out/run"
.venv/bin/python -m investigation_env.factory.lots_run --replay "$out/run" --out "$out/check"
```

Use `--summarize` with the original run directories for one policy and code version. For your own investigator, use `LotInvestigation(seed, root)` from `lots_run` in place of `FactoryInvestigation`.

## Baselines

Scripted controls on seeds 1 to 400. Excess is the mean per lot in simulated USD, with its standard error.

| Control | What it assumes | Excess | Passed of 400 | Tests per lot |
|---|---|---:|---:|---:|
| `fitted` | Learns the variation from earlier lots | 155 ± 36 | 354 | 0.32 |
| `informed` | Knows the simulator | 161 ± 37 | 350 | 0.27 |
| `wary` | Always assumes coercivity varies by 12% between lots, more than in any plant | 249 ± 13 | 333 | 0.76 |
| `no_assay` | `fitted` without tests | 344 ± 60 | 294 | 0 |
| `no_density` | `fitted` without density | 483 ± 101 | 309 | 0.31 |
| `no_sem` | `fitted` without images | 554 ± 72 | 255 | 0.51 |
| `transfers` | Near-zero lot variation, with assay choice still enabled | 558 ± 101 | 312 | 0.12 |
| `hold` | Always supplies fallback, still measures density | 1776 ± 77 | 74 | 0 |
| `no_history` | `fitted` without current press records | 2434 ± 288 | 256 | 0.27 |

```bash
.venv/bin/python -m investigation_env.factory.lots_run --compare 400 --start 1 --jobs 10
```

A fixed rule can choose the right action. A fixed prior can also produce changing uncertainty after buying observations. Compare rules on the same lots with the same readings, then separately evaluate their choices of tests. A slope near one or a small mean signed error alone does not establish learning.

`--draw` selects cases by simulated decision stakes. Report the screening denominator and threshold. Keep selected cases separate from consecutive seeds. The two blanks, repeated tests and paired variants share one lot.

## Does the history improve predictions?

The current investigator freezes a forecast for C and E. Each new seed also changes the plant. Repeating that task tests repeated qualification. To test what carries forward from a *particular* plant, hold its physics fixed and evaluate the same fitted rule on subsequent lots before giving any feedback.

[This host check](lot_controls.py) does that with the existing generator. It supplies the true density, grain intercept and hold time to every rule, with no optional assays. The two runs each contain 128 independent synthetic plants, six pilot lots and four unselected future lots per plant. Each rule receives the same current facts. The outcome stream is separate. Save the forecasts before generating the target values.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python -m investigation_env.factory.lot_controls forecast "$out/predictions.jsonl"
sha256sum "$out/predictions.jsonl" > "$out/predictions.sha256"
sha256sum -c "$out/predictions.sha256"
.venv/bin/python -m investigation_env.factory.lot_controls check "$out/predictions.jsonl"
```

The controls know the equation form. `fixed` fits the mean effects with a common population spread. `fitted` estimates variation from this plant. `foreign` fits another plant’s history. The other two assume near-zero or high variation. A separate check changes the pilot spread and treatment gain one at a time, holding the test pair fixed. Reversing the order of the pilot lots must leave predictions unchanged.

Each row reports four losses, lower is better. For untreated log coercivity the score is `log(sd) + 0.5 × ((observed − mean) / sd)²`. The Brier score averages the two squared errors for the pair passing before and after treatment. The treatment error is the absolute error in log finished over untreated coercivity. The last column prices the frozen decision against the actual simulated outcome. Average within each plant first. Intervals use 4,000 paired bootstrap samples of plants.

| Fixed spread loss minus fitted loss | Run 1, 95% interval | Run 2, 95% interval |
|---|---:|---:|
| Log coercivity score | +0.135 [0.029, 0.235] | +0.170 [0.117, 0.225] |
| Pair Brier | +0.00090 [−0.00084, 0.00257] | +0.00081 [−0.00139, 0.00304] |
| Treatment error | +0.000009 [−0.000021, 0.000037] | −0.000027 [−0.000072, 0.000018] |
| Simulated USD per pair | −68 [−232, 49] | +43 [−36, 167] |

Estimating the spread improved the coercivity score in both runs. The other differences remain uncertain. Using another plant’s pilots roughly tripled the treatment error. These comparisons isolate inference with supplied measurements. They leave image interpretation, experiment selection and investigator performance open. Public seeds allow replay. An independent challenge needs fresh cases under separate custody.

## What would establish investigator transfer?

1. Before seeing fresh lots, freeze a reusable predictor or quantitative rule with units, uncertainty, operating range and a competing explanation. Keep the investigator’s choice of methods open.
2. Have the evaluator apply that rule unchanged to unseen inputs. Withhold feedback across the group. Compare to the same investigator before evidence, a simple pilot average, fixed spread and a rule fitted to unrelated history. For evidence attribution, repeat with a relevant observation changed and a harmless change in presentation.
3. Test a manufacturing change on matched material. Freeze the predicted difference before either outcome is revealed. Report prediction, uncertainty, disposition and the cost of acquiring evidence separately. Use a separate comparison with free instrument choice to measure experimental design.
4. Report further lots at the same plant, a changed process or plant, and [independent physical tests](../REAL_DATA_BOUNDARY.md) separately. Report any refitting as adaptation. Preserve misses and the prior rule.

## Limits

The spread in coercivity between lots, 0.5% to 8% depending on the plant, is assumed. `fitted` is given the form of the right equation, which the brief does not supply, so an investigator also has to find it. Properties are at 20 °C. The simulator adds a shared lot shift to log coercivity. Finishing adds a common mean gain, a lot deviation and local scatter. Its mean log gain has no systematic dependence on dwell, density or grain size within a plant. A pilot average is therefore a serious treatment baseline. The task compares one fixed anneal with no anneal. It cannot identify a temperature response curve or establish a mechanism in manufactured magnets.
