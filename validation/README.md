# Blind Validation and December Simulation Records (`validation/`)

This directory holds the pre-registered Cornell MPMS-3 scoring protocol, the audited extraction-parser diff, the blind validation scorecard, and the December 2026 simulation tables backing the [preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification).

[Back to repository root](../README.md) | [Experimental CSV data](../data/README.md) | [SEM image release](../releases/sem/README.md)

## Blind Magnetometry Validation (`cornell/`)

Before compacts `#7` and `#8` were measured at the Cornell Center for Materials Research on December 10, 2026, predictions were frozen at tag `pre-cornell-freeze-20261128` and scoring rules were recorded on December 5, 2026.

| File | Contents |
|---|---|
| `PRE_REGISTERED_VERDICT_TEMPLATES.md` | Frozen scoring rules, `#7` density-sensitivity safeguard, and verdict templates recorded before measurement |
| `FROZEN_PROTOCOL_SHA256.txt` | Pre-measurement checksums covering the original parser, verdict templates, and frozen November 28 `data/predictions.csv` |
| `ingest_cornell_mpms3.py` | Executed MPMS-3 extraction and scoring script using repo-relative defaults |
| `ingest_parser_patch_dec10.diff` | Unified diff between the pre-measurement parser and the executed parser adding instrument-advised `Measure Status = 1` and `SQUID Status = 0` filtering plus initial descending-branch selection |
| `cornell_scorecard.json` | Complete blind scorecard across all six loops (`Direct` 0.28 kOe coercivity MAE and 0.31 MGOe energy-product MAE; model-comparison score moves from `+0.78` to `+2.07` across the `+2.0` threshold under `#7` density sensitivity, leaving model selection inconclusive) |

To reproduce the scorecard from the raw Cornell `.dat` files in `data/raw/cornell_mpms3/`, run the ingestion script from the repository root.

```bash
python validation/cornell/ingest_cornell_mpms3.py
```

## December 2026 Simulation Tables (`december_analysis/`)

| File | Contents |
|---|---|
| `stage_progression_4um_20261204.csv` | Stage-by-stage 4 um reference route medians and 90% intervals (`-0.49 kG` Direct vs `+0.55 kG` Structure-linked remanence shift across the 900 C anneal) |
| `postfreeze_crossed_matrix_20261205.csv` | 472-row crossed screening matrix spanning 208 manufacturing schedules, including the 800 C compact `#4` annealing separation (`6.23`, `6.66`, and `7.56 g/cm3` at 1 h; `6.53`, `6.70`, and `7.58 g/cm3` at 2 h) and 850 C convergence |
| `unrun_route_stress_test_20261205.csv` | 4,000-draw stress test of the untested 825 C dwell extension (`5` to `10 min`, raising modeled `P(rho >= 7.40 g/cm3)` from `67%` to `80%` under linear cooling and `62%` to `77%` under logarithmic cooling) plus secondary 850 C checks |
| `rq3_grain_survival_20261205.csv` | Fine-grain survival across four competing annealing grain-growth models for 2 um feedstock (`2.93`, `2.56`, `2.09`, and `2.04 um` medians; `1%`, `12%`, `41%`, and `46%` probability at or below 2 um) |
| `rq3_ndox_crossover_20261205.csv` | Conditional Nd2O3 grain-boundary wetting oxygen ceilings (`4,444` to `306 ppm O` for N45 across 4 to 1 um; excess Nd depleted at `5,823 ppm O`) |
| `rq4_planning_accounting_20261205.csv` | Prospective pre-validation planning comparison (`8` vs `21` additional sintered compacts; `17` vs `30` cumulative) |
| `rq2_variance_budget_20261205.csv` | Paired and conditioned 300 K variance decomposition (`93.1%` to `97.4%` paired coercivity-shift variance cancellation vs `45.5%` to `53.6%` remanence across 900 C) |
