# Blind Validation and December Simulation Records

This directory archives the pre-registered Cornell MPMS-3 scoring protocol, auditable parser patch, and December 2026 simulation tables backing the preprint.

## `cornell/`

- `PRE_REGISTERED_VERDICT_TEMPLATES.md` Frozen scoring rule, density-sensitivity safeguard, and verdict templates recorded on December 5, 2026 prior to Cornell acquisition on December 10, 2026.
- `FROZEN_PROTOCOL_SHA256.txt` Pre-measurement SHA-256 checksums linking the pre-patch parser (`f0f414e9...`), verdict templates (`41dce313...`), and November 28 `data/predictions.csv` at tag `pre-cornell-freeze-20261128` (`9225e85c...`).
- `ingest_cornell_mpms3.py` Executed MPMS-3 extraction and scoring script configured with repo-relative defaults.
- `ingest_parser_patch_dec10.diff` Unified diff between the pre-measurement parser and the executed parser adding instrument-advised `Measure Status = 1` and `SQUID Status = 0` filtering plus initial descending-branch selection.
- `cornell_scorecard.json` Complete scored blind output across all six loops (`Direct` 0.283 kOe Hci MAE, 0.307 MGOe BHmax MAE, nominal composite delta-LPD +2.026 sweeping +0.775 to +2.069 under `#7` density sensitivity, verdict `neither_favored`).

## `december_analysis/`

- `stage_progression_4um_20261204.csv` December 4 stage-by-stage 4 um reference route medians and 90% intervals (`-0.49 kG` Direct vs `+0.55 kG` Structure-linked remanence shift across the 900 C anneal).
- `postfreeze_crossed_matrix_20261205.csv` December 5 472-row crossed screening matrix spanning 208 distinct manufacturing schedules, including the 800 C compact `#4` annealing separation (`6.23`, `6.66`, `7.56 g/cm3` at 1 h; `6.53`, `6.70`, `7.58 g/cm3` at 2 h) and 850 C convergence.
- `unrun_route_stress_test_20261205.csv` December 5 4,000-draw stress test for the untested 825 C cooling-load dwell extension (`5` to `10 min`, lifting `P(rho >= 7.40 g/cm3)` from `67%` to `80%` under linear cooling and `62%` to `77%` under logarithmic cooling) alongside secondary 850 C reference-route checks.
- `rq3_grain_survival_20261205.csv` December 5 fine-grain survival across four competing annealing grain-growth models for 2 um feedstock (`2.93`, `2.56`, `2.09`, `2.04 um` medians; `1%`, `12%`, `41%`, `46%` probability at or below 2 um).
- `rq3_ndox_crossover_20261205.csv` Conditional Nd2O3 grain-boundary wetting oxygen ceilings (`4,444` to `306 ppm O` for N45 across 4 to 1 um, excess Nd depleted at `5,823 ppm O`).
- `rq4_planning_accounting_20261205.csv` Prospective pre-validation planning comparison (`8` vs `21` additional sintered compacts, `17` vs `30` cumulative).
- `rq2_variance_budget_20261205.csv` Paired and conditioned 300 K variance decomposition (`93.1%` to `97.4%` paired coercivity-shift variance cancellation vs `45.5%` to `53.6%` remanence across 900 C).
