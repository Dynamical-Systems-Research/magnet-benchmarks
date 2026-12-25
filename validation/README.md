# Validation (`validation/`)

Pre-registered blind MPMS-3 scoring protocol, audited parser diff, scorecard, and December 2026 simulation tables backing the [preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification).

[Root](../README.md) | [Data](../data/README.md) | [SEM Release](../releases/sem/README.md)

## Blind Magnetometry (`mpms3/`)

Forecasts were frozen at tag `pre-cornell-freeze-20261128` and scoring rules on December 5, 2026 before compacts `#7` and `#8` were measured on December 10, 2026.

| File | Contents |
|---|---|
| `PRE_REGISTERED_VERDICT_TEMPLATES.md` | Frozen scoring rules, `#7` density safeguard, and four verdict templates |
| `FROZEN_PROTOCOL_SHA256.txt` | Pre-measurement SHA-256 digests for parser, templates, and frozen `data/predictions.csv` |
| `ingest.py` | Maintained MPMS-3 extraction and scoring CLI. The frozen digest covers the pre-release executed parser, so reverse-applying the diff to this file does not reproduce it |
| `ingest_parser_patch_dec10.diff` | Audited parser diff adding `Measure Status = 1`, `SQUID Status = 0`, and initial descending-branch slicing |
| `scorecard.json` | Blind scorecard across all six loops (`Direct` 0.28 kOe Hci MAE, 0.31 MGOe BHmax MAE; `Delta_LPD` spans `+0.78` to `+2.07` across `#7` density sensitivity, leaving model selection inconclusive) |

```bash
# Synthetic four-outcome self-test
python validation/mpms3/ingest.py --self-test --out-dir /tmp/mpms3_check

# Reproduce the blind six-loop scorecard (verdict=neither_favored, Delta_LPD=+2.03)
D=data/raw/mpms3
python validation/mpms3/ingest.py --out-dir /tmp/mpms3_score \
  --dat $D/Sample7_MvH_293K_1s_halfmm.dat --specimen S-850-01 --temp-c 20 \
  --dat $D/Sample7_MvH_363K_1s_halfmm.dat --specimen S-850-01 --temp-c 90 \
  --dat $D/Sample7_MvH_378K_1s_halfmm.dat --specimen S-850-01 --temp-c 105 \
  --dat $D/Sample8_MvH_293K.dat --specimen S-850-02 --temp-c 20 \
  --dat $D/Sample8_MvH_363K.dat --specimen S-850-02 --temp-c 90 \
  --dat $D/Sample8_MvH_378K.dat --specimen S-850-02 --temp-c 105
```

## Simulation Tables (`december_analysis/`)

| File | Contents |
|---|---|
| `stage_progression_4um_20261204.csv` | Stage medians and 90% intervals for the 4 um route (`-0.49 kG` Direct vs `+0.55 kG` Linked across 900 C anneal) |
| `postfreeze_crossed_matrix_20261205.csv` | 472-row matrix across 208 manufacturing schedules (800 C separation vs 850 C convergence) |
| `unrun_route_stress_test_20261205.csv` | 4,000-draw stress test for an untested 825 C dwell extension (`5` to `10 min`) |
| `rq3_grain_survival_20261205.csv` | Fine-grain survival across four competing grain-growth models for 2 um feedstock |
| `rq3_ndox_crossover_20261205.csv` | Conditional Nd2O3 grain-boundary wetting oxygen ceilings across 4 to 1 um |
| `rq4_planning_accounting_20261205.csv` | Prospective pre-validation planning comparison (`8` vs `21` additional compacts) |
| `rq2_variance_budget_20261205.csv` | Paired 300 K variance decomposition across the 900 C anneal |
