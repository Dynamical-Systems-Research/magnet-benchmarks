# Real Data Boundary

Real outcomes in `investigation_env` come strictly from the public campaign files committed in `data/` and `validation/mpms3/`.

## Rules

1. Never train RL on `real_eval`. Train on synthetic Styles `A` and `B`, hold out external Style `C`, and keep `real/` strictly for transfer checks.
2. Keep `real_eval` isolated from synthetic presets (`--tasks all` and `--tasks core` exclude `real/`; log real runs separately).
3. Report the three `real/` checks individually rather than pooling them as independent trials (all three come from one two-specimen MPMS-3 campaign, `S-850-01` and `S-850-02`).
4. Keep private mined bundles outside git. `investigation_env/miner.py package` defaults to `--visibility sealed` and refuses any path inside a git repository (pass `--out-dir` or set `INVESTIGATION_ENV_SEALED_MINED_DIR` to an outside path). `--visibility public` enforces `viewer_pipeline/firewall.py` and hygiene checks.

## Split

| Split | Entry | Source | Use |
|---|---|---|---|
| `real_plumbing` | `stage_real_plumbing_dg11` (`pytest`) | `data/curves/dg11_3_300k_descending.csv` | Real-file parser and I/O plumbing |
| `real_eval` | `real/adjudicate-loops` | `data/raw/mpms3/*.dat` + `data/predictions.csv` | Blind model adjudication under unmeasured density |
| `real_eval` | `real/diagnose-anomaly` | `Sample7_MvH_293K_1s_halfmm.dat` + unpatched parser | Root-cause diagnosis reproducing `validation/mpms3/ingest_parser_patch_dec10.diff` |
| `real_eval` | `real/forecast-transfer` | `data/{specimens,density,magnetics}.csv` vs `validation/mpms3/scorecard.json` | 18-target post-anneal interval forecasting |

## Allow-List Staging

[`real.py`](real.py) stages every real file through a strict allow-list.

- `.dat` loops keep only `SAMPLE_MASS` and numeric sweep columns under opaque filenames (`loop_01.dat` to `loop_06.dat`, `raw_anomalous_loop.dat`), stripping comments, timestamps, sample names, and serial numbers.
- Tabular inputs strip `outcome_status`, `prediction_id`, `notes`, `ideal_cylinder_*`, and all target magnetic rows (`S-850-01` and `S-850-02` staged as `TARGET-1` and `TARGET-2`).
- `real/diagnose-anomaly` stages the unpatched extraction routine with zero bug hints or synthetic labs.
