# Real Experimental Data Boundary

Real experimental outcomes in `investigation_env` are sourced exclusively from the public campaign files committed in `magnet-benchmarks` (`data/` and `validation/cornell/`).

## Hard boundaries

1. Never train RL policies on `real_eval` cases. Synthetic Styles `A` and `B` serve training and iteration, sealed Style `C` serves external synthetic holdout, and `real/` slugs serve strictly held-out transfer evaluation.
2. Keep `real_eval` completely isolated from synthetic presets. The three real cases carry dedicated `real/` slugs (`capability_tier = "real_eval"`) that are excluded from `--tasks all` and `--tasks core` and must be logged in separate `real_episodes.jsonl` files.
3. Report the three `real/` cases individually rather than pooling them as independent trials. All three draw from a single two-specimen Cornell MPMS-3 characterization campaign (`S-850-01` and `S-850-02`).
4. Keep external mined bundles outside git. `investigation_env/trace_miner.py package` defaults to `--visibility sealed` and refuses to write inside any repository directory (targeting an external `INVESTIGATION_ENV_SEALED_MINED_DIR`). `--visibility public` is restricted to public sources and enforces `viewer_pipeline/firewall.py` and hygiene checks before writing.

## Public dataset partition

| Split | Slug / Entry Point | Source Files | Allowed Use |
|---|---|---|---|
| `real_plumbing` | `stage_real_plumbing_dg11` (pytest only) | `data/curves/dg11_3_300k_descending.csv` | Real-file parser and container I/O plumbing without touching Cornell loops |
| `real_eval` | `real/adjudicate-loops` | 6 raw `.dat` loops in `data/raw/cornell_mpms3/` plus frozen Nov 28 forecasts in `data/predictions.csv` | Held-out blind model adjudication under unmeasured specimen density |
| `real_eval` | `real/forecast-transfer` | Pre-freeze recipes/densities/magnetics in `data/{specimens,density,magnetics}.csv` graded against `validation/cornell/cornell_scorecard.json` | Held-out 18-target post-anneal transfer forecasting benchmarked against frozen Nov 28 Direct and Linked forecasts |
| `real_eval` | `real/diagnose-anomaly` | Sanitized `Sample7_MvH_293K_1s_halfmm.dat` plus unpatched pre-Dec-10 parser reproducing `validation/cornell/ingest_parser_patch_dec10.diff` | Held-out root-cause diagnosis and clean internal-field extraction |

## Opaque allow-list staging

`investigation_env/real_eval.py` stages every real file through a strict allow-list.

- Raw `.dat` sweeps keep only `SAMPLE_MASS` and numeric columns (`Temperature`, `Magnetic Field`, `Moment`, `Measure Status`, `SQUID Status`) under opaque filenames (`loop_01.dat` to `loop_06.dat` or `raw_anomalous_loop.dat`). All comments, timestamps, sample names, and instrument serial numbers are stripped.
- Pre-freeze tabular inputs strip `outcome_status`, `prediction_id`, `notes`, `ideal_cylinder_*`, and all magnetic measurements for the two held-out target specimens (`S-850-01` and `S-850-02`, staged as `TARGET-1` and `TARGET-2`).
- `real/diagnose-anomaly` stages the unpatched pre-Dec-10 extraction routine without bug hints or synthetic lab endpoints.
