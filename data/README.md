# Experimental Data (`data/`)

Plain-numeric, CRLF-delimited CSV tables for heavy-rare-earth-free sintered NdFeB experiments. Authoritative schemas, controlled vocabularies, and cross-table invariants live in [`../tests/test_data_integrity.py`](../tests/test_data_integrity.py).

## Table Relationships

- `specimens.csv` is the parent table keyed on `specimen_id`; every other table joins to it on `specimen_id`.
- `magnetics.csv` is keyed on `measurement_id`; every curve file in `curves/*.csv` joins to it on `measurement_id` and `specimen_id`.
- `images.csv` indexes microscopy metadata and SHA-256 checksums; raw image files are archived separately.

## Rules for Loading and Analysis

- **Blank cells mean unknown, unmeasured, or withheld.** Never impute `0` or group on blank strings. In `sps_kinetics.csv`, `#3` (`S-750-03`) leaves temperature-derived columns blank (`temp_channel_status = absent_duplicated`) because its source temperature column duplicated `#2`, and all six SPS logs lack a pressure channel.
- **Avoid correlation neglect when grouping.** Group by preparation batch only where `preparation_link_status = confirmed` in `specimens.csv`. Check `replicate_type` and `piece_id` in `density.csv` and `magnetics.csv` before treating rows as independent bodies (`#8` density is a confirmed `same_piece_stage_pair`; historical `Sample E` `E_1` to `E_3` and `DG11-3` remain `unconfirmed`).
- **Filter explicitly on `status`.** Separate `measured` rows from `flagged_geometry_discrepancy` (`#3` and `#5` in `density.csv`), `pending` or `unmeasured` rows, and process-limit failures (`status = failed_oxidized_alpha_fe`, `failure_mode = oxidation_alpha_fe`, `failure_root_cause = unconfirmed` on `#9`).
- **Units, temperatures, and field basis.** `curves/*.csv` stores SI core fields (`H_internal_A_m`, `J_T`, `branch`, `temperature_K`) plus optional open-circuit channels (`H_applied_kOe`, `moment_emu`, `moment_se_emu`). `magnetics.csv` and `curves/` use `temperature_K`, while `predictions.csv` uses `temperature_C` (`20 C` matches `15` to `28 C`, including `300 K`; higher temperatures match within `+/-5 C`). Score `predictions.csv` only against `magnetics.csv` rows where `field_basis` is `internal_demag_corrected` (`0 < demag_N < 1`) or `internal_direct` (closed-circuit, `demag_N` may be blank).
- **Physical scope and unmeasured fields.** All sintered specimens currently in `data/` are isotropic (`magnetic_alignment = isotropic`, `Br <= 0.81 T` at `~300 K`), separate from the aligned motor-grade model (`1.3` to `1.45 T`) in [`../magnet_benchmarks/curves.py`](../magnet_benchmarks/curves.py). Bulk alloy ICP chemistry, `O`/`C` interstitials, and polished or EBSD grain sizes for `#1` through `#8` are not yet measured (fracture-SEM surfaces are excluded from stereology). On `M-HIST-DG11-3`, `curves/dg11_3_300k_descending.csv` uses `7.40 g/cm3`, `30.98 mg`, and `N = 0.36` while keeping raw `moment_emu` for alternative normalizations (`6.60 g/cm3` caliper density); its parent body and stage remain unconfirmed.
