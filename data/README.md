# Experimental Data (`data/`)

Plain-numeric, CRLF-delimited CSV tables from heavy-rare-earth-free sintered NdFeB experiments. Exact schemas and validation checks live in [`../tests/test_data_integrity.py`](../tests/test_data_integrity.py).

## How the Tables Connect

- `specimens.csv` is the master sample list keyed on `specimen_id`; every other table links back to it on `specimen_id`.
- `magnetics.csv` holds summary loop metrics keyed on `measurement_id`; full curve files in `curves/*.csv` link to it on `measurement_id` and `specimen_id`.
- `images.csv` catalogs microscopy metadata and SHA-256 checksums; raw image files are archived separately.

## Working with the Data

- **Blank cells.** Empty cells indicate values that are unmeasured, unconfirmed, or intentionally withheld rather than zero. In `sps_kinetics.csv`, `#3` (`S-750-03`) leaves temperature-derived columns blank (`temp_channel_status = absent_duplicated`) because the source temperature column duplicated `#2`, and none of the six SPS logs include a pressure channel.
- **Batch and piece grouping.** Shared preparation batches are labeled only when confirmed (`preparation_link_status = confirmed` in `specimens.csv`); unconfirmed rows leave `preparation_group` blank so unrelated runs are not merged by mistake. In `density.csv` and `magnetics.csv`, `replicate_type` and `piece_id` separate confirmed pairs (`#8` is a `same_piece_stage_pair`) from unconfirmed entries (historical `Sample E` `E_1` to `E_3` and `DG11-3`).
- **Measurement status and failed runs.** Rows marked `measured` sit alongside `flagged_geometry_discrepancy` (`#3` and `#5` in `density.csv`), `pending` or `unmeasured` slots, and failed synthesis runs (`#9` carries `status = failed_oxidized_alpha_fe`, `failure_mode = oxidation_alpha_fe`, and `failure_root_cause = unconfirmed`).
- **Units, temperatures, and field basis.** Curve files under `curves/*.csv` share SI core columns (`H_internal_A_m`, `J_T`, `branch`, `temperature_K`) with optional open-circuit channels (`H_applied_kOe`, `moment_emu`, `moment_se_emu`). Experimental tables (`magnetics.csv`, `curves/`) use `temperature_K`, while `predictions.csv` uses `temperature_C` (room-temperature `20 C` forecasts cover `15` to `28 C`, including `300 K`; elevated temperatures match within `+/-5 C`). Prospective internal-field forecasts in `predictions.csv` align with `magnetics.csv` rows where `field_basis` is `internal_demag_corrected` (`0 < demag_N < 1`) or `internal_direct` (closed-circuit, where `demag_N` may be blank).
- **Current scope and unmeasured properties.** All sintered specimens currently in `data/` are isotropic (`magnetic_alignment = isotropic`, `Br <= 0.81 T` at `~300 K`), distinct from the aligned motor-grade model (`1.3` to `1.45 T`) in [`../magnet_benchmarks/curves.py`](../magnet_benchmarks/curves.py). Bulk alloy ICP chemistry, `O`/`C` interstitials, and polished or EBSD grain sizes for `#1` through `#8` are not yet measured (fracture-SEM surfaces are excluded from stereology). For `M-HIST-DG11-3`, `curves/dg11_3_300k_descending.csv` normalizes at `7.40 g/cm3`, `30.98 mg`, and `N = 0.36` while keeping raw `moment_emu` for alternative normalizations (`6.60 g/cm3` caliper density); its parent body and heat-treatment stage remain unconfirmed.
