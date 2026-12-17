# Experimental Data (`data/`)

Plain-numeric CSV tables and raw magnetometry traces from our joint heavy-rare-earth-free sintered NdFeB campaign with Rensselaer Polytechnic Institute and independent testing at the Cornell Center for Materials Research. Exact schemas and integrity tests live in [`../tests/test_data_integrity.py`](../tests/test_data_integrity.py).

[Back to repository root](../README.md) | [Blind validation records](../validation/README.md) | [SEM image release](../releases/sem/README.md)

## Files and How They Join

Every table links back to `specimens.csv` on `specimen_id`.

| Path | Key | Contents |
|---|---|---|
| `specimens.csv` | `specimen_id` | Master sample list across historical compacts (`HIST-A` through `HIST-E`), campaign compacts `#1` through `#9`, and milled powder feedstock |
| `density.csv` | `measurement_id` | Caliper and Archimedes density measurements across as-sintered and annealed stages |
| `magnetics.csv` | `measurement_id` | Summary magnetic properties (`Br`, `Hci`, `(BH)max`), field basis, demagnetization factor, and instrument notes |
| `curves/*.csv` | `measurement_id` | Full descending-branch SI demagnetization curves (`H_internal_A_m`, `J_T`, `branch`, `temperature_K`) |
| `raw/cornell_mpms3/` | `specimen_id` | Six raw Cornell MPMS-3 `.dat` files for `#7` and `#8` at `293`, `363`, and `378 K`, with `SHA256SUMS.txt` |
| `sps_kinetics.csv` | `specimen_id` | Reduced spark plasma sintering heating, dwell, compaction, and cooling metrics from 1 Hz logs |
| `microstructure.csv` | `measurement_id` | Measured grain and powder size summaries |
| `images.csv` | `image_id` | Metadata catalog for 170 micrographs (155 released campaign images and 15 held historical images) |
| `predictions.csv` | `prediction_id` | November 28, 2026 pre-measurement forecasts (frozen at tag `pre-cornell-freeze-20261128`) resolved against the six Cornell MPMS-3 loops (`31/36` inside 90% intervals) |

## Microscopy Images

The image files behind `images.csv` are stored outside Git to keep clones lightweight. The 155 campaign images (154 SEM micrographs and 1 optical photo of `#1`) and 154 metadata-sanitized native TIFFs are released under **CC BY 4.0** on [Hugging Face](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) and in GitHub Release [`v1.1.0`](https://github.com/Dynamical-Systems-Research/magnet-benchmarks/releases/tag/v1.1.0). Fifteen historical micrographs (`HIST-A` through `HIST-E`) remain held pending partner publication and are excluded from all archives. See [`../releases/sem/README.md`](../releases/sem/README.md) for loading and verification commands.

## Data Conventions

- **Blank cells mean missing or withheld, never zero.** In `sps_kinetics.csv`, compact `#3` (`S-750-03`) leaves temperature-derived columns blank (`temp_channel_status = absent_duplicated`) because its source temperature channel duplicated `#2`, and none of the six SPS logs include a pressure channel.
- **Measured coupons vs modeled motor grades.** All sintered specimens in `data/` are isotropic laboratory coupons (`magnetic_alignment = isotropic`, `Br <= 0.81 T` at `293` to `300 K`). They are distinct from the aligned motor-grade models (`1.3` to `1.45 T`) in [`../magnet_benchmarks/curves.py`](../magnet_benchmarks/curves.py).
- **Temperatures, units, and field basis.** Experimental tables (`magnetics.csv`, `curves/`) record `temperature_K`, while `predictions.csv` records `temperature_C` (matched within `+/-5 C` so `20 C` forecasts stay distinct from `300 K` measurements). Prospective `Br_T` and `BHmax_MGOe` forecasts score against `internal_demag_corrected` or `internal_direct` rows; demagnetization-invariant `Hci_kA_m` also scores against `applied` rows.
- **Status flags and failed runs.** Measured rows sit alongside `flagged_geometry_discrepancy` (`#3` and `#5` in `density.csv`), unmeasured historical slots (`HIST-B`), and failed synthesis runs (`#9` is recorded with `status = failed_oxidized_alpha_fe` and `failure_root_cause = unconfirmed`). All six blind Cornell MPMS-3 loops on `#7` (`S-850-01`) and `#8` (`S-850-02`) are resolved as `measured` after applying the instrument-advised `Measure Count = 12` (`Measure Status = 1`, `SQUID Status = 0`) filter.
- **Batch and piece linkage.** Shared preparation batches are labeled only when confirmed (`preparation_link_status = confirmed`); unconfirmed rows leave `preparation_group` blank. `replicate_type` and `piece_id` separate confirmed same-piece stage pairs (such as `#8`) from unconfirmed historical entries (`HIST-E` pieces `E_1` to `E_3` and `DG11-3`).
- **Unmeasured channels and historical normalizations.** Bulk alloy ICP chemistry, `O`/`C` interstitials, and polished or EBSD grain sizes for `#1` through `#8` are not yet measured (fracture-SEM surfaces are excluded from planar stereology). The archival curve `curves/dg11_3_300k_descending.csv` (`M-HIST-DG11-3`, as-sintered `HIST-E`) normalizes at `7.40 g/cm3`, `30.98 mg`, and `N = 0.36` while keeping raw `moment_emu` for alternative normalizations (`6.60 g/cm3` caliper density). Historical annealed `HIST-E` rows come from `20 C` (`293.15 K`) pulsed-field magnetometry reports on gram-scale pieces (raw traces absent; stage linkage inferred).

## Attribution

- **Historical compacts (`HIST-A` through `HIST-E`, including `DG11-3`).** Originate from Rensselaer Polytechnic Institute (Jie Lian's group). Please cite *"Microstructure Optimization of Sintered NdFeB Permanent Magnets by Spark Plasma Sintering"* (under review, *Journal of Magnetism and Magnetic Materials*).
- **Compacts `#1` through `#9` and blind magnetometry.** Collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian), with independent MPMS-3 magnetometry on `#7` and `#8` at the Cornell Center for Materials Research.
