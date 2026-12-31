# Experimental Data (`data/`)

Plain-numeric CSV tables and raw MPMS-3 traces from our sintered NdFeB campaign. Schemas and integrity checks live in [`../tests/test_data_integrity.py`](../tests/test_data_integrity.py).

[Root](../README.md) | [Validation](../validation/README.md) | [SEM Release](../releases/sem/README.md)

## Files

Every table joins to `specimens.csv` on `specimen_id`.

| Path | Key | Contents |
|---|---|---|
| `specimens.csv` | `specimen_id` | Master sample list (`HIST-A` through `HIST-E`, `#1` through `#9`, milled feedstock) |
| `density.csv` | `measurement_id` | Caliper and Archimedes densities across as-sintered and annealed stages |
| `magnetics.csv` | `measurement_id` | Summary magnetic properties (`Br`, `Hci`, `(BH)max`), field basis, demag factor, and status |
| `curves/*.csv` | `measurement_id` | Full descending-branch SI demagnetization curves (`H_internal_A_m`, `J_T`, `branch`, `temperature_K`) |
| `raw/mpms3/` | `specimen_id` | Six raw MPMS-3 `.dat` loops for `#7` and `#8` (`293`, `363`, `378 K`) plus `SHA256SUMS.txt` |
| `sps_kinetics.csv` | `specimen_id` | Reduced 1 Hz spark plasma sintering heating, dwell, compaction, and cooling metrics |
| `microstructure.csv` | `measurement_id` | Measured grain and powder size summaries |
| `images.csv` | `image_id` | Catalog for 170 micrographs (155 released CC BY 4.0, 15 historical withheld) |
| `predictions.csv` | `prediction_id` | Pre-measurement forecasts frozen at git tag `pre-cornell-freeze-20261128`, scored against the six blind MPMS-3 loops (`31/36` inside 90% intervals) |

## Microscopy Images

Image binaries stay outside Git. The 155 campaign images (154 SEM + 1 optical) and 154 metadata-sanitized TIFFs live under CC BY 4.0 on [Hugging Face](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) and GitHub Release [`v1.1.0`](https://github.com/Dynamical-Systems-Research/magnet-benchmarks/releases/tag/v1.1.0). See [`../releases/sem/README.md`](../releases/sem/README.md) to fetch and verify them.

## Conventions

- **Blank means missing or withheld, never zero.** In `sps_kinetics.csv`, `#3` (`S-750-03`) leaves temperature metrics blank (`temp_channel_status = absent_duplicated`), and SPS logs have no pressure channel.
- **Coupon and part evidence.** Specimens in `data/` are isotropic coupons (`Br <= 0.81 T` at `293` to `300 K`). The [motor model](../magnet_benchmarks/curves.py) assumes aligned material (`1.3` to `1.45 T`). Testing transfer requires matched measurements on an aligned parent block and its finished parts under the intended field and temperature history.
- **Units and field basis.** `magnetics.csv` and `curves/` use `temperature_K`; `predictions.csv` uses `temperature_C` (matched within `+/-5 C`). `Br_T` and `BHmax_MGOe` score against internal-field rows; `Hci_kA_m` also scores against applied rows.
- **Failed runs and filters.** Includes geometry flags (`#3`, `#5`), unmeasured historical slots (`HIST-B`), failed synthesis (`#9`, `failed_oxidized_alpha_fe`), and all six blind MPMS-3 loops resolved after `Measure Status = 1` and `SQUID Status = 0` filtering.
- **Unmeasured channels and linkage.** ICP chemistry, `O`/`C` interstitials, and planar EBSD grain sizes for `#1` through `#8` are unmeasured. Shared preparation groups are populated only when `preparation_link_status = confirmed`. `curves/dg11_3_300k_descending.csv` normalizes at `7.40 g/cm3`, `30.98 mg`, `N = 0.36` while preserving raw `moment_emu`.

## Attribution

- **Compacts `#1` through `#9` and blind magnetometry.** Sintering, annealing, density, and microscopy were collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian). Independent blind MPMS-3 magnetometry on `#7` and `#8` was performed at the Cornell Center for Materials Research (Steve Kriske, specimen sectioning by John Grazul).
- **Historical compacts (`HIST-A` through `HIST-E`, including `DG11-3`).** Originate from Rensselaer Polytechnic Institute (Jie Lian's group). Please cite *"Microstructure Optimization of Sintered NdFeB Permanent Magnets by Spark Plasma Sintering"* (under review, *Journal of Magnetism and Magnetic Materials*).

## Citation and licenses

```bibtex
@misc{barnes2026reasoning,
  author       = {Barnes, Jarrod and Wu, Ziyi and Fox, Nicolas and Sharma, Saurabh and Lian, Jie},
  title        = {Reasoning Under Variation in Closed-Loop Materials Qualification With Physics-Grounded Digital Twins},
  year         = {2026},
  month        = dec,
  howpublished = {alphaXiv preprint 2612.closed-loop-materials-qualification},
  url          = {https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification}
}
```

### Licenses

Apache License 2.0 ([`LICENSE`](../LICENSE)) covers code, models, and docs. CC BY 4.0 covers data in `data/` and `validation/`, `sem_env/real_metadata.json`, and the released SEM dataset.
