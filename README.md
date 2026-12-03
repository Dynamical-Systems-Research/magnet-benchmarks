![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records and a standalone Python demagnetization model for heavy-rare-earth-free permanent magnets.

High-temperature electric motors typically add dysprosium or terbium to keep neodymium magnets from losing strength when hot. This repository pairs sintered magnet laboratory measurements with a lightweight physics model so researchers can study how grain structure, surface finishing, and alternative alloy chemistries behave under realistic motor operating conditions.

## What Is Included

- **Experimental data** in `data/` stored as plain-numeric CSV tables that join cleanly on `specimen_id` (see [`data/README.md`](data/README.md) for table guide and notes)

| File | Rows | Contents |
|---|---|---|
| `data/specimens.csv` | 16 | 15 isotropic sintered NdFeB specimens and 1 milled powder feedstock, process history, batch links, and failure tags |
| `data/density.csv` | 17 | Geometric and Archimedes densities, `#8` paired post-anneal jump, and geometry-discrepancy flags |
| `data/magnetics.csv` | 14 | Isotropic magnetic summaries (`293` to `300 K`), `mass_mg`, `field_basis`, pending `#7`/`#8` entries, and failed `#9` entry |
| `data/curves/dg11_3_300k_descending.csv` | 1,799 | Measured `300 K` descending VSM branch (`H_internal_A_m`, `J_T`) plus raw applied field and moment |
| `data/sps_kinetics.csv` | 6 | OCR-cleaned heating, dwell, compaction, and cooling summaries for `#1` through `#6` |
| `data/microstructure.csv` | 6 | Quantitative polished-BSE anchors and an imaging-contrast diagnostic |
| `data/images.csv` | 170 | Microscopy metadata and SHA-256 checksums (raw image files archived separately) |
| `data/predictions.csv` | 36 | Pre-registered prospective isotropic forecasts for `#7` and `#8` at `20`, `90`, and `105 C` |

- **Reference curve model** in `magnet_benchmarks/` providing a `numpy`-only model of aligned heavy-rare-earth-free NdFeB demagnetization across temperature, opposing fields, field angles, and thin-part surface grinding.
- **Automated tests** in `tests/` verifying curve physics, CSV schemas, foreign-key joins, and public-release hygiene.

## Important Data Notes

- **Isotropic lab data vs aligned motor model.** All sintered specimens in `data/` are isotropic NdFeB coupons (up to `0.81 T` remanence at `293` to `300 K`). The Python model simulates aligned motor-grade magnets (`1.3` to `1.45 T`), which require grain alignment during pressing or hot deformation.
- **Replicates, failures, and unmeasured fields.** Unconfirmed preparation and piece links remain blank; filter on `preparation_link_status = confirmed` before grouping by batch (`#8` density is a confirmed same-fragment pair, while historical `Sample E` entries `E_1` to `E_3` stay `unconfirmed`). Specimen `#9` (`oxidation_alpha_fe`, root cause `unconfirmed`) sits alongside dense `#8` (`7.58 g/cm3`, `99.0%` TD after `900 C` anneal) so process limits stay explicit. Fracture-SEM surfaces on `#1` through `#8` are excluded from quantitative grain stereology.
- **Pre-registered forecasts.** `data/predictions.csv` records timestamped prospective forecasts from two external isotropic models (separate from `magnet_benchmarks/curves.py`) for `#7` and `#8` at `20`, `90`, and `105 C`. Measured loops will be appended to `data/` and scored automatically against `data/magnetics.csv` within `+/-5 C` (requiring internal field for `Br_T` and `BHmax_MGOe`, while allowing `applied` field for demagnetization-invariant `Hci_kA_m` where `M = 0`).
- **Measured curves (`data/curves/`).** Curve files share an SI core (`H_internal_A_m`, `J_T`, `branch`) with optional open-circuit VSM/SQUID channels so both open-circuit traces and future closed-circuit ASTM A977 loops use one schema. `dg11_3_300k_descending.csv` normalizes `M-HIST-DG11-3` at `7.40 g/cm3`, `30.98 mg`, and `N = 0.36` while retaining raw `moment_emu` for alternative normalizations (such as `6.60 g/cm3` caliper density); it is confirmed as as-sintered `Sample E` (sub-label equivalence to `E_1`..`E_3` remains unconfirmed). Historical annealed `Sample E` rows reflect `20 C` (`293.15 K`) pulsed-field magnetometer (PFM) reports on gram-scale pieces (raw PFM traces absent; stage linkage inferred), so comparing as-sintered `300 K` VSM against annealed `293 K` PFM spans both temperature and instrument.
- **SPS kinetics (`data/sps_kinetics.csv`).** Summaries are extracted from archived 1 Hz video-OCR logs by dropping blanks, filtering digit-flip and decimal-drop spikes, and isolating early operator displacement zero-resets. Heating rate fits the pre-dwell ramp, dwell duration spans the peak plateau, `initial_30s_cooling_rate_C_per_min` is the positive `-dT/dt` OLS slope over the first `30 s` after dwell end, and `compaction_jump_mm` measures the baseline-to-plateau rise across the cooling compaction ramp. Specimen `#3`'s temperature fields are withheld (`absent_duplicated`) because its source temperature column duplicated `#2`, and all six logs lack a pressure channel.

## Benchmark Operating Regime and Open Questions

Thin permanent magnets (`1.5 to 3.0 mm`) in high-efficiency motors and actuators experience correlated axial and transverse demagnetizing fields at elevated temperature (`90 to 150 C`), not room-temperature axial fields alone. Combining worst-case axial field magnitudes with worst-case field angles independently inflates the total driving field as `1 / cos(angle)`, so realistic evaluation uses paired internal `(H_parallel, H_perp)` operating points (typically low obliquity under `10 degrees` in the interior and `15 to 25 degrees` near corners).

As an illustrative `2.0 mm` wide-gap benchmark at `90 to 105 C` against heavy-rare-earth-free `N42` (`virgin_n42_baseline`, `1.31 T` and `12.7 kOe` bulk at `20 C`), typical open-circuit internal fields sit near `(-350 to -400, <50) kA/m` in the interior and around `(-400, +150) kA/m` (about `20 degrees`) at corners, with stator reaction adding under `50 kA/m` reverse in coreless designs and higher reverse loads in iron-cored actuators.

Two open questions guide active work

1. **Microstructure and machined-surface limits in heavy-rare-earth-free NdFeB (`90 to 105 C`).** Across realistic oblique operating points, how strongly do grain-size uniformity, grain-boundary isolation, and a `10 to 20 um` grinding-damaged surface layer shift the hot knee and permanent return loss? On a `2.0 mm` slice in the built-in presets, `virgin_n52_high_br` drops to a `105 C` axial knee of `278 kA/m` and suffers severe reversal under `(-400, +150) kA/m`, whereas `virgin_n48h_gb_engineered` holds a `672 kA/m` axial knee (`10 um` skin) to `666 kA/m` (`20 um` skin) while doubling modeled permanent cold-return loss from `2.2%` to `4.4%`. Because `curves.py` treats bulk and damaged skin as uncoupled parallel fractions with full antiparallel reversal, whether reversal in a `10 to 20 um` ground layer stays localized, relaxes on cooldown, or cascades into intact bulk grains remains an open modeling and experimental question.
2. **Alternative rare-earth-lean and rare-earth-free magnets (`105 to 120 C` and above).** Which candidate phases (such as `Sm-Fe-N`, `ThMn12`-type `Y-Fe-Co`, or transition-metal borides) sustain high working polarization (`>= 1.1 T`) with under `1%` permanent cold-return loss under realistic `15 to 25 degree` oblique fields while remaining consolidatable into dense aligned magnets via powder metallurgy, spark plasma sintering, or rapid solidification?

## Quick Start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

Evaluate a `2.0 mm` machined magnet through a `105 C` oblique excursion (`-400 kA/m` axial and `+150 kA/m` transverse, about `20.6 degrees`)

```python
from magnet_benchmarks import (
    AlignedCurveModel,
    PRESET_MICROSTRUCTURES,
    transfer_parent_block_to_part,
)

parent = AlignedCurveModel(PRESET_MICROSTRUCTURES["virgin_n48h_gb_engineered"])
part = transfer_parent_block_to_part(
    parent,
    thickness_m=0.002,
    damaged_skin_m=15e-6,
    coating_thickness_m=25e-6,
)

c20 = part.emit_curve_record(20.0)
c105 = part.emit_curve_record(105.0)
j_ret = part.J_return(
    0.0,
    20.0,
    excursion_T_C=105.0,
    excursion_H_parallel_A_m=-400_000.0,
    excursion_H_perp_A_m=150_000.0,
)
loss_pct = 100.0 * (1.0 - j_ret / part.J_descending(0.0, 20.0))
print(round(c20.metrics["jr_T"], 4), round(c105.metrics["hk90_kOe"], 2), round(loss_pct, 3))
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
