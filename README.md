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

To evaluate thin heavy-rare-earth-free magnets under realistic wide-gap coreless motor duty rather than room-temperature ratings alone, we use an independent thin-segment benchmark sweep covering flat axial magnets (`1.5 to 3.0 mm` thick) at low permeance coefficients (`0.5 to 1.0`), corresponding to opposing axial fields around `-350 to -550 kA/m` (`-4.4 to -6.9 kOe`), corner field angles up to `15 to 30 degrees`, and added reverse field from winding current under `50 kA/m`. Baseline reference is heavy-rare-earth-free `N42` (`1.31 T`, `12.7 kOe` bulk at `20 C` in `virgin_n42_baseline`), evaluated at `90` and `105 C`, with next-generation screening at `120 C`.

Two open questions guide active work

1. **Hot stability in heavy-rare-earth-free NdFeB (`90 to 105 C`).** On `1.5 to 3.0 mm` thin magnets under `-350 to -550 kA/m` and `0 to 30 degree` field angles, how strongly do grain-size uniformity, grain-boundary isolation, and a `10 to 20 um` grinding-damaged surface layer shift the hot knee and permanent return loss? In the built-in presets on a `2.0 mm` slice, `virgin_n52_high_br` drops to a `105 C` axial knee (zero transverse field) of `278 kA/m`, whereas `virgin_n48h_gb_engineered` holds a `105 C` axial knee of `672 kA/m` (`10 um` skin) to `666 kA/m` (`20 um` skin). Under a `105 C` excursion at `-450 kA/m` axial and `50 kA/m` transverse, `virgin_n52_high_br` suffers severe permanent loss, while doubling the damaged layer on `virgin_n48h_gb_engineered` from `10` to `20 um` doubles modeled permanent return loss from `2.2%` to `4.4%`.
2. **Higher-temperature screening (`120 C`).** Against that same wide-gap load line, which 1 or 2 non-heavy-rare-earth boride or `Y-Fe-Co` candidates target `1.25 to 1.35 T` finished-magnet remanence at `20 C` (roughly `1.45 to 1.60 T` intrinsic saturation polarization depending on texture and density), maximize working polarization `J` at `120 C` under `-400 to -550 kA/m` with under `1%` permanent return loss at `20 C`, and remain practical via powder metallurgy or arc melting?

## Quick Start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

Evaluate a `2.0 mm` machined magnet through a `105 C` excursion at `-400 kA/m` axial and `50 kA/m` transverse field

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
    excursion_H_perp_A_m=50_000.0,
)
loss_pct = 100.0 * (1.0 - j_ret / part.J_descending(0.0, 20.0))
print(round(c20.metrics["jr_T"], 4), round(c105.metrics["hk90_kOe"], 2), round(loss_pct, 3))
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
