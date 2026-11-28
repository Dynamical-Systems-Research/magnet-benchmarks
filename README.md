![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records and a standalone Python demagnetization model for heavy-rare-earth-free permanent magnets.

High-temperature electric motors typically add dysprosium or terbium to keep neodymium magnets from losing strength when hot. This repository pairs sintered magnet laboratory measurements with a lightweight physics model so researchers can study how grain structure, surface finishing, and alternative alloy chemistries behave under realistic motor operating conditions.

## What Is Included

- **Experimental data** in `data/` covering 15 isotropic sintered NdFeB specimens, 1 ball-milled powder feedstock, density measurements, room-temperature magnetic tests, a measured `300 K` descending VSM branch in `data/curves/dg11_3_300k_descending.csv`, an OCR-cleaned SPS kinetics summary for `#1` through `#6` in `data/sps_kinetics.csv`, microstructure notes, a microscopy metadata catalog (SHA-256 checksums and detector settings; raw image pixels are archived separately), and pre-registered predictions in `data/predictions.csv`. All numeric columns contain plain numbers or empty values so tables load directly in Python, and every child table joins cleanly on `specimen_id`.
- **Reference curve model** in `magnet_benchmarks/` providing a `numpy`-only model of how aligned heavy-rare-earth-free NdFeB magnets demagnetize across temperature, opposing fields, field angles, and thin-part surface grinding.
- **Automated tests** in `tests/` checking physical monotonicity, thermal return behavior, curve contracts, CSV schemas, foreign-key joins, and public-release cleanliness.

## Important Data Notes

- **Isotropic lab samples vs aligned motor magnets.** All sintered specimens currently in `data/` are isotropic NdFeB coupons (unaligned grains, up to `0.81 T` remanence at `~300 K`). The Python model simulates aligned motor-grade magnets (`1.3` to `1.45 T`), which require grain alignment during pressing or hot deformation.
- **Replicate grouping and batch provenance.** `data/specimens.csv` records `powder_lot_id`, `preparation_group`, and `preparation_link_status`, leaving unconfirmed group and lot IDs blank; filter to `preparation_link_status = confirmed` before grouping by preparation so unrelated runs are never merged. `data/density.csv` and `data/magnetics.csv` add `piece_id` and `replicate_type`, separating `#8`'s confirmed same-fragment Archimedes density pair (`S-850-02-frag-archimedes`) from historical `Sample E` entries (`E_1`, `E_2`, `E_3` in notes, `replicate_type = unconfirmed`).
- **Failed runs and unmeasured fields are explicit.** `data/specimens.csv` carries machine-readable `failure_mode` and `failure_root_cause` fields (blank for non-failed runs). Specimen `#9` (`S-850-03`, sintered from refined ball-milled powder at `850 C`) carries `failure_mode = oxidation_alpha_fe` and `failure_root_cause = unconfirmed`, joining on `specimen_id` to failed blank rows in `data/density.csv` and `data/magnetics.csv`. High-density runs (`#8` reached `7.58 g/cm3`, `99.0%` theoretical density after `900 C` annealing) sit alongside it so models can be tested against real synthesis limits. Quantitative polished/EBSD grain sizes are not yet measured for `#1` through `#8` because fracture-SEM surfaces are excluded from stereology.
- **Pre-registered forecasts.** `data/predictions.csv` stores timestamped forecasts from submitted external models separate from `magnet_benchmarks/curves.py`. The table currently holds prospective isotropic magnetic forecasts for `#7` and `#8` at `20`, `90`, and `105 C` from two competing models (direct empirical and structure-linked micromagnetic), and measured loops will be appended to `data/` as they arrive.
- **Measured curves and magnetic field basis.** Every CSV in `data/curves/` shares a core SI schema (`point_index`, `measurement_id`, `specimen_id`, `branch`, `temperature_K`, `H_internal_A_m`, `J_T`) with optional instrument channels (`H_applied_kOe`, `moment_emu`, `moment_se_emu`), accommodating both open-circuit VSM/SQUID traces and future closed-circuit ASTM A977 curves in one contract. In `data/magnetics.csv`, nullable `mass_mg` records sample mass for moment normalization and `field_basis` (`applied`, `internal_demag_corrected`, `internal_direct`, `unspecified`, or blank on non-measured rows) identifies internal-field forecast eligibility (`internal_demag_corrected` requires `0 < demag_N < 1`; `internal_direct` allows blank `demag_N`). The 1,799-point descending curve linked to `M-HIST-DG11-3` (`HIST-DG11-3`) reports `H_internal_A_m` and `J_T` at `7.40 g/cm3`, `mass_mg = 30.98`, and `demag_N = 0.36` alongside raw `H_applied_kOe`, `moment_emu`, and `moment_se_emu` so alternative normalizations (such as the `6.60 g/cm3` caliper density from `30.98 mg` and `1.81 x 1.80 x 1.44 mm`) can be recomputed directly while the parent body and heat-treatment stage remain unconfirmed.
- **SPS kinetics extraction and caveats.** In `data/sps_kinetics.csv`, 1 Hz video-OCR logs (archived separately) are cleaned by dropping blank rows, rejecting single-frame and burst digit-flip or decimal-drop spikes, and separating early operator displacement zero-resets (`ocr_filtered_zero_step`) from cooling-stage compaction. From the cleaned traces, `heating_rate_C_per_min` fits the pre-dwell ramp, `dwell_duration_s` spans the plateau around `dwell_T_median_C` until cooling starts, and `initial_30s_cooling_rate_C_per_min` reports the positive `-dT/dt` OLS slope over the first `30 s` of elapsed log time after dwell end. For displacement, `compaction_onset_t_s` and `compaction_duration_s` bound the active cooling-stage compaction ramp while `compaction_jump_mm` measures the net positive rise from pre-compaction baseline to post-compaction plateau. The table carries explicit channel-quality flags, leaves `#3`'s temperature-derived fields blank (`temp_channel_status = absent_duplicated`) because its source temperature column duplicated `#2`, and marks `pressure_channel_present = false` across all six runs.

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
