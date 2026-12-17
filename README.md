![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records, a standalone Python demagnetization model, and a 3D finite-element viewer for heavy-rare-earth-free permanent magnets.

High-temperature electric motors typically rely on dysprosium or terbium to keep neodymium magnets from demagnetizing under heat and reverse field. This repository pairs experimental measurements from our joint heavy-rare-earth-free sintered NdFeB campaign with Rensselaer Polytechnic Institute (Jie Lian's group) and independent magnetometry at the Cornell Center for Materials Research with physics models, pre-registered forecasts, and 3D motor benchmarks.

[Lab Notebook](https://dynamicalsystems.ai/lab-notebook) ·
[Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001) ·
[Gibbs Platform](https://github.com/Dynamical-Systems-Research/gibbs)

## Repository Layout

| Path | Contents | Guide |
|---|---|---|
| `data/` | Plain-numeric CSV records of isotropic sintered NdFeB coupons (`specimens`, `density`, `magnetics`, `curves`, `sps_kinetics`, `microstructure`, `images`, resolved `predictions`) plus raw Cornell MPMS-3 `.dat` files under `data/raw/cornell_mpms3/` | [`data/README.md`](data/README.md) |
| `releases/sem/` | Public manifest for the companion SEM microscopy release (`v1.1.0`, CC BY 4.0) checked by the standard-library helper `magnet_benchmarks/sem_release.py` | [`releases/sem/README.md`](releases/sem/README.md) |
| `skills/sem-grain-mapping/` | Open SEM grain-boundary mapping skill (`SKILL.md`) and independent blinded evaluation rubric (`RUBRIC.md`) | [`skills/sem-grain-mapping/SKILL.md`](skills/sem-grain-mapping/SKILL.md) |
| `validation/` | Pre-registered Cornell scoring protocol, parser diff, scorecard, and December 2026 simulation tables backing the preprint | [`validation/README.md`](validation/README.md) |
| `magnet_benchmarks/` | `numpy`-only aligned NdFeB demagnetization model across temperature, paired `(H_parallel, H_perp)` fields, and grinding-skin transfer | [`magnet_benchmarks/curves.py`](magnet_benchmarks/curves.py) |
| `viewer_pipeline/` | 3D nonlinear DOLFINx Maxwell FEM pipeline (`thin_arc_solver`, `gl80_solver`, bundle builder, and public-release firewall) | [`viewer_pipeline/build_bundles.py`](viewer_pipeline/build_bundles.py) |
| `viewer/` | Interactive Three.js 3D motor-magnet viewer and public benchmark bundles | [`viewer/README.md`](viewer/README.md) |
| `tests/` | Automated checks for curve physics, CSV schemas, viewer bundles, the SEM release manifest and archives, and public-release hygiene | `pytest` |

### SEM Microscopy Release and Characterization Skill

The 155 campaign image files behind `data/images.csv` (154 SEM micrographs and 1 optical photograph, plus 154 metadata-sanitized native TIFFs) are released under **CC BY 4.0** as GitHub Release [`v1.1.0`](https://github.com/Dynamical-Systems-Research/magnet-benchmarks/releases/tag/v1.1.0) and on Hugging Face at [`Dynamical-Systems/magnet-benchmarks-sem`](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem). The 15 historical micrographs (`HIST-A` through `HIST-E`) remain held pending JMMM publication and appear in no archive. [`releases/sem/manifest.json`](releases/sem/manifest.json) joins every `images.csv` row by `image_id` and SHA-256, and `python -m magnet_benchmarks.sem_release` verifies archives against it before extracting anything.

The compiled SEM grain-boundary mapping skill and decoupled blinded judge rubric from our [characterization skills report](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) live in [`skills/sem-grain-mapping/SKILL.md`](skills/sem-grain-mapping/SKILL.md) and [`skills/sem-grain-mapping/RUBRIC.md`](skills/sem-grain-mapping/RUBRIC.md). Apache-2.0 covers the code and documentation in this repository; CC BY 4.0 covers the released microscopy images.

## Key Boundaries

- **Measured coupons vs modeled motor grades.** All sintered specimens in `data/` are isotropic laboratory coupons (`Br <= 0.81 T` at `293` to `300 K`), including failed synthesis runs, timestamped prospective forecasts (`data/predictions.csv`, frozen at tag `pre-cornell-freeze-20261128` prior to Cornell acquisition), and resolved blind multi-temperature MPMS-3 measurements (`293`, `363`, and `378 K`). The Python and 3D FEM models simulate aligned motor-grade magnets (`1.3` to `1.45 T`). Detailed table schemas, field-basis rules, and provenance notes live in [`data/README.md`](data/README.md).
- **Paired oblique fields and finished-part surfaces.** Thin hot magnets (`1.5` to `3.0 mm`, `90` to `150 C`) are evaluated at paired internal `(H_parallel, H_perp)` operating points rather than independent worst-case fields and angles, with machining-skin damage and coating volume tracked explicitly. Differences between uniform skin transfer and resolved 2D/3D pole-vs-side FEM are documented in [`viewer/README.md`](viewer/README.md).
- **Open benchmark questions.** Can heavy-rare-earth-free NdFeB hold hot oblique motor loads once grain uniformity and machined-surface damage are controlled, and which rare-earth-lean or rare-earth-free phases consolidate into dense aligned magnets above `105 C`?

## Quick Start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

Evaluate a `2.0 mm` machined magnet across a `105 C` oblique excursion (`-400 kA/m` axial, `+150 kA/m` transverse)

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

To run the interactive 3D motor-magnet viewer locally, see [`viewer/README.md`](viewer/README.md).

## Sources and Attribution

- **Historical sintered compacts (`HIST-A` through `HIST-E`, including `DG11-3`).** Density and coercivity records originate from Rensselaer Polytechnic Institute (Jie Lian's group). Please cite their manuscript *"Microstructure Optimization of Sintered NdFeB Permanent Magnets by Spark Plasma Sintering"* (under review, *Journal of Magnetism and Magnetic Materials*) when using those records.
- **Compacts `#1` through `#9` and independent blind magnetometry.** Sintering, annealing, density, and microscopy records were collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian). Independent blind MPMS-3 loops on `#7` and `#8` were acquired at the Cornell Center for Materials Research (Steve Kriske, with specimen sectioning by John Grazul).

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
