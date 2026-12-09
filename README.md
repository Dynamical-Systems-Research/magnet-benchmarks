![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records, a standalone Python demagnetization model, and a 3D finite-element viewer for heavy-rare-earth-free permanent magnets.

High-temperature electric motors typically rely on dysprosium or terbium to keep neodymium magnets from demagnetizing under heat and reverse field. This repository pairs live experimental measurements from Dynamical Systems' sintered NdFeB laboratory campaign at Rensselaer Polytechnic Institute with physics models and 3D motor benchmarks so researchers and motor engineers can inspect real data and evaluate grain-structure, surface-damage, and alloy tradeoffs directly.

[Lab Notebook](https://dynamicalsystems.ai/lab-notebook) ·
[Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001) ·
[Gibbs Platform](https://github.com/Dynamical-Systems-Research/gibbs)

## Repository Layout

| Path | Contents | Guide |
|---|---|---|
| `data/` | Plain-numeric CSV records of isotropic sintered NdFeB coupons (`specimens`, `density`, `magnetics`, `curves`, `sps_kinetics`, `microstructure`, `images`, and pre-registered `predictions`) | [`data/README.md`](data/README.md) |
| `magnet_benchmarks/` | `numpy`-only aligned NdFeB demagnetization model across temperature, paired `(H_parallel, H_perp)` fields, and grinding-skin transfer | [`magnet_benchmarks/curves.py`](magnet_benchmarks/curves.py) |
| `viewer_pipeline/` | 3D nonlinear DOLFINx Maxwell FEM pipeline (`thin_arc_solver`, `gl80_solver`, bundle builder, and public-release firewall) | [`viewer_pipeline/build_bundles.py`](viewer_pipeline/build_bundles.py) |
| `viewer/` | Interactive Three.js 3D motor-magnet viewer and public benchmark bundles | [`viewer/README.md`](viewer/README.md) |
| `tests/` | Automated checks for curve physics, CSV schemas, viewer bundles, and public-release hygiene | `pytest` |

## Key Boundaries

- **Measured coupons vs modeled motor grades.** All sintered specimens in `data/` are isotropic laboratory coupons (`Br <= 0.81 T` at `293` to `300 K`), including failed synthesis runs and timestamped prospective forecasts (`data/predictions.csv`). The Python and 3D FEM models simulate aligned motor-grade magnets (`1.3` to `1.45 T`). Detailed table schemas, field-basis rules, and provenance notes live in [`data/README.md`](data/README.md).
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

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
