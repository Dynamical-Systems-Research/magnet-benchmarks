![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records, blind multi-temperature validation, scanning electron micrographs, multi-turn scientific and microscopy agent environments, a Python demagnetization model, and a 3D motor-magnet viewer for heavy-rare-earth-free permanent magnets.

High-temperature electric motors usually rely on dysprosium or terbium to keep neodymium magnets from demagnetizing under heat and reverse field. This repository brings together the experimental measurements from our joint sintered NdFeB campaign with Rensselaer Polytechnic Institute (Jie Lian's group) and independent magnetometry at the Cornell Center for Materials Research, alongside pre-measurement forecasts, open microscopy skills, and motor-level physics benchmarks.

[Preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification) |
[Article](https://dynamicalsystems.ai/research/reasoning-under-variation) |
[SEM Dataset](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) |
[Characterization Skills](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) |
[SDL-2](https://github.com/Dynamical-Systems-Research/sdl2) |
[Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001)

## Start Here

- **Experimental data and blind validation.** Browse the CSV records and raw Cornell MPMS-3 files in [`data/README.md`](data/README.md) and the pre-registered scoring protocol, parser diff, and December simulation tables in [`validation/README.md`](validation/README.md).
- **SEM micrographs and grain-mapping skill.** Load 154 campaign SEM micrographs (CC BY 4.0) from [Hugging Face](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) or GitHub Release [`v1.1.0`](https://github.com/Dynamical-Systems-Research/magnet-benchmarks/releases/tag/v1.1.0) via [`releases/sem/README.md`](releases/sem/README.md), and inspect the open grain-mapping [`SKILL.md`](skills/sem-grain-mapping/SKILL.md) and blinded [`RUBRIC.md`](skills/sem-grain-mapping/RUBRIC.md).
- **Multimodal SEM agent evaluation and RL environment.** Start in [`sem_env/README.md`](sem_env/README.md) for the 28-task multi-turn Docker benchmark, deterministic process-level grader, real-micrograph transfer split ([`REAL_DATA_BOUNDARY.md`](sem_env/REAL_DATA_BOUNDARY.md)), and trainer API ([`TRAINER_CONTRACT.md`](sem_env/TRAINER_CONTRACT.md)).
- **Scientific investigation and trace-mining environment.** Start in [`investigation_env/README.md`](investigation_env/README.md) for closed-loop process qualification, confounded response discovery, standalone real Cornell outcomes, deterministic trace mining, and optional multi-worker coordination sharing `rollout_core/`.
- **Motor-level demagnetization model and 3D viewer.** Run the `numpy`-only Python model below or launch the interactive 3D viewer in [`viewer/README.md`](viewer/README.md).

## Repository Map

| Path | Contents | Guide |
|---|---|---|
| `data/` | Experimental CSV tables (`specimens`, `density`, `magnetics`, `curves`, `sps_kinetics`, `microstructure`, `images`, `predictions`) and raw Cornell MPMS-3 `.dat` files | [`data/README.md`](data/README.md) |
| `validation/` | Pre-registered Cornell scoring protocol, parser diff, blind scorecard, and December 2026 simulation tables backing the preprint | [`validation/README.md`](validation/README.md) |
| `releases/sem/` | Public manifest (`v1.1.0`, CC BY 4.0) and CLI download/verification guide for the 155 campaign images and 154 native TIFFs | [`releases/sem/README.md`](releases/sem/README.md) |
| `skills/sem-grain-mapping/` | Open SEM grain-boundary mapping skill (`SKILL.md`) and independent blinded evaluation rubric (`RUBRIC.md`) | [`SKILL.md`](skills/sem-grain-mapping/SKILL.md) / [`RUBRIC.md`](skills/sem-grain-mapping/RUBRIC.md) |
| `sem_env/` | Multi-turn multimodal SEM evaluation and RL environment, deterministic process-level grader, real-micrograph transfer checks, and 8-model inference baselines | [`sem_env/README.md`](sem_env/README.md) |
| `investigation_env/` | Multi-turn scientific investigation jobs, standalone real Cornell transfer outcomes, deterministic trace miner, and optional live-swarm evaluation | [`investigation_env/README.md`](investigation_env/README.md) |
| `rollout_core/` | Shared isolated four-tool Docker sandbox, OpenAI-compatible rollout loop, and RL variance scorecard library | [`investigation_env/TRAINER_CONTRACT.md`](investigation_env/TRAINER_CONTRACT.md) |
| `magnet_benchmarks/` | `numpy`-only aligned NdFeB demagnetization model across temperature, oblique fields, and machined-surface damage | [`magnet_benchmarks/curves.py`](magnet_benchmarks/curves.py) |
| `viewer/` | Interactive Three.js 3D motor-magnet viewer and public benchmark bundles | [`viewer/README.md`](viewer/README.md) |
| `viewer_pipeline/` | 3D nonlinear DOLFINx Maxwell FEM pipeline and bundle builder | [`viewer_pipeline/build_bundles.py`](viewer_pipeline/build_bundles.py) |
| `tests/` | Automated checks for curve physics, CSV schemas, viewer bundles, SEM archives, and release hygiene | `pytest` |

## Quick Start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

Evaluate a `2.0 mm` machined magnet across a `105 C` oblique excursion (`-400 kA/m` axial, `+150 kA/m` transverse).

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

Load the companion SEM dataset directly from Hugging Face.

```python
from datasets import load_dataset

ds = load_dataset("Dynamical-Systems/magnet-benchmarks-sem", revision="v1.1.0", split="train")
```

To fetch and verify the GitHub Release archives from the command line, see [`releases/sem/README.md`](releases/sem/README.md). To run the 3D viewer locally, see [`viewer/README.md`](viewer/README.md).

## Key Boundaries

- **Measured coupons vs modeled motor grades.** All sintered specimens in `data/` are isotropic laboratory coupons (`Br <= 0.81 T` at `293` to `300 K`), including failed runs, pre-measurement forecasts frozen at tag `pre-cornell-freeze-20261128`, and blind multi-temperature MPMS-3 loops (`293`, `363`, and `378 K`). The Python and 3D FEM models simulate aligned motor-grade magnets (`1.3` to `1.45 T`).
- **Paired oblique fields and machined surfaces.** Thin hot magnets (`1.5` to `3.0 mm`, `90` to `150 C`) are evaluated at paired internal `(H_parallel, H_perp)` operating points rather than independent worst-case fields and angles, tracking machining-skin damage and coating volume explicitly.
- **Held historical micrographs.** The 155 campaign images (154 SEM micrographs and 1 optical photograph) and 154 metadata-sanitized native TIFFs are released under CC BY 4.0. Fifteen historical micrographs (`HIST-A` through `HIST-E`) remain held pending partner publication and are excluded from all archives.

## Attribution and Citation

- **Compacts `#1` through `#9` and blind magnetometry.** Sintering, annealing, density, and microscopy records were collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian). Independent blind MPMS-3 magnetometry on compacts `#7` and `#8` was performed at the Cornell Center for Materials Research (Steve Kriske, with specimen sectioning by John Grazul).
- **Historical compacts (`HIST-A` through `HIST-E`, including `DG11-3`).** Density and coercivity records originate from Rensselaer Polytechnic Institute (Jie Lian's group). Please cite *"Microstructure Optimization of Sintered NdFeB Permanent Magnets by Spark Plasma Sintering"* (under review, *Journal of Magnetism and Magnetic Materials*) when using those records.

If you use this repository or dataset, please cite the campaign preprint.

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

## License

Apache License 2.0 ([`LICENSE`](LICENSE)) covers the code, models, and documentation in this repository. CC BY 4.0 covers the measurement data, forecasts, and validation records in `data/` and `validation/`, the derived micrograph index in `sem_env/real_metadata.json`, and the released SEM microscopy dataset.
