![Dynamical Systems](assets/banner.webp)

# magnet-benchmarks

Open experimental records, blind multi-temperature MPMS-3 validation, SEM micrographs, multi-turn scientific and microscopy agent environments, a Python demagnetization model, and a 3D motor-magnet viewer for heavy-rare-earth-free permanent magnets.

[Preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification) |
[Article](https://dynamicalsystems.ai/research/reasoning-under-variation) |
[SEM Dataset](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) |
[Characterization Skills](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) |
[SDL-2 (closed-loop companion)](https://github.com/Dynamical-Systems-Research/sdl2) |
[Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001)

## Repository Map

| Path | Role | Start Here |
|---|---|---|
| `data/` | Experimental CSV tables and raw MPMS-3 `.dat` loops (`data/raw/mpms3/`) | [`data/README.md`](data/README.md) |
| `validation/` | Pre-registered blind MPMS-3 protocol, scorecard (`validation/mpms3/`), and simulation tables | [`validation/README.md`](validation/README.md) |
| `releases/sem/` | Public manifest (`v1.1.0`, CC BY 4.0) and CLI fetcher for 155 campaign images and 154 metadata-sanitized TIFFs | [`releases/sem/README.md`](releases/sem/README.md) |
| `skills/sem-grain-mapping/` | Open SEM grain-mapping skill and blinded judge rubric | [`SKILL.md`](skills/sem-grain-mapping/SKILL.md) / [`RUBRIC.md`](skills/sem-grain-mapping/RUBRIC.md) |
| `sem_env/` | 28-task multimodal SEM agent benchmark, RL environment, and 8-model baselines | [`sem_env/README.md`](sem_env/README.md) |
| `investigation_env/` | Multi-turn scientific investigation RL jobs, real MPMS-3 transfer checks, trace diagnostics, and swarm adapter | [`investigation_env/README.md`](investigation_env/README.md) |
| `rollout_core/` | `--network none` four-tool Docker sandbox, rollout loop, and scorecard library shared by `sem_env/` and `investigation_env/` | [`sem_env/TRAINER_CONTRACT.md`](sem_env/TRAINER_CONTRACT.md) / [`investigation_env/TRAINER_CONTRACT.md`](investigation_env/TRAINER_CONTRACT.md) |
| `magnet_benchmarks/` | `numpy`-only aligned NdFeB demagnetization model (temperature, oblique fields, surface damage) | [`magnet_benchmarks/curves.py`](magnet_benchmarks/curves.py) |
| `viewer/` | Interactive Three.js 3D motor-magnet viewer and public benchmark bundles | [`viewer/README.md`](viewer/README.md) |
| `viewer_pipeline/` | 3D nonlinear DOLFINx Maxwell FEM pipeline and bundle builder | [`viewer_pipeline/build_bundles.py`](viewer_pipeline/build_bundles.py) |
| `tests/` | Automated tests for curve physics, CSV schemas, MPMS-3 validation, SEM release archives, and FEM bundle validation | `pytest` |

## Quick Start

Requires Python 3.11 or newer. `pytest` runs `tests/` without Docker, DOLFINx, or downloaded SEM images (`sem_env/` and `investigation_env/` test suites use optional extras `.[dev,sem-env]` and `.[dev,investigation-env]`).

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

Load the companion SEM dataset from Hugging Face (requires `pip install datasets`).

```python
from datasets import load_dataset

ds = load_dataset("Dynamical-Systems/magnet-benchmarks-sem", revision="v1.1.0", split="train")
```

## Boundaries

- **Coupons vs motor grades.** Specimens in `data/` are isotropic laboratory coupons (`Br <= 0.81 T` at `293` to `300 K`), including failed runs, pre-measurement forecasts frozen at git tag `pre-cornell-freeze-20261128`, and blind multi-temperature MPMS-3 loops (`293`, `363`, `378 K`). The Python and FEM models simulate aligned motor-grade magnets (`1.3` to `1.45 T`).
- **Paired oblique fields and surfaces.** The Python and FEM models evaluate thin hot parts (`1.5` to `3.0 mm`, `90` to `150 C`) at paired internal `(H_parallel, H_perp)` points with explicit machining-skin damage and coating volume rather than 1D axial bulk curves.
- **Held micrographs.** 155 campaign images (154 SEM + 1 optical) and 154 metadata-sanitized TIFFs are released under CC BY 4.0. Fifteen micrographs from historical compacts `HIST-A` through `HIST-E` remain withheld pending partner publication.

## Attribution and Citation

- **Compacts `#1` through `#9` and blind magnetometry.** Sintering, annealing, density, and microscopy were collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian). Independent blind MPMS-3 magnetometry on `#7` and `#8` was performed at the Cornell Center for Materials Research (Steve Kriske, specimen sectioning by John Grazul).
- **Historical compacts (`HIST-A` through `HIST-E`, including `DG11-3`).** Originate from Rensselaer Polytechnic Institute (Jie Lian's group). Please cite *"Microstructure Optimization of Sintered NdFeB Permanent Magnets by Spark Plasma Sintering"* (under review, *Journal of Magnetism and Magnetic Materials*).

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

Apache License 2.0 ([`LICENSE`](LICENSE)) covers code, models, and docs. CC BY 4.0 covers data in `data/` and `validation/`, `sem_env/real_metadata.json`, and the released SEM dataset.
