![Dynamical Systems](assets/banner.webp)

# Electromagnetic Benchmarks

Can an investigator discover a physical relationship, test it experimentally and predict when it will carry over to a new manufacturing lot?

[Reconstruct the Cornell comparison](validation/README.md) from six magnetometry loops on two isotropic NdFeB magnets. Forecasts were frozen before measurement. This single campaign left the choice between the Direct and Linked models inconclusive. Reanalyzing the public data tests reproducibility. Transfer across physical lots remains open.

## Choose a benchmark

- [Microscopy](sem_env/README.md). 28 tasks test how investigators read, measure and critique micrographs. Synthetic images have known grain boundaries. Public micrographs support consistency checks.
- [Scientific investigation](investigation_env/README.md). Three simulations test data cleaning, process qualification and mechanism discovery. Three historical tasks reuse the Cornell measurements.
- [Factory Zero](investigation_env/factory/README.md). Six additional simulations test magnetic qualification, decision costs, lot variation, electrical faults, sparse temperature measurements and whether a new investigator can reuse a thermal fixture built by a predecessor.

For a first virtual experiment, [run magnetic qualification and verify the replay](investigation_env/factory/README.md#run-a-control-and-verify-it). A scripted investigator uses microscopy, press records and measurements to decide whether to ship, heat treat or hold two magnet blanks. The evaluator scores forecasts and decisions separately. The [lot controls](investigation_env/factory/LOTS.md#does-the-history-improve-predictions) test a fitted rule on later lots at the same simulated plant.

## Evidence and models

[Specimen records](data/README.md) link measurements to manufacturing history. The [curve model](magnet_benchmarks/curves.py), [3D viewer](viewer/README.md) and [Halbach study](notebook_002/halbach/README.md) assume aligned material. The Cornell magnets leave transfer to aligned finished parts unverified.

For a [prospective physical test](investigation_env/REAL_DATA_BOUNDARY.md#independent-prediction-and-release), an independent evaluator records the forecast before acquisition and controls release of the new measurements.

## Reproduce a result

Use a full clone with tags and Python 3.11 or newer. Run from the repository root. The data and verification scripts live in the checkout. Use a separate environment to keep the bundled simulation independent of any other installation of `factory_lab`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q tests
```

Then [rebuild the Cornell scorecard](validation/README.md#blind-magnetometry-mpms3) and compare it byte for byte. The default tests skip optional solver and archive checks when dependencies are absent. For agent environments install `.[dev,sem-env,investigation-env]` and follow [run a control and verify it](investigation_env/factory/README.md#run-a-control-and-verify-it). These checks need no model account.

## Example calculation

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

Expected output is `1.3632 8.41 3.314` for remanent polarization in T, knee field in kOe and return loss in percent. These are model outputs.

## Research

[Preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification) |
[Article](https://dynamicalsystems.ai/research/reasoning-under-variation) |
[SEM Dataset](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) |
[Characterization Skills](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills) |
[SDL-2 (closed-loop companion)](https://github.com/Dynamical-Systems-Research/sdl2) |
[Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001) |
[Lab Notebook 002](https://dynamicalsystems.ai/lab-notebook/002)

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
