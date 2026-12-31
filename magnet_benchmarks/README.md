# NdFeB curve model

The [curve model](curves.py) estimates how machining and a field excursion affect an aligned magnet. The [Cornell specimens](../data/README.md#conventions) were isotropic. Transfer to aligned parts remains unverified.

## Installation and tests

Use a full clone with tags and Python 3.11 or newer. Run from the repository root. The data and verification scripts live in the checkout. Use a separate environment to keep the bundled simulation independent of any other installation of `factory_lab`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q tests
```

Then [rebuild the Cornell scorecard](../validation/README.md#blind-magnetometry-mpms3) and compare it byte for byte. The default tests skip optional solver and archive checks when dependencies are absent. For agent environments install `.[dev,sem-env,investigation-env]` and follow [run a control and verify it](../investigation_env/factory/README.md#run-a-control-and-verify-it). These checks need no model account.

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
