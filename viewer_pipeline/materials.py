"""Public design priors and axial knees at fixed transverse field or obliquity."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root

from magnet_benchmarks.curves import (
    KOE_TO_A_M,
    AlignedCurveModel,
    PRESET_MICROSTRUCTURES,
    compute_curve_metrics,
    transfer_parent_block_to_part,
)

GRADE_LABELS = {
    "n52_catalog": "Catalog 0% HRE N52",
    "n49m_hree_free": "HRE-Free Fine-Grain N49M",
}
CONDITIONS = {
    "bulk": dict(coating_um=0, skin_um=0, bondline_mm=0.0),
    "finished": dict(coating_um=25, skin_um=15, bondline_mm=0.10),
}


@lru_cache(maxsize=3)
def grade_model(grade):
    presets = PRESET_MICROSTRUCTURES
    if grade == "n52_catalog":
        state = presets["virgin_n52_high_br"]
    elif grade == "n42_ref":
        state = presets["virgin_n42_baseline"]
    elif grade == "n49m_hree_free":
        base = presets["virgin_n50h_high_texture"]

        def state_at(x):
            return replace(base, name=grade, alignment_cos=x[0], alpha_k_base=x[1])

        def residual(x):
            record = AlignedCurveModel(state_at(x)).emit_curve_record(20)
            metrics = compute_curve_metrics(record.H_parallel_A_m, record.J_parallel_T)
            return [metrics["jr_T"] - 1.420, metrics["hci_A_m"] / KOE_TO_A_M - 15.5]

        fit = root(residual, [base.alignment_cos, base.alpha_k_base], options={"eps": 1e-9})
        if not fit.success or np.max(np.abs(residual(fit.x))) > 1e-5:
            raise RuntimeError(f"Grade calibration failed: {fit.message}")
        state = state_at(fit.x)
    else:
        raise ValueError(f"Unknown grade {grade!r}")
    return AlignedCurveModel(state, sharing_scope="public")


n52_catalog = grade_model("n52_catalog")
n49m_hree_free = grade_model("n49m_hree_free")
n42_ref = grade_model("n42_ref")


def make_part_model(parent, condition, thickness_m, surface_area_m2, volume_m3):
    if condition == "bulk":
        return parent
    if condition not in ("finished", "coat_only"):
        raise ValueError(f"Unknown condition {condition!r}")
    return transfer_parent_block_to_part(
        parent,
        thickness_m=thickness_m,
        surface_area_m2=surface_area_m2,
        volume_m3=volume_m3,
        damaged_skin_m=15e-6 if condition == "finished" else 0,
        skin_hcj_factor=0.50,
        coating_thickness_m=25e-6,
        coating_included_in_dims=True,
        orientation_scatter_deg=1.5,
    )


@lru_cache(maxsize=16)
def _knee_table(model):
    temps = [20, 40, 60, 75, 90, 105, 115, 125]
    # Resolve the near-axis cusp and extend coverage for transverse fringe fields.
    angles = [
        0,
        0.05,
        0.2,
        0.5,
        1,
        2,
        3,
        5,
        7.5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
        85,
        88,
        89,
        89.9,
        89.999,
    ]
    values = [[_direct_knee(model, t, a) for a in angles] for t in temps]
    return RectBivariateSpline(temps, np.power(angles, 2 / 3), values)


def _direct_knee(model, temp, angle):
    # Scale the sampled axial range with cos(psi) to resolve near-transverse rays.
    kwargs = {} if angle <= 60 else {"H_max_mag_A_m": 2.6e6 * np.cos(np.deg2rad(angle))}
    record = model.emit_curve_record(float(temp), obliquity_deg=float(angle), **kwargs)
    return record.metrics["hk90_A_m"] / 1000


def local_hk90_kAm(model, T_C_arr, obliquity_deg_arr):
    temp, angle = np.broadcast_arrays(T_C_arr, obliquity_deg_arr)
    if not (np.isfinite(temp).all() and np.all((angle >= 0) & (angle <= 90))):
        raise ValueError("Expected finite temperatures and obliquities in [0, 90]")
    result = _knee_table(model).ev(temp, np.minimum(angle, 89.999) ** (2 / 3))
    # Check the interpolation against the same adjacent samples used by Record-1.
    # This resolves the flat shoulder between skin and bulk switching populations.
    # Use bounded cell-by-grain batches even for a full 3D field.
    result = np.asarray(result).copy()
    for start in range(0, result.size, 512):
        part = slice(start, start + 512)
        t = temp.ravel()[part]
        a = np.minimum(angle.ravel()[part], 89.999)
        tangent = np.tan(np.deg2rad(a))
        limit = np.where(a <= 60, model.descending_field_limit_A_m(t), 2.6e6 * np.cos(np.deg2rad(a)))
        step = limit / 160
        target = 0.9 * model.J_descending(0.0, t)
        lower = np.clip(np.floor(result.ravel()[part] * 1000 / step), 0, 159).astype(int)
        upper = lower + 1

        def sample(index):
            h = index * step
            return model.J_descending(-h, t, h * tangent)

        jl, ju = sample(lower), sample(upper)
        missed = (jl < target) | (ju > target)
        if missed.any():
            lower[missed], upper[missed] = 0, 160
            while np.any(upper - lower > 1):
                mid = (upper + lower) // 2
                above = sample(mid) > target
                lower, upper = np.where(above, mid, lower), np.where(above, upper, mid)
            jl, ju = sample(lower), sample(upper)
        if np.any((jl < target) | (ju > target) | (jl == ju)):
            raise ValueError("Directional knee is outside the sampled material curve")
        result.ravel()[part] = step * (lower + (jl - target) / (jl - ju)) / 1000
    return np.where(angle == 90, 0.0, result)


def axial_knee_at_perp_kAm(model, T_C_arr, H_perp_kAm_arr):
    """Axial reverse field at 90% of zero-field remanence, holding H_perp fixed.

    A transverse field that already reaches the threshold leaves zero axial headroom.
    """
    temp, perp = np.broadcast_arrays(
        np.asarray(T_C_arr, dtype=float), np.asarray(H_perp_kAm_arr, dtype=float)
    )
    if not (np.isfinite(temp).all() and np.isfinite(perp).all() and np.all(perp >= 0)):
        raise ValueError("Expected finite temperatures and nonnegative transverse field magnitudes")
    knee = np.zeros(temp.shape)
    for start in range(0, knee.size, 512):
        batch = slice(start, start + 512)
        t, ht = temp.flat[batch], 1000.0 * perp.flat[batch]
        target = 0.9 * model.J_descending(0.0, t, 0.0)
        headroom = model.J_descending(0.0, t, ht) - target
        active = headroom > 0
        if not active.any():
            continue
        t, ht, target = t[active], ht[active], target[active]
        lo = np.zeros_like(t)
        hi = model.descending_field_limit_A_m(t)
        j_lo = headroom[active]
        j_hi = model.J_descending(-hi, t, ht) - target
        if not np.all(j_hi <= 0):
            raise ValueError("Axial knee is outside the descending material curve")
        # Bisect in A/m. Interpolate the final sub-A/m bracket for near-knee cells.
        while np.max(hi - lo) > 1.0:
            mid = (lo + hi) * 0.5
            j_mid = model.J_descending(-mid, t, ht) - target
            above = j_mid > 0
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
            j_lo, j_hi = np.where(above, j_mid, j_lo), np.where(above, j_hi, j_mid)
        batch_knees = knee.ravel()[batch]
        batch_knees[active] = (lo + (hi - lo) * j_lo / (j_lo - j_hi)) / 1000.0
    return knee
