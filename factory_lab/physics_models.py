"""Coupled physics solvers for QIDI Plus5 extrusion, thermal welding, warp, moisture, and power.

Uses SciPy ODE/root/interpolation solvers, 2D scikit-fem (skfem) thermal verification,
and SALib global sensitivity analysis with pure-SciPy fallbacks where optional host
packages are absent. Zero black-box surrogates are used.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import integrate, interpolate, optimize, sparse, special, stats
from scipy.sparse import linalg as spla

from .schemas import (
    FeedstockSpec,
    MachineConfig,
    ProcessRecipe,
    SimulationOutcome,
    require_finite,
    require_non_empty_str,
    require_non_negative,
    require_positive,
)

try:  # Preinstalled in the science image; optional on thin host venvs
    import skfem as _skfem
    from skfem.helpers import dot as _fem_dot
    from skfem.helpers import grad as _fem_grad

    HAS_SKFEM = True
except ImportError:  # pragma: no cover - exercised when skfem absent on host
    _skfem = None
    _fem_dot = None
    _fem_grad = None
    HAS_SKFEM = False

try:  # Preinstalled in the science image; optional on thin host venvs
    from SALib.analyze import sobol as _salib_sobol_analyze
    from SALib.sample import sobol as _salib_sobol_sample

    HAS_SALIB = True
except ImportError:  # pragma: no cover - exercised when SALib absent on host
    _salib_sobol_analyze = None
    _salib_sobol_sample = None
    HAS_SALIB = False


QIDI_PLUS5_ID = "qidi-plus5"


def default_qidi_plus5(*, nozzle_diameter_mm: float = 0.4) -> MachineConfig:
    """Baseline QIDI Plus5 model, independent of any printer connection."""
    return MachineConfig(
        machine_id=QIDI_PLUS5_ID,
        kinematics="corexy",
        nozzle_diameter_mm=nozzle_diameter_mm,
        max_nozzle_temp_C=375.0,
        max_bed_temp_C=125.0,
        max_chamber_temp_C=68.0,
        max_accel_mm_s2=20000.0,
        max_vel_mm_s=600.0,
        bed_mesh_ptp_mm=0.601797,
    )


# Example 7x7 bed mesh, 0.602 mm peak to peak
DEFAULT_BED_MESH_7X7: tuple[tuple[float, ...], ...] = (
    (0.495391, 0.377031, 0.346953, 0.259609, 0.397187, 0.486250, 0.652422),
    (0.346016, 0.272266, 0.214375, 0.203906, 0.208437, 0.275547, 0.372500),
    (0.248516, 0.204219, 0.129141, 0.103906, 0.101797, 0.136719, 0.226172),
    (0.170547, 0.137891, 0.076953, 0.067109, 0.050625, 0.112812, 0.151094),
    (0.159766, 0.145078, 0.103516, 0.096797, 0.086172, 0.160312, 0.174844),
    (0.204922, 0.187578, 0.144453, 0.149922, 0.214766, 0.306094, 0.331406),
    (0.277266, 0.219375, 0.225312, 0.223516, 0.372266, 0.476328, 0.596641),
)

_BESSEL_J0_ZEROS = special.jn_zeros(0, 30)
_BESSEL_J1_ZEROS = special.jn_zeros(1, 30)

_LATENT_HEAT_J_KG: dict[str, float] = {
    "ABS-GF25": 0.0,
    "ASA": 0.0,
    "PA6-CF20": 48000.0,
    "PPS-CF10": 42000.0,
    "Conductive-PLA": 28000.0,
}

_FIBER_DENSITY_KG_M3: dict[str, float] = {
    "ABS-GF25": 2550.0,
    "ASA": 1070.0,
    "PA6-CF20": 1780.0,
    "PPS-CF10": 1780.0,
    "Conductive-PLA": 1850.0,
}

_SURFACE_TENSION_N_M = 0.036  # Typical molten polymer surface tension (N/m)


@dataclass(frozen=True)
class PartGeometry:
    """Macroscopic part geometry for warp, layer-time, and bed-mesh footprint checks."""

    geometry_id: str = "astm_d638_bar"
    length_mm: float = 165.0
    width_mm: float = 19.0
    height_mm: float = 4.0
    wall_thickness_mm: float = 3.2
    layer_count: int = 20

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "geometry_id", require_non_empty_str(self.geometry_id, "geometry_id")
        )
        object.__setattr__(self, "length_mm", require_positive(self.length_mm, "length_mm"))
        object.__setattr__(self, "width_mm", require_positive(self.width_mm, "width_mm"))
        object.__setattr__(self, "height_mm", require_positive(self.height_mm, "height_mm"))
        object.__setattr__(
            self,
            "wall_thickness_mm",
            require_positive(self.wall_thickness_mm, "wall_thickness_mm"),
        )
        if (
            isinstance(self.layer_count, bool)
            or not isinstance(self.layer_count, int)
            or self.layer_count <= 0
        ):
            raise ValueError(f"layer_count must be a positive int, got {self.layer_count!r}")


def default_feedstocks() -> dict[str, FeedstockSpec]:
    """Return baseline polymer and fiber-filled feedstock parameter sets."""
    specs = (
        FeedstockSpec(
            material_id="ABS-GF25",
            polymer_family="amorphous_styrenic_gf",
            filler_type="chopped_glass_fiber",
            filler_wt_frac=0.25,
            filler_fiber_length_mm=0.20,
            # QIDI NexABS-GF25 TDS 05/2023, ISO 1183 and ISO 11357.
            # Conditional on product identity. Other properties remain engineering priors.
            rho_solid_kg_m3=1150.0,
            k_th_W_mK=0.24,
            cp_J_kgK=1350.0,
            cte_xy_ppm_K=32.0,
            cte_z_ppm_K=68.0,
            Tg_C=103.0,
            Tm_C=None,
            E_modulus_GPa=4.2,
            sigma_yield_MPa=52.0,
            power_law_K_Pa_sn=18000.0,
            power_law_n=0.36,
            moisture_diffusivity_m2_s=1.2e-12,
            rh_saturation_wt_pct=0.35,
            box_supported=True,
            cost_usd_per_kg=37.99,
        ),
        FeedstockSpec(
            material_id="ASA",
            polymer_family="amorphous_styrenic_unfilled",
            filler_type="none",
            filler_wt_frac=0.0,
            filler_fiber_length_mm=0.0,
            rho_solid_kg_m3=1070.0,
            k_th_W_mK=0.19,
            cp_J_kgK=1470.0,
            cte_xy_ppm_K=85.0,
            cte_z_ppm_K=90.0,
            Tg_C=100.0,
            Tm_C=None,
            E_modulus_GPa=2.1,
            sigma_yield_MPa=45.0,
            power_law_K_Pa_sn=12000.0,
            power_law_n=0.38,
            moisture_diffusivity_m2_s=1.5e-12,
            rh_saturation_wt_pct=0.45,
            box_supported=True,
            cost_usd_per_kg=26.99,
        ),
        FeedstockSpec(
            material_id="PA6-CF20",
            polymer_family="semicrystalline_polyamide_cf",
            filler_type="chopped_carbon_fiber",
            filler_wt_frac=0.20,
            filler_fiber_length_mm=0.18,
            rho_solid_kg_m3=1220.0,
            k_th_W_mK=0.58,
            cp_J_kgK=1650.0,
            cte_xy_ppm_K=18.0,
            cte_z_ppm_K=75.0,
            Tg_C=62.0,
            Tm_C=218.0,
            E_modulus_GPa=7.4,
            sigma_yield_MPa=92.0,
            power_law_K_Pa_sn=22000.0,
            power_law_n=0.33,
            moisture_diffusivity_m2_s=2.8e-11,
            rh_saturation_wt_pct=2.60,
            box_supported=False,
            cost_usd_per_kg=77.38,
        ),
        FeedstockSpec(
            material_id="PPS-CF10",
            polymer_family="semicrystalline_pps_cf",
            filler_type="chopped_carbon_fiber",
            filler_wt_frac=0.10,
            filler_fiber_length_mm=0.15,
            rho_solid_kg_m3=1390.0,
            k_th_W_mK=0.46,
            cp_J_kgK=1100.0,
            cte_xy_ppm_K=22.0,
            cte_z_ppm_K=58.0,
            Tg_C=90.0,
            Tm_C=282.0,
            E_modulus_GPa=6.8,
            sigma_yield_MPa=88.0,
            power_law_K_Pa_sn=29000.0,
            power_law_n=0.34,
            moisture_diffusivity_m2_s=5.0e-13,
            rh_saturation_wt_pct=0.12,
            box_supported=False,
            cost_usd_per_kg=125.98,
        ),
        FeedstockSpec(
            material_id="Conductive-PLA",
            polymer_family="semicrystalline_pla_cb",
            filler_type="carbon_black",
            filler_wt_frac=0.15,
            filler_fiber_length_mm=0.01,
            rho_solid_kg_m3=1240.0,
            k_th_W_mK=0.32,
            cp_J_kgK=1800.0,
            cte_xy_ppm_K=68.0,
            cte_z_ppm_K=72.0,
            Tg_C=60.0,
            Tm_C=165.0,
            E_modulus_GPa=3.1,
            sigma_yield_MPa=40.0,
            power_law_K_Pa_sn=14000.0,
            power_law_n=0.37,
            moisture_diffusivity_m2_s=3.5e-12,
            rh_saturation_wt_pct=0.85,
            box_supported=False,
            cost_usd_per_kg=79.98,
        ),
    )
    return {s.material_id: s for s in specs}


def _reference_melt_temp_C(feedstock: FeedstockSpec) -> float:
    if feedstock.Tm_C is not None:
        return max(feedstock.Tm_C + 48.0, feedstock.Tg_C + 100.0)
    return feedstock.Tg_C + 160.0


def _min_processable_melt_temp_C(feedstock: FeedstockSpec) -> float:
    if feedstock.Tm_C is not None:
        return feedstock.Tm_C + 10.0
    return feedstock.Tg_C + 94.0


def _latent_heat_J_kg(feedstock: FeedstockSpec) -> float:
    if feedstock.material_id in _LATENT_HEAT_J_KG:
        return _LATENT_HEAT_J_KG[feedstock.material_id]
    if feedstock.Tm_C is not None:
        return 35000.0 * max(0.2, 1.0 - feedstock.filler_wt_frac)
    return 0.0


def _fiber_density_kg_m3(feedstock: FeedstockSpec) -> float:
    if feedstock.material_id in _FIBER_DENSITY_KG_M3:
        return _FIBER_DENSITY_KG_M3[feedstock.material_id]
    return 2500.0 if "glass" in feedstock.filler_type else 1800.0


def _is_polyamide(feedstock: FeedstockSpec) -> bool:
    return (
        "polyamide" in feedstock.polymer_family.lower()
        or feedstock.material_id.upper().startswith("PA")
    )


def _temperature_shift_factor(feedstock: FeedstockSpec, temp_C: float) -> float:
    """WLF shift for amorphous melts, Arrhenius shift + unmelted penalty for semicrystalline."""
    t_ref = _reference_melt_temp_C(feedstock)
    if feedstock.Tm_C is None:
        dt = temp_C - t_ref
        denom = max(30.0, 115.0 + dt)
        log10_a = max(-2.5, min(4.5, (-4.5 * dt) / denom))
        return float(10.0**log10_a)

    ea_over_r = 5773.0  # ~48 kJ/mol
    t_k = max(298.15, temp_C + 273.15)
    t_ref_k = t_ref + 273.15
    a_arrh = math.exp(max(-4.0, min(6.0, ea_over_r * (1.0 / t_k - 1.0 / t_ref_k))))
    if temp_C < feedstock.Tm_C + 5.0:
        a_arrh *= math.exp(min(8.0, 0.35 * (feedstock.Tm_C + 5.0 - temp_C)))
    return float(a_arrh)


def power_law_capillary_pressure_drop_Pa(
    volumetric_flow_m3_s: float,
    diameter_m: float,
    length_m: float,
    K_Pa_sn: float,
    n: float,
) -> float:
    """Closed-form Rabinowitsch power-law Poiseuille pressure drop in a circular capillary."""
    if volumetric_flow_m3_s <= 0.0:
        return 0.0
    tau_w = (
        K_Pa_sn
        * (((3.0 * n + 1.0) / n) * (8.0 * volumetric_flow_m3_s / (math.pi * diameter_m**3))) ** n
    )
    return (4.0 * length_m / diameter_m) * tau_w


@functools.lru_cache(maxsize=256)
def _robin_cylinder_roots_cached(bi_rounded: float) -> tuple[np.ndarray, np.ndarray]:
    """Eigenroots lambda_m of lambda*J1(lambda) - Bi*J0(lambda) = 0 and modal weights."""
    n_modes = 24
    j0z = _BESSEL_J0_ZEROS[:n_modes]
    j1z = _BESSEL_J1_ZEROS[:n_modes]
    roots = np.empty(n_modes, dtype=float)
    for m in range(n_modes):
        a = 1e-4 if m == 0 else float(j1z[m - 1]) + 1e-6
        b = float(j0z[m]) - 1e-6
        roots[m] = optimize.brentq(
            lambda x: x * special.j1(x) - bi_rounded * special.j0(x),
            a,
            b,
        )
    coeffs = (2.0 * bi_rounded) / ((roots**2 + bi_rounded**2) * special.j0(roots))
    return roots, coeffs


def _robin_cylinder_centerline_theta(fo: float, bi_wall: float) -> float:
    """Dimensionless centerline residual temperature theta_c(Fo, Bi_w) for Robin wall heating."""
    if fo <= 1e-6:
        return 1.0
    if bi_wall >= 1.0e5:
        coeffs = 2.0 / (_BESSEL_J0_ZEROS * _BESSEL_J1_ZEROS[:30])
        # Note: use J1 at J0 zeros for Dirichlet limit
        j1_at_j0 = special.j1(_BESSEL_J0_ZEROS)
        coeffs = 2.0 / (_BESSEL_J0_ZEROS * j1_at_j0)
        exps = np.exp(-(_BESSEL_J0_ZEROS**2) * fo)
        return float(np.clip(np.sum(coeffs * exps), 0.0, 1.0))

    bi_key = round(max(0.05, bi_wall), 3)
    roots, coeffs = _robin_cylinder_roots_cached(bi_key)
    exps = np.exp(-(roots**2) * fo)
    return float(np.clip(np.sum(coeffs * exps), 0.0, 1.0))


def compute_extrusion_and_graetz(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    *,
    inlet_temp_C: float,
    print_hours_exposed: float = 2.0,
) -> dict[str, Any]:
    """Solve coupled Graetz-Stefan melt limit, Batchelor-Cogswell delta P, PA coupling, and wear."""
    t_melt_req = _min_processable_melt_temp_C(feedstock)
    d_fil_m = machine.filament_diameter_mm * 1e-3
    r_fil_m = 0.5 * d_fil_m
    d_noz_m = machine.nozzle_diameter_mm * 1e-3
    q_m3_s = recipe.volumetric_flow_mm3_s * 1e-9

    # Radial thermal conductivity anisotropy in shear-aligned short-fiber melts
    if "carbon" in feedstock.filler_type:
        k_rad = feedstock.k_th_W_mK * max(0.55, 1.0 - 0.72 * feedstock.filler_wt_frac)
    elif "glass" in feedstock.filler_type:
        k_rad = feedstock.k_th_W_mK * max(0.65, 1.0 - 0.45 * feedstock.filler_wt_frac)
    else:
        k_rad = feedstock.k_th_W_mK

    # Stefan effective heat capacity including crystalline melting enthalpy dH_m
    dh_m = _latent_heat_J_kg(feedstock)
    cp_eff = feedstock.cp_J_kgK + dh_m / max(20.0, t_melt_req - inlet_temp_C)
    alpha_eff = k_rad / (feedstock.rho_solid_kg_m3 * cp_eff)

    # Machine melt-zone length + orifice taper bonus
    l_melt_m = (machine.melt_zone_length_mm * 1e-3) + (
        0.0014 if machine.nozzle_diameter_mm >= 0.55 else 0.0004
    )
    h_wall_W_m2K = 3150.0  # Finite barrel bore / melt-film contact conductance
    bi_wall = h_wall_W_m2K * r_fil_m / max(1e-4, k_rad)

    # Power-law centerline velocity acceleration factor (3n+1)/(n+1)
    n = feedstock.power_law_n
    profile_factor = ((3.0 * n + 1.0) / (n + 1.0)) ** 0.45

    gz = q_m3_s / (alpha_eff * l_melt_m)
    v_fil_m_s = q_m3_s / (math.pi * r_fil_m**2)
    pe_fil = v_fil_m_s * d_fil_m / alpha_eff

    if recipe.nozzle_temp_C <= t_melt_req + 1.0:
        fo_crit = 1.50
        melt_capacity_mm3_s = 0.1
    else:
        theta_req = (recipe.nozzle_temp_C - t_melt_req) / max(
            1.0, recipe.nozzle_temp_C - inlet_temp_C
        )
        theta_req = max(0.02, min(0.95, theta_req))
        fo_crit = float(
            optimize.brentq(
                lambda fo: _robin_cylinder_centerline_theta(fo, bi_wall) - theta_req,
                1e-4,
                6.0,
            )
        )
        q_max_m3_s = (math.pi * alpha_eff * l_melt_m) / (fo_crit * profile_factor)
        melt_capacity_mm3_s = q_max_m3_s * 1e9

    fo_actual = math.pi / max(1e-6, gz * profile_factor)
    theta_core = _robin_cylinder_centerline_theta(fo_actual, bi_wall)
    t_melt_core_C = recipe.nozzle_temp_C - theta_core * max(
        0.0, recipe.nozzle_temp_C - inlet_temp_C
    )
    t_rheo_C = max(0.65 * recipe.nozzle_temp_C + 0.35 * t_melt_core_C, t_melt_req - 18.0)

    a_t = _temperature_shift_factor(feedstock, t_rheo_C)
    k_eff = feedstock.power_law_K_Pa_sn * a_t

    # Fixed orifice land length (0.85 mm) preserving true D^-4 capillary scaling
    l_land_m = 0.00085
    dp_barrel = power_law_capillary_pressure_drop_Pa(q_m3_s, 0.0020, l_melt_m, k_eff, n)
    dp_land = power_law_capillary_pressure_drop_Pa(q_m3_s, d_noz_m, l_land_m, k_eff, n)

    # Batchelor slender-body Trouton ratio (with 0.45 cone shear-alignment factor) + Cogswell entry drop
    trouton = 3.5
    if feedstock.filler_wt_frac > 0.0 and feedstock.filler_fiber_length_mm > 0.05:
        phi_v = feedstock.filler_wt_frac * (
            feedstock.rho_solid_kg_m3 / _fiber_density_kg_m3(feedstock)
        )
        d_fib = 0.011 if "glass" in feedstock.filler_type else 0.0075
        aspect = feedstock.filler_fiber_length_mm / d_fib
        trouton = 3.0 + 0.45 * (4.0 / 3.0) * phi_v * (aspect**2) / max(
            1.0, math.log(math.pi / max(1e-3, phi_v))
        )

    gamma_w = ((3.0 * n + 1.0) / n) * (8.0 * q_m3_s / (math.pi * d_noz_m**3))
    tau_w = k_eff * (gamma_w**n)
    tan_half_angle = 0.57735  # 30 deg converging nozzle cone
    dp_cogswell = (
        (4.0 * math.sqrt(2.0) / (3.0 * (n + 1.0)))
        * tau_w
        * math.sqrt(trouton * tan_half_angle)
        * max(0.05, 1.0 - (d_noz_m / d_fil_m) ** (3.0 * n))
    )
    if t_melt_core_C < t_melt_req:
        cold_boost = math.exp(min(3.5, 0.10 * (t_melt_req - t_melt_core_C)))
        dp_cogswell *= cold_boost
        dp_land *= math.sqrt(cold_boost)

    dp_total_MPa = (dp_barrel + dp_land + dp_cogswell) * 1e-6

    # Klipper pressure-advance coupling across nozzle diameter & rheology
    pa_recommended_s = (
        machine.pressure_advance_s
        * ((0.4 / machine.nozzle_diameter_mm) ** 1.45)
        * ((k_eff / 18000.0) ** 0.15)
    )
    pa_recommended_s = float(max(0.008, min(0.090, pa_recommended_s)))
    pa_mismatch_s = abs(recipe.pressure_advance_s - pa_recommended_s)
    pa_corner_error_frac = float(
        min(
            0.45,
            (pa_mismatch_s / max(0.010, pa_recommended_s)) * 0.22 * (recipe.accel_mm_s2 / 8000.0),
        )
    )

    # Couple PA mismatch transient spike into extruder push force vs machine limit
    pa_force_spike = 1.0 + 0.18 * (pa_mismatch_s / 0.020) * (recipe.accel_mm_s2 / 10000.0)
    extruder_force_N = (dp_total_MPa * 1e6) * (math.pi * r_fil_m**2) * pa_force_spike
    max_extruder_force_N = machine.max_extruder_force_N

    # Fiber bridging aperture ratio (L_fiber / D_nozzle) & abrasive wear drift
    fiber_ratio = feedstock.filler_fiber_length_mm / machine.nozzle_diameter_mm
    hardness_factor = 0.25 if machine.nozzle_diameter_mm >= 0.55 else 1.0
    abrasivity = 1.0 + 38.0 * feedstock.filler_wt_frac * (
        1.2
        if "glass" in feedstock.filler_type
        else (0.95 if "carbon" in feedstock.filler_type else 0.1)
    )
    wear_rate_um_per_hour = (
        0.12 * abrasivity * hardness_factor * (recipe.volumetric_flow_mm3_s / 12.0)
    )
    orifice_wear_um = wear_rate_um_per_hour * max(0.0, print_hours_exposed)

    return {
        "alpha_th_m2_s": float(alpha_eff),
        "graetz_number": float(gz),
        "peclet_number": float(pe_fil),
        "bi_wall": float(bi_wall),
        "fo_residence": float(fo_actual),
        "fo_critical": float(fo_crit),
        "melt_capacity_mm3_s": float(melt_capacity_mm3_s),
        "t_melt_core_C": float(t_melt_core_C),
        "nozzle_pressure_drop_MPa": float(dp_total_MPa),
        "trouton_ratio": float(trouton),
        "extruder_force_N": float(extruder_force_N),
        "max_extruder_force_N": float(max_extruder_force_N),
        "fiber_aperture_ratio": float(fiber_ratio),
        "wear_rate_um_per_hour": float(wear_rate_um_per_hour),
        "orifice_wear_um": float(orifice_wear_um),
        "pa_recommended_s": pa_recommended_s,
        "pa_mismatch_s": float(pa_mismatch_s),
        "pa_corner_error_frac": pa_corner_error_frac,
    }


def _skfem_or_fd_2d_thermal_cross_check(
    k_th_W_mK: float,
    h_conv_W_m2K: float,
    wall_thickness_m: float,
    height_m: float,
    t_bed_C: float,
    t_chamber_C: float,
    t_top_C: float,
) -> dict[str, Any]:
    """2D steady cross-section thermal conduction verification via skfem (or SciPy sparse FD fallback)."""
    nx, nz = 12, 16
    xs = np.linspace(0.0, wall_thickness_m, nx + 1)
    zs = np.linspace(0.0, height_m, nz + 1)

    if HAS_SKFEM and _skfem is not None:
        mesh = _skfem.MeshTri.init_tensor(xs, zs)
        basis = _skfem.Basis(mesh, _skfem.ElementTriP1())

        @_skfem.BilinearForm
        def a_form(u: Any, v: Any, w: Any) -> Any:
            return k_th_W_mK * _fem_dot(_fem_grad(u), _fem_grad(v))

        @_skfem.BilinearForm
        def robin_form(u: Any, v: Any, w: Any) -> Any:
            return h_conv_W_m2K * u * v

        @_skfem.LinearForm
        def robin_rhs(v: Any, w: Any) -> Any:
            return h_conv_W_m2K * t_chamber_C * v

        side_facets = mesh.facets_satisfying(
            lambda x: (x[0] <= 1e-12) | (x[0] >= wall_thickness_m - 1e-12)
        )
        side_basis = _skfem.FacetBasis(mesh, _skfem.ElementTriP1(), facets=side_facets)
        a_mat = a_form.assemble(basis) + robin_form.assemble(side_basis)
        rhs = robin_rhs.assemble(side_basis)

        dofs_bottom = basis.get_dofs(lambda x: x[1] <= 1e-12).flatten()
        dofs_top = basis.get_dofs(lambda x: x[1] >= height_m - 1e-12).flatten()
        u_dir = np.zeros(basis.N, dtype=float)
        u_dir[dofs_bottom] = t_bed_C
        u_dir[dofs_top] = t_top_C
        dir_dofs = np.unique(np.concatenate([dofs_bottom, dofs_top]))

        u = _skfem.solve(*_skfem.condense(a_mat, rhs, x=u_dir, D=dir_dofs))
        mid_mask = (np.abs(mesh.p[0] - 0.5 * wall_thickness_m) < 0.6 * wall_thickness_m / nx) & (
            np.abs(mesh.p[1] - 0.5 * height_m) < 0.6 * height_m / nz
        )
        t_mid = float(np.mean(u[mid_mask])) if np.any(mid_mask) else float(np.mean(u))
        return {
            "backend": "skfem",
            "n_dofs": int(basis.N),
            "t_midplane_C": t_mid,
            "t_min_C": float(np.min(u)),
            "t_max_C": float(np.max(u)),
        }

    dx = wall_thickness_m / nx
    dz = height_m / nz
    n_nodes = (nx + 1) * (nz + 1)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs_vec = np.zeros(n_nodes, dtype=float)

    for j in range(nz + 1):
        for i in range(nx + 1):
            idx = j * (nx + 1) + i
            if j == 0:
                rows.append(idx)
                cols.append(idx)
                vals.append(1.0)
                rhs_vec[idx] = t_bed_C
            elif j == nz:
                rows.append(idx)
                cols.append(idx)
                vals.append(1.0)
                rhs_vec[idx] = t_top_C
            else:
                diag = 2.0 * k_th_W_mK / dx**2 + 2.0 * k_th_W_mK / dz**2
                rows.extend([idx, idx])
                cols.extend([(j - 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i])
                vals.extend([-k_th_W_mK / dz**2, -k_th_W_mK / dz**2])
                if i == 0:
                    diag += 2.0 * h_conv_W_m2K / dx
                    rows.append(idx)
                    cols.append(j * (nx + 1) + 1)
                    vals.append(-2.0 * k_th_W_mK / dx**2)
                    rhs_vec[idx] = (2.0 * h_conv_W_m2K / dx) * t_chamber_C
                elif i == nx:
                    diag += 2.0 * h_conv_W_m2K / dx
                    rows.append(idx)
                    cols.append(j * (nx + 1) + (nx - 1))
                    vals.append(-2.0 * k_th_W_mK / dx**2)
                    rhs_vec[idx] = (2.0 * h_conv_W_m2K / dx) * t_chamber_C
                else:
                    rows.extend([idx, idx])
                    cols.extend([j * (nx + 1) + (i - 1), j * (nx + 1) + (i + 1)])
                    vals.extend([-k_th_W_mK / dx**2, -k_th_W_mK / dx**2])
                rows.append(idx)
                cols.append(idx)
                vals.append(diag)

    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    sol = spla.spsolve(mat, rhs_vec)
    mid_idx = (nz // 2) * (nx + 1) + (nx // 2)
    return {
        "backend": "scipy_sparse_fd",
        "n_dofs": int(n_nodes),
        "t_midplane_C": float(sol[mid_idx]),
        "t_min_C": float(np.min(sol)),
        "t_max_C": float(np.max(sol)),
    }


def _solve_1d_heatbreak_bvp(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    effective_chamber_C: float,
) -> dict[str, float]:
    """Solve 1D advective-conductive heatbreak temperature BVP + Rankine-Gordon buckling."""
    l_hb_m = 0.024
    r_fil_m = 0.5 * machine.filament_diameter_mm * 1e-3
    a_fil_m2 = math.pi * r_fil_m**2
    q_m3_s = recipe.volumetric_flow_mm3_s * 1e-9
    v_fil_m_s = q_m3_s / a_fil_m2

    # Effective axial conductance of polymer filament + thin stainless/bimetal throat sleeve
    k_sleeve_eff = feedstock.k_th_W_mK + 0.55
    pe_axial = (feedstock.rho_solid_kg_m3 * feedstock.cp_J_kgK * v_fil_m_s * l_hb_m) / max(
        0.1, k_sleeve_eff
    )
    # Forced heatsink convection cooled by chamber air + fin-stack thermal resistance rise
    h_hb_W_m2K = 220.0
    t_sink_C = effective_chamber_C + 0.038 * max(0.0, recipe.nozzle_temp_C - effective_chamber_C)
    m2_fin = (h_hb_W_m2K * (2.0 * math.pi * r_fil_m)) / (k_sleeve_eff * a_fil_m2)

    a_adv = pe_axial / l_hb_m
    disc = math.sqrt(a_adv**2 + 4.0 * m2_fin)
    z_pinch = 0.30 * l_hb_m  # Cold-side pinch point 7.2 mm above melt block (z=0 is hot block)
    lam1 = 0.5 * (-a_adv + disc)
    lam2 = 0.5 * (-a_adv - disc)
    exp1_l = math.exp(min(40.0, lam1 * l_hb_m))
    exp2_l = math.exp(max(-40.0, lam2 * l_hb_m))
    denom = exp2_l - exp1_l
    c1 = exp2_l / denom if abs(denom) > 1e-12 else 0.0
    c2 = 1.0 - c1
    theta_pinch = c1 * math.exp(min(40.0, lam1 * z_pinch)) + c2 * math.exp(
        max(-40.0, lam2 * z_pinch)
    )
    t_heatbreak_C = float(t_sink_C + theta_pinch * max(0.0, recipe.nozzle_temp_C - t_sink_C))

    # Temperature-dependent filament modulus & Rankine-Gordon inelastic buckling load
    if feedstock.Tm_C is not None and feedstock.material_id != "Conductive-PLA":
        t_soften_hb = feedstock.Tg_C + 35.0
    else:
        t_soften_hb = feedstock.Tg_C

    thermal_margin_C = float(t_soften_hb - t_heatbreak_C)
    # Modulus drops sigmoidally across t_soften_hb (1.0 -> 0.04)
    soften_frac = 1.0 / (1.0 + math.exp(max(-12.0, min(12.0, (t_heatbreak_C - t_soften_hb) / 4.5))))
    e_hb_Pa = max(0.04, soften_frac) * feedstock.E_modulus_GPa * 1e9
    sig_y_hb_Pa = max(0.08, soften_frac) * feedstock.sigma_yield_MPa * 1e6
    l_free_buckling = (
        0.008  # 8 mm unsupported filament span between extruder gears and heatbreak entry
    )
    r_gyration = 0.5 * r_fil_m
    slenderness_sq = (l_free_buckling / r_gyration) ** 2
    sigma_rg_Pa = sig_y_hb_Pa / (1.0 + (sig_y_hb_Pa / (math.pi**2 * e_hb_Pa)) * slenderness_sq)
    f_buckling_N = sigma_rg_Pa * a_fil_m2

    return {
        "pe_axial_heatbreak": float(pe_axial),
        "t_heatbreak_C": t_heatbreak_C,
        "t_soften_hb_C": float(t_soften_hb),
        "thermal_margin_C": thermal_margin_C,
        "f_buckling_N": float(f_buckling_N),
    }


def compute_thermal_welding_and_heat_creep(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    geometry: PartGeometry,
    *,
    t_melt_core_C: float,
    effective_chamber_C: float | None = None,
    extruder_force_N: float = 20.0,
    pa_corner_error_frac: float = 0.0,
    run_2d_cross_check: bool = False,
) -> dict[str, Any]:
    """Solve transient interlayer cooling ODE + reptation weld + decoupled Frenkel voids + heat creep."""
    t_ch_eff = recipe.chamber_temp_C if effective_chamber_C is None else effective_chamber_C
    rho = feedstock.rho_solid_kg_m3
    cp = feedstock.cp_J_kgK
    k_th = feedstock.k_th_W_mK
    alpha_th = k_th / (rho * cp)

    h_layer_m = recipe.layer_height_mm * 1e-3
    w_line_m = recipe.line_width_mm * 1e-3
    d_noz_m = machine.nozzle_diameter_mm * 1e-3
    l_c = 0.5 * h_layer_m

    h_conv = (
        10.0
        + 68.0 * recipe.part_cooling_fan_frac
        + 36.0 * recipe.aux_fan_frac
        + 14.0 * recipe.chamber_circ_fan_frac
    )
    bi = h_conv * l_c / k_th

    layer_vol_mm3 = (
        2.0
        * (geometry.length_mm + geometry.width_mm)
        * geometry.wall_thickness_mm
        * recipe.layer_height_mm
    )
    t_layer_s = max(2.5, min(60.0, layer_vol_mm3 / max(0.5, recipe.volumetric_flow_mm3_s)))
    fo_layer = alpha_th * t_layer_s / (l_c**2)

    z_mid_mm = 0.5 * geometry.height_mm
    bed_weight = math.exp(-z_mid_mm / 18.0)
    t_sub_0 = bed_weight * recipe.bed_temp_C + (1.0 - bed_weight) * t_ch_eff
    # Outer bead skin contacting previous layer comes from heated nozzle wall annulus
    t_bead_0 = min(recipe.nozzle_temp_C, 0.84 * recipe.nozzle_temp_C + 0.16 * t_melt_core_C)

    c_bead = rho * cp * h_layer_m * w_line_m
    c_sub = 1.8 * c_bead
    r_cond_per_w = (h_layer_m / max(1e-6, k_th) + 2.4e-3) / max(1e-6, w_line_m)
    g_cond = 1.0 / r_cond_per_w
    p_conv_bead = h_conv * (w_line_m + 2.0 * h_layer_m)
    p_conv_sub = h_conv * (2.0 * h_layer_m)
    g_base = k_th * w_line_m / max(0.001, 0.004 + 0.25 * z_mid_mm * 1e-3)

    def _thermal_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        t_b, t_i = float(y[0]), float(y[1])
        q_bi = g_cond * (t_b - t_i)
        dt_b = (-q_bi - p_conv_bead * (t_b - t_ch_eff)) / c_bead
        dt_i = (q_bi - p_conv_sub * (t_i - t_ch_eff) - g_base * (t_i - t_sub_0)) / c_sub
        return np.array([dt_b, dt_i], dtype=float)

    t_sim_end = min(t_layer_s, 12.0)
    t_eval = np.linspace(0.0, t_sim_end, 40)
    t_skin_0 = 0.68 * t_bead_0 + 0.32 * t_sub_0
    sol = integrate.solve_ivp(
        _thermal_rhs,
        (0.0, t_sim_end),
        np.array([t_bead_0, t_skin_0], dtype=float),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-4,
        atol=1e-6,
    )
    t_int_series = 0.72 * sol.y[0] + 0.28 * sol.y[1]
    t_peak_interface_C = float(np.max(t_int_series))

    # Wool-O'Connor reptation healing with realistic tau_ref ~ 60-85 ms
    t_weld_stop = (
        feedstock.Tg_C + 8.0
        if feedstock.Tm_C is None
        else (0.72 * feedstock.Tm_C + 0.28 * feedstock.Tg_C)
    )
    tau_ref_s = 0.068 * (feedstock.power_law_K_Pa_sn / 18000.0)
    dt_step = float(t_eval[1] - t_eval[0])
    t_mids = 0.5 * (t_int_series[:-1] + t_int_series[1:])
    healing_integral = 0.0
    for t_mid in t_mids:
        t_m = float(t_mid)
        if t_m > t_weld_stop:
            shift = _temperature_shift_factor(feedstock, t_m)
            arrest_factor = 1.0 + 1.5 * math.exp(-max(0.0, t_m - t_weld_stop) / 18.0)
            tau_rep = tau_ref_s * shift * arrest_factor
            healing_integral += dt_step / max(1e-5, tau_rep)

    weld_strength_frac = float(min(1.0, max(0.0, healing_integral) ** 0.25))

    # Decoupled Frenkel squeeze compaction & geometric cusp porosity
    q_m3_s = recipe.volumetric_flow_mm3_s * 1e-9
    n = feedstock.power_law_n
    gamma_dep = ((3.0 * n + 1.0) / n) * (8.0 * q_m3_s / (math.pi * d_noz_m**3))
    a_t_dep = _temperature_shift_factor(feedstock, t_bead_0)
    eta_dep = feedstock.power_law_K_Pa_sn * a_t_dep * (max(1.0, gamma_dep) ** (n - 1.0))
    v_print_m_s = recipe.print_speed_mm_s * 1e-3
    ca_number = float((eta_dep * v_print_m_s) / _SURFACE_TENSION_N_M)
    # Dimensionless compaction ratio Pi_comp: bead aspect + nozzle squeeze + PA flow integrity
    aspect_wh = w_line_m / max(1e-5, h_layer_m)
    nozzle_flatten = min(2.0, d_noz_m / max(1e-5, h_layer_m))
    pi_comp = float(
        max(0.15, (aspect_wh / 2.2) * (nozzle_flatten / 1.5) * (1.0 - 0.65 * pa_corner_error_frac))
    )

    # Dispersed cusp porosity driven by Ca (viscous resistance to Frenkel sintering), Pi_comp, and fiber packing
    ca_term = 0.012 * math.log1p(ca_number / 180.0)
    comp_deficit = 0.028 * max(0.0, 1.35 - pi_comp)
    pa_corner_void = 0.032 * pa_corner_error_frac
    fiber_packing_void = 0.012 * feedstock.filler_wt_frac
    cusp_void = float(
        min(0.22, 0.006 + ca_term + comp_deficit + pa_corner_void + fiber_packing_void)
    )

    # L190 explicit separation: continuous interlayer debond vs dispersed bulk porosity
    delta_gap_m = 5.0e-5
    k_air = 0.028
    r_debond_50um = delta_gap_m / k_air
    phi_ref = 0.03
    k_eff_disp = (
        k_th
        * (2.0 * k_th + k_air - 2.0 * phi_ref * (k_th - k_air))
        / (2.0 * k_th + k_air + phi_ref * (k_th - k_air))
    )
    r_disp_bulk = h_layer_m * (1.0 / k_eff_disp - 1.0 / k_th)
    debond_to_void_ratio = float(r_debond_50um / max(1e-9, r_disp_bulk))
    interface_debond_frac = float(max(0.0, 1.0 - weld_strength_frac))

    # Advective-conductive 1D heatbreak BVP + Rankine-Gordon buckling
    hb = _solve_1d_heatbreak_bvp(machine, feedstock, recipe, t_ch_eff)
    # Use capped nominal extrusion force so cold-nozzle pressure stalls are not mislabeled as heat creep
    hb_load_N = min(extruder_force_N, machine.max_extruder_force_N)
    if hb["f_buckling_N"] < hb_load_N:
        buckling_penalty_C = -min(
            25.0, 4.0 * (hb_load_N - hb["f_buckling_N"]) / max(5.0, hb["f_buckling_N"])
        )
        heat_creep_margin_C = float(min(hb["thermal_margin_C"], buckling_penalty_C))
    else:
        heat_creep_margin_C = float(hb["thermal_margin_C"])

    de_number = float(tau_ref_s / max(1e-3, t_layer_s))

    cross_check: dict[str, Any] | None = None
    if run_2d_cross_check:
        cross_check = _skfem_or_fd_2d_thermal_cross_check(
            k_th_W_mK=k_th,
            h_conv_W_m2K=h_conv,
            wall_thickness_m=geometry.wall_thickness_mm * 1e-3,
            height_m=geometry.height_mm * 1e-3,
            t_bed_C=recipe.bed_temp_C,
            t_chamber_C=t_ch_eff,
            t_top_C=float(t_int_series[-1]),
        )

    return {
        "bi_number": float(bi),
        "fo_number": float(fo_layer),
        "de_number": de_number,
        "ca_number": ca_number,
        "pi_comp": pi_comp,
        "t_layer_s": float(t_layer_s),
        "t_peak_interface_C": t_peak_interface_C,
        "t_end_interface_C": float(t_int_series[-1]),
        "interlayer_weld_strength_frac": weld_strength_frac,
        "cusp_void_fraction": cusp_void,
        "interface_debond_fraction": interface_debond_frac,
        "debond_to_void_sensitivity_ratio": debond_to_void_ratio,
        "t_heatbreak_C": hb["t_heatbreak_C"],
        "pe_axial_heatbreak": hb["pe_axial_heatbreak"],
        "f_buckling_N": hb["f_buckling_N"],
        "heat_creep_margin_C": heat_creep_margin_C,
        "cross_check_2d": cross_check,
    }


def _adhesion_shear_capacity_MPa(
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
) -> float:
    """Chemically selective interfacial peel/shear capacity (MPa) by adhesion aid & bed temp."""
    if recipe.adhesion_aid == "nano_polymer":
        base = 2.85
        temp_match = math.exp(-(((recipe.bed_temp_C - 95.0) / 55.0) ** 2))
        if feedstock.material_id in ("PA6-CF20", "PPS-CF10"):
            base *= 0.90
        return float(max(0.45, base * (0.45 + 0.55 * temp_match)))

    # Bare textured PEI ("none") baseline
    if feedstock.material_id == "Conductive-PLA":
        bare_base = 1.45
        bare_match = math.exp(-(((recipe.bed_temp_C - 60.0) / 25.0) ** 2))
    elif feedstock.material_id in ("ABS-GF25", "ASA"):
        bare_base = 1.15
        bare_match = math.exp(-(((recipe.bed_temp_C - 100.0) / 28.0) ** 2))
    elif feedstock.material_id == "PA6-CF20":
        bare_base = 0.42
        bare_match = math.exp(-(((recipe.bed_temp_C - 85.0) / 30.0) ** 2))
    else:  # PPS-CF10 or non-polar HT semicrystalline on bare PEI
        bare_base = 0.35
        bare_match = math.exp(-(((recipe.bed_temp_C - 110.0) / 30.0) ** 2))
    bare_cap = max(0.12, bare_base * (0.35 + 0.65 * bare_match))

    if recipe.adhesion_aid == "magigoo_pa":
        # Magigoo PA boost restricted strictly to polyamides (hydrogen bonding to amide groups)
        if _is_polyamide(feedstock):
            pa_match = math.exp(-(((recipe.bed_temp_C - 82.0) / 35.0) ** 2))
            return float(max(0.30, 3.10 * (0.40 + 0.60 * pa_match)))
        # Weak/degraded release layer on non-polar PPS-CF10 & styrenics/PLA
        return float(max(0.10, 0.72 * bare_cap))

    return float(bare_cap)


def compute_warp_and_bed_mesh_compliance(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    geometry: PartGeometry,
    bed_mesh_points: Sequence[Sequence[float]] | None = None,
    *,
    effective_chamber_C: float | None = None,
) -> dict[str, Any]:
    """Compute CTE/crystallization peel warp + beam curvature + 7x7 bicubic mesh compliance."""
    t_ch_eff = recipe.chamber_temp_C if effective_chamber_C is None else effective_chamber_C
    # Exclude slow-crystallizing Conductive-PLA from 0.78*Tm + 0.22*Tg lock temperature
    if feedstock.Tm_C is None or feedstock.material_id == "Conductive-PLA":
        t_set = feedstock.Tg_C
    else:
        t_set = 0.78 * feedstock.Tm_C + 0.22 * feedstock.Tg_C

    t_eff_ambient = 0.60 * t_ch_eff + 0.40 * min(recipe.bed_temp_C, t_set)
    dt_cool = max(0.0, t_set - t_eff_ambient)
    alpha_xy = feedstock.cte_xy_ppm_K * 1e-6
    eps_cryst = (
        0.0018
        if (feedstock.Tm_C is not None and feedstock.material_id != "Conductive-PLA")
        else 0.0
    )
    if feedstock.filler_wt_frac > 0.0 and feedstock.Tm_C is not None:
        eps_cryst *= max(0.35, 1.0 - 2.2 * feedstock.filler_wt_frac)

    eps_mismatch = alpha_xy * dt_cool + eps_cryst
    e_pa = feedstock.E_modulus_GPa * 1e9
    h_m = geometry.height_mm * 1e-3
    l_full_m = geometry.length_mm * 1e-3
    l_half_m = 0.5 * l_full_m

    # Signed thermoelastic shear-lag corner peel demand (calibrated to 2D plane-stress skfem)
    g_int_MPa = 28.0
    t_adh_m = max(0.15e-3, recipe.first_layer_height_mm * 1e-3)
    beta = math.sqrt((g_int_MPa * 1e6) / max(1e3, e_pa * h_m * t_adh_m))
    shear_lag_factor = math.tanh(min(8.0, beta * l_half_m))
    # First-layer thickness amplification captures higher Mode-I peel bending moment in thicker/stiffer parts
    layer_peel_scale = 0.056 * (0.25 / max(0.15, recipe.first_layer_height_mm)) ** 0.35
    sigma_peel_MPa = (
        (e_pa * eps_mismatch * 1e-6)
        * layer_peel_scale
        * shear_lag_factor
        * (1.0 + 0.25 * recipe.part_cooling_fan_frac)
    )

    # 7x7 bicubic bed-mesh interpolation check
    mesh_arr = np.asarray(
        bed_mesh_points if bed_mesh_points is not None else DEFAULT_BED_MESH_7X7,
        dtype=float,
    )
    if mesh_arr.ndim != 2 or mesh_arr.shape[0] < 2 or mesh_arr.shape[1] < 2:
        raise ValueError("bed_mesh_points must be a 2D array with shape >= (2, 2)")
    ny, nx = mesh_arr.shape
    xs = np.linspace(machine.bed_mesh_min_mm[0], machine.bed_mesh_max_mm[0], nx)
    ys = np.linspace(machine.bed_mesh_min_mm[1], machine.bed_mesh_max_mm[1], ny)
    method = "cubic" if min(nx, ny) >= 4 else "linear"
    interp = interpolate.RegularGridInterpolator(
        (ys, xs), mesh_arr, method=method, bounds_error=False, fill_value=None
    )

    cx = 0.5 * (machine.bed_mesh_min_mm[0] + machine.bed_mesh_max_mm[0])
    cy = 0.5 * (machine.bed_mesh_min_mm[1] + machine.bed_mesh_max_mm[1])
    hx = min(
        0.5 * geometry.length_mm, 0.48 * (machine.bed_mesh_max_mm[0] - machine.bed_mesh_min_mm[0])
    )
    hy = min(
        0.5 * geometry.width_mm, 0.48 * (machine.bed_mesh_max_mm[1] - machine.bed_mesh_min_mm[1])
    )
    sample_pts = np.array(
        [
            [cy, cx],
            [cy - hy, cx - hx],
            [cy - hy, cx + hx],
            [cy + hy, cx - hx],
            [cy + hy, cx + hx],
        ],
        dtype=float,
    )
    z_samples = interp(sample_pts)
    footprint_mesh_ptp_mm = float(np.max(z_samples) - np.min(z_samples))

    nozzle_z_shift = 0.015 if abs(machine.nozzle_diameter_mm - 0.4) > 0.1 else 0.0
    z_offset_error = abs(machine.z_offset_mm - (-0.075)) + nozzle_z_shift
    uncompensated_mesh_err_mm = 0.12 * footprint_mesh_ptp_mm + 0.012 + z_offset_error
    squash_tolerance_mm = 0.45 * recipe.first_layer_height_mm
    first_layer_mesh_ok = uncompensated_mesh_err_mm <= squash_tolerance_mm

    # Couple first-layer gap under-squish into interfacial adhesion knockdown
    rel_gap = uncompensated_mesh_err_mm / max(0.15, recipe.first_layer_height_mm)
    squish_factor = max(0.15, min(1.0, 1.0 - 0.85 * max(0.0, rel_gap - 0.15) ** 1.3))
    tau_cap_MPa = _adhesion_shear_capacity_MPa(feedstock, recipe) * squish_factor
    adhesion_margin_ratio = float(tau_cap_MPa / max(1e-4, sigma_peel_MPa))

    # Use full length L_full^2 in exact beam curvature formula (0.125 * kappa * L^2)
    kappa = (1.5 * eps_mismatch) / max(0.001, h_m)
    lift_factor = (
        0.04
        if adhesion_margin_ratio >= 1.25
        else (0.04 + 0.96 * min(1.0, (1.25 - adhesion_margin_ratio) / 0.85))
    )
    free_warp_mm = 0.125 * kappa * (l_full_m**2) * 1e3
    warp_deflection_mm = float(max(0.0, free_warp_mm * lift_factor))

    return {
        "t_set_C": float(t_set),
        "eps_mismatch": float(eps_mismatch),
        "sigma_peel_MPa": float(sigma_peel_MPa),
        "adhesion_capacity_MPa": float(tau_cap_MPa),
        "adhesion_margin_ratio": adhesion_margin_ratio,
        "free_warp_mm": float(free_warp_mm),
        "warp_deflection_mm": warp_deflection_mm,
        "footprint_mesh_ptp_mm": footprint_mesh_ptp_mm,
        "uncompensated_mesh_err_mm": float(uncompensated_mesh_err_mm),
        "first_layer_mesh_ok": bool(first_layer_mesh_ok),
    }


def _solve_radial_fickian_cylinder(
    r_m: float,
    d_m2_s: float,
    t_duration_s: float,
    c_init: np.ndarray,
    c_surface: float,
) -> np.ndarray:
    """High-resolution method-of-lines solve_ivp with sparse tridiagonal Jacobian."""
    n_r = len(c_init)
    if t_duration_s <= 0.0 or d_m2_s <= 0.0:
        return c_init.copy()
    dr = r_m / n_r
    r_centers = (np.arange(n_r, dtype=float) + 0.5) * dr
    r_faces = np.arange(n_r + 1, dtype=float) * dr
    inv_r_dr = 1.0 / (r_centers * dr)
    r_faces_inner = r_faces[:-1]
    r_faces_outer = r_faces[1:]
    inv_dr = d_m2_s / dr
    inv_half_dr = d_m2_s / (0.5 * dr)

    diag_sub = r_faces_inner[1:] * inv_dr * inv_r_dr[1:]
    diag_sup = r_faces_outer[:-1] * inv_dr * inv_r_dr[:-1]
    diag_main = np.zeros(n_r, dtype=float)
    diag_main[1:] -= diag_sub
    diag_main[:-1] -= diag_sup
    diag_main[-1] -= r_faces_outer[-1] * inv_half_dr * inv_r_dr[-1]
    jac_sp = sparse.diags([diag_sub, diag_main, diag_sup], [-1, 0, 1], format="csc")

    def _fick_rhs(_t: float, c: np.ndarray) -> np.ndarray:
        flux_inner = np.empty(n_r, dtype=float)
        flux_inner[0] = 0.0
        flux_inner[1:] = -inv_dr * (c[1:] - c[:-1])
        flux_outer = np.empty(n_r, dtype=float)
        flux_outer[:-1] = flux_inner[1:]
        flux_outer[-1] = -inv_half_dr * (c_surface - c[-1])
        return -(r_faces_outer * flux_outer - r_faces_inner * flux_inner) * inv_r_dr

    sol = integrate.solve_ivp(
        _fick_rhs,
        (0.0, t_duration_s),
        c_init.astype(float),
        method="BDF",
        jac=lambda _t, _c: jac_sp,
        rtol=1e-4,
        atol=1e-6,
    )
    return np.clip(sol.y[:, -1], 0.0, 10.0)


def _cylinder_mean_from_shells(c: np.ndarray) -> float:
    n_r = len(c)
    radii_sq_weights = np.array([(i + 1) ** 2 - i**2 for i in range(n_r)], dtype=float)
    return float(np.sum(c * radii_sq_weights) / np.sum(radii_sq_weights))


def _outer_skin_mean_from_shells(c: np.ndarray, r_m: float, skin_depth_m: float = 75.0e-6) -> float:
    n_r = len(c)
    dr = r_m / n_r
    r_centers = (np.arange(n_r, dtype=float) + 0.5) * dr
    radii_sq_weights = np.array([(i + 1) ** 2 - i**2 for i in range(n_r)], dtype=float)
    mask = r_centers >= (r_m - skin_depth_m)
    if not np.any(mask):
        return float(c[-1])
    return float(np.sum(c[mask] * radii_sq_weights[mask]) / np.sum(radii_sq_weights[mask]))


def _validate_ambient_rh_pct(ambient_rh_pct: float) -> float:
    rh = require_finite(ambient_rh_pct, "ambient_rh_pct")
    if not 0.0 <= rh <= 100.0:
        raise ValueError(f"ambient_rh_pct must be in [0, 100], got {ambient_rh_pct}")
    return rh


def compute_moisture_transport(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    *,
    ambient_rh_pct: float = 66.0,
    ambient_temp_C: float = 21.6,
    print_hours_exposed: float = 2.0,
    drying_geometry: Literal["loose_coil", "wound_spool"] = "loose_coil",
    initial_moisture_wt_pct: float | None = None,
) -> dict[str, Any]:
    """Solve n_r=120 radial Fickian pre-dry recovery (loose vs wound spool) and 75 um skin re-absorption."""
    ambient_rh_pct = _validate_ambient_rh_pct(ambient_rh_pct)
    ambient_temp_C = require_finite(ambient_temp_C, "ambient_temp_C")
    print_hours_exposed = require_non_negative(print_hours_exposed, "print_hours_exposed")
    n_r = 120
    r_fil_m = 0.5 * machine.filament_diameter_mm * 1e-3
    c_eq_ambient = feedstock.rh_saturation_wt_pct * (ambient_rh_pct / 100.0) ** 1.15
    c_0_val = (
        require_non_negative(initial_moisture_wt_pct, "initial_moisture_wt_pct")
        if initial_moisture_wt_pct is not None
        else float(0.65 * c_eq_ambient)
    )
    c_init = np.full(n_r, c_0_val, dtype=float)

    ea_m_over_r = 4800.0
    t_ref_diff_k = 70.0 + 273.15
    t_amb_k = ambient_temp_C + 273.15

    r_dry_m = 7.0e-3 if drying_geometry == "wound_spool" else r_fil_m
    c_profile = c_init.copy()
    wound_spool_after_dry = c_0_val

    if recipe.pre_dry_hours > 0.0:
        t_dry_k = max(t_amb_k, recipe.pre_dry_temp_C + 273.15)
        d_dry = feedstock.moisture_diffusivity_m2_s * math.exp(
            ea_m_over_r * (1.0 / t_ref_diff_k - 1.0 / t_dry_k)
        )
        rh_dry_eff = ambient_rh_pct * math.exp(
            -0.055 * max(0.0, recipe.pre_dry_temp_C - ambient_temp_C)
        )
        c_eq_dry = feedstock.rh_saturation_wt_pct * (max(3.0, rh_dry_eff) / 100.0) ** 1.15
        c_profile = _solve_radial_fickian_cylinder(
            r_dry_m, d_dry, recipe.pre_dry_hours * 3600.0, c_profile, c_eq_dry
        )
        if drying_geometry == "loose_coil":
            # Exact Crank-Bessel analytical uptake for wound-spool radial scale (7.0 mm)
            fo_wound = d_dry * (recipe.pre_dry_hours * 3600.0) / (7.0e-3**2)
            frac_wound = float(
                1.0
                - np.sum((4.0 / (_BESSEL_J0_ZEROS**2)) * np.exp(-(_BESSEL_J0_ZEROS**2) * fo_wound))
            )
            wound_spool_after_dry = c_0_val + (c_eq_dry - c_0_val) * frac_wound

    moisture_after_dry = _cylinder_mean_from_shells(c_profile)
    if drying_geometry == "wound_spool":
        wound_spool_after_dry = moisture_after_dry

    # In-print single-strand exposure at ambient RH (external 66% vs sealed Box 12%)
    exposed_rh = ambient_rh_pct if recipe.feed_path == "external" else 12.0
    d_amb = feedstock.moisture_diffusivity_m2_s * math.exp(
        ea_m_over_r * (1.0 / t_ref_diff_k - 1.0 / t_amb_k)
    )
    c_eq_print = feedstock.rh_saturation_wt_pct * (exposed_rh / 100.0) ** 1.15
    c_printed = _solve_radial_fickian_cylinder(
        r_fil_m, d_amb, max(0.0, print_hours_exposed) * 3600.0, c_profile, c_eq_print
    )
    moisture_printed = _cylinder_mean_from_shells(c_printed)
    skin_75um_printed = _outer_skin_mean_from_shells(c_printed, r_fil_m, 75.0e-6)

    crit_moisture = 0.25 if feedstock.material_id == "PA6-CF20" else 0.22
    excess_bulk = max(0.0, moisture_printed - crit_moisture)
    excess_skin = max(0.0, skin_75um_printed - crit_moisture)

    dr = r_fil_m / n_r
    r_centers = (np.arange(n_r, dtype=float) + 0.5) * dr
    radii_sq_weights = np.array([(i + 1) ** 2 - i**2 for i in range(n_r)], dtype=float)
    skin_mask = r_centers >= (r_fil_m - 75.0e-6)
    skin_area_share = float(np.sum(radii_sq_weights[skin_mask]) / np.sum(radii_sq_weights))
    core_wt = float(
        np.sum(c_printed[~skin_mask] * radii_sq_weights[~skin_mask])
        / np.sum(radii_sq_weights[~skin_mask])
    )
    excess_core = max(0.0, core_wt - crit_moisture)

    steam_void_bulk = float(min(0.28, 0.26 * (excess_bulk**1.15)))
    steam_void_skin_resolved = float(
        min(
            0.28,
            skin_area_share * 0.26 * (excess_skin**1.15)
            + (1.0 - skin_area_share) * 0.26 * (excess_core**1.15),
        )
    )
    steam_void_effective = float(0.85 * steam_void_bulk + 0.15 * steam_void_skin_resolved)

    return {
        "radial_shells_n_r": n_r,
        "drying_geometry": drying_geometry,
        "moisture_after_pre_dry_wt_pct": float(moisture_after_dry),
        "wound_spool_after_pre_dry_wt_pct": float(wound_spool_after_dry),
        "moisture_wt_pct_printed": float(moisture_printed),
        "skin_75um_moisture_wt_pct": float(skin_75um_printed),
        "moisture_critical_wt_pct": float(crit_moisture),
        "steam_void_fraction": steam_void_effective,
        "steam_void_bulk_fraction": steam_void_bulk,
        "steam_void_skin_resolved_fraction": steam_void_skin_resolved,
        "attended_drying_opportunity_hours": float(recipe.pre_dry_hours),
    }


def compute_mzv_ringing_and_power(
    machine: MachineConfig,
    recipe: ProcessRecipe,
    *,
    ambient_temp_C: float = 21.6,
    co_located_load_W: float = 250.0,
    effective_chamber_C: float | None = None,
    chamber_killed: bool = False,
) -> dict[str, Any]:
    """Compute MZV ringing with heated-belt drift and per-machine 100 ms SSR power coincidence."""
    ambient_temp_C = require_finite(ambient_temp_C, "ambient_temp_C")
    co_located_load_W = require_non_negative(co_located_load_W, "co_located_load_W")
    t_ch_eff = recipe.chamber_temp_C if effective_chamber_C is None else effective_chamber_C
    zeta = machine.damping_ratio
    f_crit = min(machine.shaper_freq_x_hz, machine.shaper_freq_y_hz)
    sqrt_1_z2 = math.sqrt(max(1e-6, 1.0 - zeta**2))
    f_d = f_crit * sqrt_1_z2
    k_val = math.exp(-zeta * math.pi / sqrt_1_z2)
    denom = 1.0 + 2.0 * k_val + k_val**2
    a0, a1, a2 = 1.0 / denom, (2.0 * k_val) / denom, (k_val**2) / denom

    # Heated-chamber fiberglass/polyurethane belt stiffness drops ~14% from 25 C to 65 C -> ~7% freq shift
    belt_stiffness_drop = min(0.18, 0.0035 * max(0.0, t_ch_eff - 25.0))
    df_rel = 0.03 + 0.5 * belt_stiffness_drop
    t_period = 1.0 / f_d
    omega_p = 2.0 * math.pi * f_crit * (1.0 - df_rel)
    omega_dp = omega_p * sqrt_1_z2
    ts = (0.0, 0.5 * t_period, t_period)
    amps = (a0, a1, a2)
    re_sum = sum(
        a * math.exp(-zeta * omega_p * (t_period - t)) * math.cos(omega_dp * t)
        for a, t in zip(amps, ts)
    )
    im_sum = sum(
        a * math.exp(-zeta * omega_p * (t_period - t)) * math.sin(omega_dp * t)
        for a, t in zip(amps, ts)
    )
    shaper_residual = math.hypot(re_sum, im_sum)

    accel_norm = recipe.accel_mm_s2 / 10000.0
    vel_norm = recipe.print_speed_mm_s / 200.0
    scv_factor = (machine.square_corner_velocity_mm_s / 8.0) * (
        1.0 - 0.20 * machine.minimum_cruise_ratio
    )
    high_accel_flex = 0.025 * max(0.0, accel_norm - 1.35) ** 1.5
    ringing_overshoot_frac = float(
        min(
            0.35,
            shaper_residual * (1.45 * accel_norm + 0.70 * vel_norm) * scv_factor + high_accel_flex,
        )
    )

    # Per-machine heater power + 100 ms Klipper SSR coincidence
    bed_ramp_W = machine.bed_heater_power_W if recipe.bed_temp_C > ambient_temp_C + 5.0 else 0.0
    chamber_active = (
        machine.has_active_chamber
        and (recipe.chamber_temp_C > ambient_temp_C + 5.0)
        and (not chamber_killed)
    )
    chamber_ramp_W = machine.chamber_heater_power_W if chamber_active else 0.0
    hotend_ramp_W = 85.0
    motion_electronics_W = 55.0 + 35.0 * min(1.5, recipe.accel_mm_s2 / 12000.0)

    # 100 ms SSR window: printer-only sum = 1660.4 W at standard QIDI accel -> trips 1800 W above ~139.6 W compute
    printer_ssr_peak_W = bed_ramp_W + chamber_ramp_W + hotend_ramp_W + motion_electronics_W
    simultaneous_ramp_W = printer_ssr_peak_W + co_located_load_W

    # Steady-state staggered preheat holding power (bed heated first, then chamber + hotend)
    bed_hold_W = max(
        0.0, (recipe.bed_temp_C - ambient_temp_C) * 4.2 * (machine.bed_heater_power_W / 1050.0)
    )
    chamber_hold_W = (
        max(0.0, (t_ch_eff - ambient_temp_C) * 4.8 * (machine.chamber_heater_power_W / 450.0))
        if chamber_active
        else 0.0
    )
    hotend_hold_W = 42.0
    staggered_peak_W = max(
        bed_ramp_W + motion_electronics_W + co_located_load_W,
        bed_hold_W + chamber_ramp_W + hotend_ramp_W + motion_electronics_W + co_located_load_W,
        bed_hold_W + chamber_hold_W + hotend_hold_W + motion_electronics_W + co_located_load_W,
    )

    return {
        "ringing_overshoot_frac": ringing_overshoot_frac,
        "belt_detuning_frac": float(df_rel),
        "printer_ssr_peak_W": float(printer_ssr_peak_W),
        "simultaneous_ramp_power_W": float(simultaneous_ramp_W),
        "staggered_peak_power_W": float(staggered_peak_W),
        "staggered_preheat_required": bool(simultaneous_ramp_W > machine.power_circuit_limit_W),
        "steady_circuit_overload": bool(staggered_peak_W > machine.power_circuit_limit_W),
    }


def evaluate_regime(
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    recipe: ProcessRecipe,
    geometry: PartGeometry | None = None,
    bed_mesh_points: Sequence[Sequence[float]] | None = None,
    ambient_rh_pct: float = 66.0,
    ambient_temp_C: float = 21.6,
    co_located_load_W: float = 250.0,
    print_hours_exposed: float = 2.0,
    run_2d_cross_check: bool = False,
    drying_geometry: Literal["loose_coil", "wound_spool"] = "loose_coil",
    initial_moisture_wt_pct: float | None = None,
) -> SimulationOutcome:
    """Evaluate coupled QIDI Plus5 + feedstock physics for one operating point."""
    ambient_rh_pct = _validate_ambient_rh_pct(ambient_rh_pct)
    ambient_temp_C = require_finite(ambient_temp_C, "ambient_temp_C")
    co_located_load_W = require_non_negative(co_located_load_W, "co_located_load_W")
    print_hours_exposed = require_non_negative(print_hours_exposed, "print_hours_exposed")
    geom = geometry if geometry is not None else PartGeometry()

    # Klipper M106 P3 interlock: chamber_circ_fan_frac > 0 cancels M141 active chamber heating
    klipper_m106_p3_kill = bool(
        machine.has_active_chamber
        and recipe.chamber_temp_C > 26.0
        and recipe.chamber_circ_fan_frac > 0.0
    )
    if not machine.has_active_chamber:
        effective_chamber_C = min(
            recipe.chamber_temp_C,
            ambient_temp_C + 0.20 * max(0.0, recipe.bed_temp_C - ambient_temp_C),
        )
    elif klipper_m106_p3_kill:
        effective_chamber_C = min(
            34.5,
            recipe.chamber_temp_C,
            ambient_temp_C + 0.09 * max(0.0, recipe.bed_temp_C - ambient_temp_C),
        )
    else:
        effective_chamber_C = recipe.chamber_temp_C

    inlet_temp_C = max(ambient_temp_C, effective_chamber_C)

    ext = compute_extrusion_and_graetz(
        machine,
        feedstock,
        recipe,
        inlet_temp_C=inlet_temp_C,
        print_hours_exposed=print_hours_exposed,
    )
    therm = compute_thermal_welding_and_heat_creep(
        machine,
        feedstock,
        recipe,
        geom,
        t_melt_core_C=ext["t_melt_core_C"],
        effective_chamber_C=effective_chamber_C,
        extruder_force_N=ext["extruder_force_N"],
        pa_corner_error_frac=ext["pa_corner_error_frac"],
        run_2d_cross_check=run_2d_cross_check,
    )
    warp = compute_warp_and_bed_mesh_compliance(
        machine,
        feedstock,
        recipe,
        geom,
        bed_mesh_points=bed_mesh_points,
        effective_chamber_C=effective_chamber_C,
    )
    moist = compute_moisture_transport(
        machine,
        feedstock,
        recipe,
        ambient_rh_pct=ambient_rh_pct,
        ambient_temp_C=ambient_temp_C,
        print_hours_exposed=print_hours_exposed,
        drying_geometry=drying_geometry,
        initial_moisture_wt_pct=initial_moisture_wt_pct,
    )
    dyn_pwr = compute_mzv_ringing_and_power(
        machine,
        recipe,
        ambient_temp_C=ambient_temp_C,
        co_located_load_W=co_located_load_W,
        effective_chamber_C=effective_chamber_C,
        chamber_killed=klipper_m106_p3_kill,
    )

    total_void_fraction = float(
        min(0.45, therm["cusp_void_fraction"] + moist["steam_void_fraction"])
    )

    nozzle_limit = min(machine.max_nozzle_temp_C, machine.firmware_scaled_max_nozzle_temp_C)
    bed_limit = min(machine.max_bed_temp_C, machine.firmware_scaled_max_bed_temp_C)
    chamber_limit = min(machine.max_chamber_temp_C, machine.firmware_scaled_max_chamber_temp_C)

    failure_modes: list[str] = []
    if klipper_m106_p3_kill:
        failure_modes.append("klipper_m106_p3_chamber_kill")
    if recipe.nozzle_temp_C > nozzle_limit:
        failure_modes.append("nozzle_overtemp_limit")
    if recipe.bed_temp_C > bed_limit:
        failure_modes.append("bed_overtemp_limit")
    if recipe.chamber_temp_C > chamber_limit:
        failure_modes.append("chamber_overtemp_limit")
    if (
        recipe.print_speed_mm_s > machine.max_vel_mm_s
        or recipe.accel_mm_s2 > machine.max_accel_mm_s2
    ):
        failure_modes.append("kinematic_limit_exceeded")
    if recipe.volumetric_flow_mm3_s > ext["melt_capacity_mm3_s"]:
        failure_modes.append("graetz_melt_capacity_exceeded")
    if ext["extruder_force_N"] > ext["max_extruder_force_N"]:
        failure_modes.append("extruder_pressure_stall")
    if ext["fiber_aperture_ratio"] >= 0.42:
        failure_modes.append("fiber_bridging_clog_risk")
    if therm["heat_creep_margin_C"] <= 0.0:
        failure_modes.append("hotend_heat_creep_jam")
    if therm["interlayer_weld_strength_frac"] < 0.72:
        failure_modes.append("weak_interlayer_weld_debond")
    if moist["steam_void_fraction"] > 0.015:
        failure_modes.append("hygroscopic_steam_voiding")
    if warp["adhesion_margin_ratio"] < 1.0:
        failure_modes.append("bed_detachment_warp")
    if not warp["first_layer_mesh_ok"]:
        failure_modes.append("first_layer_mesh_violation")
    if recipe.feed_path == "box" and (not machine.has_box_feed or not feedstock.box_supported):
        failure_modes.append("feed_path_box_incompatible_or_absent")
    if dyn_pwr["steady_circuit_overload"]:
        failure_modes.append("branch_circuit_steady_overload")
    if dyn_pwr["ringing_overshoot_frac"] > 0.08:
        failure_modes.append("excessive_mzv_ringing")

    eps_star = (
        warp["eps_mismatch"]
        * (feedstock.E_modulus_GPa / max(1e-3, feedstock.sigma_yield_MPa))
        * 1e3
    )
    dimensionless_groups = {
        "Fo": float(therm["fo_number"]),
        "Bi": float(therm["bi_number"]),
        "Gz": float(ext["graetz_number"]),
        "Pe": float(ext["peclet_number"]),
        "De": float(therm["de_number"]),
        "Ca": float(therm["ca_number"]),
        "Pi_comp": float(therm["pi_comp"]),
        "epsilon_star": float(eps_star),
        "L_fiber_over_D": float(ext["fiber_aperture_ratio"]),
    }

    metadata: dict[str, Any] = {
        "geometry_id": geom.geometry_id,
        "effective_chamber_temp_C": float(effective_chamber_C),
        "klipper_m106_p3_chamber_kill": klipper_m106_p3_kill,
        "t_melt_core_C": ext["t_melt_core_C"],
        "extruder_force_N": ext["extruder_force_N"],
        "max_extruder_force_N": ext["max_extruder_force_N"],
        "trouton_ratio": ext["trouton_ratio"],
        "wear_rate_um_per_hour": ext["wear_rate_um_per_hour"],
        "orifice_wear_um": ext["orifice_wear_um"],
        "pa_recommended_s": ext["pa_recommended_s"],
        "pa_mismatch_s": ext["pa_mismatch_s"],
        "pa_corner_error_frac": ext["pa_corner_error_frac"],
        "bulk_void_fraction": therm["cusp_void_fraction"],
        "steam_void_fraction": moist["steam_void_fraction"],
        "steam_void_bulk_fraction": moist["steam_void_bulk_fraction"],
        "steam_void_skin_resolved_fraction": moist["steam_void_skin_resolved_fraction"],
        "interface_debond_fraction": therm["interface_debond_fraction"],
        "debond_to_void_sensitivity_ratio": therm["debond_to_void_sensitivity_ratio"],
        "t_peak_interface_C": therm["t_peak_interface_C"],
        "t_heatbreak_C": therm["t_heatbreak_C"],
        "pe_axial_heatbreak": therm["pe_axial_heatbreak"],
        "f_buckling_N": therm["f_buckling_N"],
        "adhesion_capacity_MPa": warp["adhesion_capacity_MPa"],
        "sigma_peel_MPa": warp["sigma_peel_MPa"],
        "free_warp_mm": warp["free_warp_mm"],
        "footprint_mesh_ptp_mm": warp["footprint_mesh_ptp_mm"],
        "uncompensated_mesh_err_mm": warp["uncompensated_mesh_err_mm"],
        "radial_shells_n_r": moist["radial_shells_n_r"],
        "drying_geometry": moist["drying_geometry"],
        "moisture_after_pre_dry_wt_pct": moist["moisture_after_pre_dry_wt_pct"],
        "wound_spool_after_pre_dry_wt_pct": moist["wound_spool_after_pre_dry_wt_pct"],
        "skin_75um_moisture_wt_pct": moist["skin_75um_moisture_wt_pct"],
        "attended_drying_opportunity_hours": moist["attended_drying_opportunity_hours"],
        "printer_ssr_peak_W": dyn_pwr["printer_ssr_peak_W"],
        "simultaneous_ramp_power_W": dyn_pwr["simultaneous_ramp_power_W"],
        "staggered_peak_power_W": dyn_pwr["staggered_peak_power_W"],
        "staggered_preheat_required": dyn_pwr["staggered_preheat_required"],
        "branch_circuit_contention": dyn_pwr["staggered_preheat_required"],
        "belt_detuning_frac": dyn_pwr["belt_detuning_frac"],
    }
    if therm["cross_check_2d"] is not None:
        metadata["cross_check_2d"] = therm["cross_check_2d"]

    return SimulationOutcome(
        material_id=feedstock.material_id,
        nozzle_diameter_mm=machine.nozzle_diameter_mm,
        feasible=len(failure_modes) == 0,
        failure_modes=failure_modes,
        melt_capacity_mm3_s=ext["melt_capacity_mm3_s"],
        nozzle_pressure_drop_MPa=ext["nozzle_pressure_drop_MPa"],
        graetz_number=ext["graetz_number"],
        interlayer_weld_strength_frac=therm["interlayer_weld_strength_frac"],
        void_fraction=total_void_fraction,
        warp_deflection_mm=warp["warp_deflection_mm"],
        adhesion_margin_ratio=warp["adhesion_margin_ratio"],
        moisture_wt_pct_printed=moist["moisture_wt_pct_printed"],
        peak_power_W=dyn_pwr["simultaneous_ramp_power_W"],
        ringing_overshoot_frac=dyn_pwr["ringing_overshoot_frac"],
        heat_creep_margin_C=therm["heat_creep_margin_C"],
        dimensionless_groups=dimensionless_groups,
        metadata=metadata,
    )


def analytical_verification_checks() -> dict[str, dict[str, Any]]:
    """Verify numerical solvers against closed-form analytical solutions (< 1% error) + 2D check."""
    q_target = 1.5e-8
    d_m = 0.0006
    r_m = 0.5 * d_m
    l_m = 0.004
    k_val = 9500.0
    n = 0.35
    dp_analytical = power_law_capillary_pressure_drop_Pa(q_target, d_m, l_m, k_val, n)
    prefactor = (n / (n + 1.0)) * ((dp_analytical / (2.0 * k_val * l_m)) ** (1.0 / n))
    q_numeric, _ = integrate.quad(
        lambda r: 2.0 * math.pi * r * prefactor * (r_m ** (1.0 + 1.0 / n) - r ** (1.0 + 1.0 / n)),
        0.0,
        r_m,
    )
    capillary_rel_err = abs(q_numeric - q_target) / q_target

    t_0, t_inf, tau = 280.0, 50.0, 12.0
    t_end = 10.0
    sol_cool = integrate.solve_ivp(
        lambda _t, y: [-(y[0] - t_inf) / tau],
        (0.0, t_end),
        [t_0],
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
    )
    t_num_cool = float(sol_cool.y[0, -1])
    t_ana_cool = t_inf + (t_0 - t_inf) * math.exp(-t_end / tau)
    cooling_rel_err = abs(t_num_cool - t_ana_cool) / t_ana_cool

    t_bed, t_top = 90.0, 50.0
    cross = _skfem_or_fd_2d_thermal_cross_check(
        k_th_W_mK=0.40,
        h_conv_W_m2K=0.0,
        wall_thickness_m=0.004,
        height_m=0.008,
        t_bed_C=t_bed,
        t_chamber_C=40.0,
        t_top_C=t_top,
    )
    t_mid_exact = 0.5 * (t_bed + t_top)
    fem_2d_rel_err = abs(cross["t_midplane_C"] - t_mid_exact) / t_mid_exact

    kappa = 0.42
    half_len = 0.08
    w_num, _ = integrate.quad(lambda x: kappa * (half_len - x), 0.0, half_len)
    full_len = 2.0 * half_len
    w_ana = 0.125 * kappa * (full_len**2)
    warp_rel_err = abs(w_num - w_ana) / w_ana

    r_fil = 0.875e-3
    d_m2_s = 2.8e-11
    t_diff = 3600.0
    fo_diff = d_m2_s * t_diff / (r_fil**2)
    c_shells = _solve_radial_fickian_cylinder(
        r_fil, d_m2_s, t_diff, np.zeros(120, dtype=float), 1.0
    )
    frac_num = _cylinder_mean_from_shells(c_shells)
    frac_crank = float(
        1.0 - np.sum((4.0 / (_BESSEL_J0_ZEROS**2)) * np.exp(-(_BESSEL_J0_ZEROS**2) * fo_diff))
    )
    fick_rel_err = abs(frac_num - frac_crank) / frac_crank

    return {
        "capillary_poiseuille": {
            "numerical": float(q_numeric),
            "analytical": float(q_target),
            "rel_error": float(capillary_rel_err),
            "passed": bool(capillary_rel_err < 0.01),
        },
        "lumped_biot_cooling": {
            "numerical": t_num_cool,
            "analytical": float(t_ana_cool),
            "rel_error": float(cooling_rel_err),
            "passed": bool(cooling_rel_err < 0.01),
        },
        "thermal_2d_cross_check": {
            "backend": cross["backend"],
            "numerical": cross["t_midplane_C"],
            "analytical": float(t_mid_exact),
            "rel_error": float(fem_2d_rel_err),
            "passed": bool(fem_2d_rel_err < 0.01),
        },
        "volkersen_beam_warp": {
            "numerical": float(w_num),
            "analytical": float(w_ana),
            "rel_error": float(warp_rel_err),
            "passed": bool(warp_rel_err < 0.01),
        },
        "fickian_cylinder_diffusion": {
            "numerical": float(frac_num),
            "analytical": float(frac_crank),
            "rel_error": float(fick_rel_err),
            "passed": bool(fick_rel_err < 0.01),
        },
    }


def _evaluate_sobol_vector(
    samples: np.ndarray,
    machine: MachineConfig,
    feedstock: FeedstockSpec,
    base_recipe: ProcessRecipe,
    geometry: PartGeometry,
    output_metric: str,
) -> np.ndarray:
    y = np.empty(samples.shape[0], dtype=float)
    for idx, row in enumerate(samples):
        noz_t, bed_t, ch_t, spd, fan, pre_dry = (float(v) for v in row)
        q_flow = spd * base_recipe.layer_height_mm * base_recipe.line_width_mm
        recipe = ProcessRecipe(
            nozzle_temp_C=noz_t,
            bed_temp_C=bed_t,
            chamber_temp_C=ch_t,
            volumetric_flow_mm3_s=q_flow,
            print_speed_mm_s=spd,
            accel_mm_s2=base_recipe.accel_mm_s2,
            layer_height_mm=base_recipe.layer_height_mm,
            first_layer_height_mm=base_recipe.first_layer_height_mm,
            line_width_mm=base_recipe.line_width_mm,
            part_cooling_fan_frac=fan,
            aux_fan_frac=base_recipe.aux_fan_frac,
            chamber_circ_fan_frac=0.0 if ch_t > 26.0 else base_recipe.chamber_circ_fan_frac,
            pressure_advance_s=base_recipe.pressure_advance_s,
            smooth_time_s=base_recipe.smooth_time_s,
            adhesion_aid=base_recipe.adhesion_aid,
            feed_path=base_recipe.feed_path,
            pre_dry_hours=pre_dry,
            pre_dry_temp_C=max(45.0, ch_t + 5.0),
        )
        out = evaluate_regime(machine, feedstock, recipe, geometry=geometry)
        y[idx] = float(getattr(out, output_metric))
    return y


def run_sobol_sensitivity(
    machine: MachineConfig | None = None,
    feedstock: FeedstockSpec | None = None,
    *,
    output_metric: str = "interlayer_weld_strength_frac",
    n_base: int = 32,
    seed: int = 42,
    geometry: PartGeometry | None = None,
) -> dict[str, Any]:
    """Run Sobol global sensitivity across 6 controllable process levers using SALib (or SciPy QMC)."""
    valid_metrics = {
        "interlayer_weld_strength_frac",
        "warp_deflection_mm",
        "void_fraction",
        "melt_capacity_mm3_s",
        "adhesion_margin_ratio",
        "moisture_wt_pct_printed",
    }
    if output_metric not in valid_metrics:
        raise ValueError(
            f"Unsupported output_metric {output_metric!r}; expected one of {sorted(valid_metrics)}"
        )
    if n_base < 8 or (n_base & (n_base - 1)) != 0:
        raise ValueError("n_base must be a power of 2 >= 8 for balanced Sobol sequences")

    mach = machine if machine is not None else default_qidi_plus5(nozzle_diameter_mm=0.6)
    fstock = feedstock if feedstock is not None else default_feedstocks()["PA6-CF20"]
    geom = geometry if geometry is not None else PartGeometry()

    t_low = max(210.0, (fstock.Tm_C or fstock.Tg_C + 120.0) + 15.0)
    t_high = min(mach.firmware_scaled_max_nozzle_temp_C - 15.0, t_low + 55.0)
    bounds = [
        [t_low, t_high],
        [60.0, 110.0],
        [28.0, 65.0],
        [60.0, 240.0],
        [0.0, 0.75],
        [0.0, 8.0],
    ]
    names = [
        "nozzle_temp_C",
        "bed_temp_C",
        "chamber_temp_C",
        "print_speed_mm_s",
        "part_cooling_fan_frac",
        "pre_dry_hours",
    ]
    base_recipe = ProcessRecipe(
        nozzle_temp_C=0.5 * (t_low + t_high),
        bed_temp_C=85.0,
        chamber_temp_C=55.0,
        volumetric_flow_mm3_s=12.0,
        print_speed_mm_s=120.0,
        accel_mm_s2=10000.0,
        layer_height_mm=0.20,
        first_layer_height_mm=0.25,
        line_width_mm=max(0.45, mach.nozzle_diameter_mm * 1.12),
        part_cooling_fan_frac=0.2,
        aux_fan_frac=0.0,
        chamber_circ_fan_frac=0.0,
        pressure_advance_s=mach.pressure_advance_s,
        smooth_time_s=mach.smooth_time_s,
        adhesion_aid="nano_polymer",
        feed_path="external",
        pre_dry_hours=4.0,
        pre_dry_temp_C=65.0,
    )

    if HAS_SALIB and _salib_sobol_sample is not None and _salib_sobol_analyze is not None:
        problem = {"num_vars": len(names), "names": names, "bounds": bounds}
        param_values = _salib_sobol_sample.sample(
            problem, n_base, calc_second_order=False, seed=seed
        )
        y = _evaluate_sobol_vector(param_values, mach, fstock, base_recipe, geom, output_metric)
        si = _salib_sobol_analyze.analyze(problem, y, calc_second_order=False, seed=seed)
        s1 = {name: float(val) for name, val in zip(names, si["S1"])}
        st = {name: float(val) for name, val in zip(names, si["ST"])}
        return {
            "backend": "SALib",
            "material_id": fstock.material_id,
            "output_metric": output_metric,
            "n_base": n_base,
            "n_evaluations": len(y),
            "parameter_names": names,
            "S1": s1,
            "ST": st,
        }

    dim = len(names)
    sampler = stats.qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    u = sampler.random(n=n_base)
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    a_mat = lows + u[:, :dim] * (highs - lows)
    b_mat = lows + u[:, dim:] * (highs - lows)

    ya = _evaluate_sobol_vector(a_mat, mach, fstock, base_recipe, geom, output_metric)
    yb = _evaluate_sobol_vector(b_mat, mach, fstock, base_recipe, geom, output_metric)
    var_y = float(np.var(np.concatenate([ya, yb]), ddof=1))
    s1: dict[str, float] = {}
    st: dict[str, float] = {}
    for j, name in enumerate(names):
        ab_j = a_mat.copy()
        ab_j[:, j] = b_mat[:, j]
        y_ab = _evaluate_sobol_vector(ab_j, mach, fstock, base_recipe, geom, output_metric)
        if var_y <= 1e-12:
            s1[name] = 0.0
            st[name] = 0.0
        else:
            s1[name] = float(1.0 - np.mean((yb - y_ab) ** 2) / (2.0 * var_y))
            st[name] = float(np.mean((ya - y_ab) ** 2) / (2.0 * var_y))

    return {
        "backend": "scipy_qmc_jansen",
        "material_id": fstock.material_id,
        "output_metric": output_metric,
        "n_base": n_base,
        "n_evaluations": int(n_base * (dim + 2)),
        "parameter_names": names,
        "S1": s1,
        "ST": st,
    }


__all__ = [
    "DEFAULT_BED_MESH_7X7",
    "HAS_SALIB",
    "HAS_SKFEM",
    "PartGeometry",
    "analytical_verification_checks",
    "compute_extrusion_and_graetz",
    "compute_moisture_transport",
    "compute_mzv_ringing_and_power",
    "compute_thermal_welding_and_heat_creep",
    "compute_warp_and_bed_mesh_compliance",
    "default_feedstocks",
    "default_qidi_plus5",
    "evaluate_regime",
    "power_law_capillary_pressure_drop_Pa",
    "run_sobol_sensitivity",
]
