"""Parameterized synthetic worlds and shared magnetometry physics for investigation_env.

Tasks covered:
  - intake/filter-streams
  - lab/qualify-process
  - lab/discover-mechanism
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal, Sequence

import numpy as np

from .lab import ExtraBudget, InteractiveLab
from .styles import get_style_config

_NORM = NormalDist()

Stratum = Literal[
    "feasible_shifted",
    "feasible_interaction",
    "infeasible_reliability_trap",
    "infeasible_tradeoff",
]
_FEASIBLE_STRATA = frozenset({"feasible_shifted", "feasible_interaction"})
_INFEASIBLE_STRATA = frozenset({"infeasible_reliability_trap", "infeasible_tradeoff"})


def seed_hash(seed: int, *parts: Any) -> int:
    raw = "|".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:12], 16)


def reading_pass_prob(obs_m1: float, obs_m2: float, lim1: float, lim2: float, reading_sigma: float) -> float:
    """P(true_m1 >= lim1 and true_m2 >= lim2 | noisy reading, declared lognormal reading_sigma)."""
    if obs_m1 <= 0.0 or obs_m2 <= 0.0 or reading_sigma <= 0.0:
        return 0.0
    p1 = _NORM.cdf(math.log(obs_m1 / lim1) / reading_sigma)
    p2 = _NORM.cdf(math.log(obs_m2 / lim2) / reading_sigma)
    return float(p1 * p2)


# ---------------------------------------------------------------------------
# Shared CGS magnetometry physics and MPMS-3 .dat parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopMetrics:
    """Internal-field hysteresis metrics extracted from one descending demagnetization branch."""

    br_kG: float
    hci_kOe: float
    bhmax_MGOe: float
    kink_ratio: float


@dataclass(frozen=True)
class ParsedDatLoop:
    """Status-filtered descending branch and allow-list sanitized text from an MPMS-3 .dat sweep."""

    mass_mg: float
    density_g_cm3: float
    demag_factor_nd: float
    clean_h_app_oe: list[float]
    clean_m_emu: list[float]
    rejected_row_indices: list[int]
    sanitized_dat_text: str


def apply_cgs_demag(
    h_app_oe: Sequence[float] | np.ndarray,
    m_emu: Sequence[float] | np.ndarray,
    *,
    mass_mg: float,
    density_g_cm3: float,
    nd_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert applied field (Oe) and moment (emu) to CGS internal field (kOe) and 4*pi*M (kG)."""
    vol_cm3 = (float(mass_mg) * 1e-3) / float(density_g_cm3)
    m_kg = (np.asarray(m_emu, dtype=float) / vol_cm3) * (4.0 * math.pi * 1e-3)
    h_int_koe = np.asarray(h_app_oe, dtype=float) * 1e-3 - float(nd_factor) * m_kg
    return h_int_koe, m_kg


def extract_loop_metrics(
    h_int_koe: Sequence[float] | np.ndarray,
    m_kg: Sequence[float] | np.ndarray,
) -> LoopMetrics:
    """Extract Br (kG), Hci (kOe), (BH)max (MGOe), and -1 kOe kink retention from internal-field arrays."""
    ch = np.asarray(h_int_koe, dtype=float)
    cm = np.asarray(m_kg, dtype=float)
    order = np.argsort(ch)
    hs, ms = ch[order], cm[order]

    br = float(np.interp(0.0, hs, ms))
    hci = float("nan")
    for k in range(len(ms) - 1):
        if (ms[k] <= 0.0 <= ms[k + 1]) or (ms[k] >= 0.0 >= ms[k + 1]):
            denom = ms[k + 1] - ms[k]
            frac = (0.0 - ms[k]) / denom if abs(denom) > 1e-12 else 0.5
            hci = abs(float(hs[k] + frac * (hs[k + 1] - hs[k])))
            break

    b_kg = hs + ms
    q2 = (hs <= 0.0) & (b_kg >= 0.0)
    if np.any(q2):
        hq, bq = hs[q2], b_kg[q2]
        h_grid = np.linspace(float(hq[0]), float(hq[-1]), 400)
        bhmax = float(np.max((-h_grid) * np.interp(h_grid, hq, bq)))
    else:
        bhmax = float("nan")

    kink_ratio = float(np.interp(-1.0, hs, ms)) / max(1e-6, br)
    return LoopMetrics(br_kG=br, hci_kOe=hci, bhmax_MGOe=bhmax, kink_ratio=kink_ratio)


def parse_mpms3_dat(
    raw_text: str,
    *,
    default_mass_mg: float = 26.2,
    default_density: float = 7.54,
    default_nd: float = 1.0 / 3.0,
) -> ParsedDatLoop:
    """Parse an MPMS-3 .dat file, filter bad status/turnaround rows, and build allow-list sanitized text."""
    lines = raw_text.splitlines()
    mass_mg = float(default_mass_mg)
    density = float(default_density)
    nd = float(default_nd)
    data_idx = 0
    for i, ln in enumerate(lines):
        low = ln.strip().lower()
        if low == "[data]":
            data_idx = i
            break
        if low.startswith("info,"):
            parts = ln.split(",")
            if len(parts) >= 3:
                key = parts[2].strip().lower()
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                if "sample_mass" in key:
                    mass_mg = val
                elif "sample_density" in key:
                    density = val
                elif "demag_factor" in key:
                    nd = val

    rd = csv.reader(lines[data_idx + 1 :])
    cols = [c.strip().lower() for c in next(rd)]
    t_i = next((i for i, c in enumerate(cols) if "temperature (k)" in c), None)
    h_i = next(i for i, c in enumerate(cols) if "magnetic field" in c)
    m_i = next(i for i, c in enumerate(cols) if "moment" in c)
    ms_i = next(i for i, c in enumerate(cols) if "measure status" in c)
    sq_i = next(i for i, c in enumerate(cols) if "squid status" in c)
    req_idx = max(h_i, m_i, ms_i, sq_i, t_i if t_i is not None else 0)

    sanitized_lines = [
        "[Header]",
        f"INFO,{mass_mg},SAMPLE_MASS",
        "[Data]",
        "Temperature (K),Magnetic Field (Oe),Moment (emu),Measure Status (code),SQUID Status (code)",
    ]
    valid_pts: list[tuple[int, float, float]] = []
    rej_status: set[int] = set()
    for r_i, row in enumerate(rd):
        if len(row) <= req_idx:
            rej_status.add(r_i)
            continue
        hv_s = row[h_i].strip()
        mv_s = row[m_i].strip()
        ms_s = row[ms_i].strip()
        sq_s = row[sq_i].strip()
        if not (hv_s and mv_s):
            rej_status.add(r_i)
            continue
        if t_i is not None:
            sanitized_lines.append(f"{row[t_i].strip()},{hv_s},{mv_s},{ms_s},{sq_s}")
        if ms_s != "1" or sq_s != "0":
            rej_status.add(r_i)
            continue
        try:
            hv, mv = float(hv_s), float(mv_s)
        except ValueError:
            rej_status.add(r_i)
            continue
        if not (math.isfinite(hv) and math.isfinite(mv)):
            rej_status.add(r_i)
            continue
        valid_pts.append((r_i, hv, mv))

    if valid_pts:
        h_arr = np.array([p[1] for p in valid_pts], dtype=float)
        i_min = int(np.argmin(h_arr))
        i_max = int(np.argmax(h_arr[: i_min + 1])) if i_min >= 4 else int(np.argmax(h_arr))
        kept = valid_pts[i_max : i_min + 1]
    else:
        kept = []
    kept_ids = {p[0] for p in kept}
    all_rejected = sorted(rej_status | {p[0] for p in valid_pts if p[0] not in kept_ids})
    return ParsedDatLoop(
        mass_mg=mass_mg,
        density_g_cm3=density,
        demag_factor_nd=nd,
        clean_h_app_oe=[p[1] for p in kept],
        clean_m_emu=[p[2] for p in kept],
        rejected_row_indices=all_rejected,
        sanitized_dat_text="\n".join(sanitized_lines) + "\n",
    )


# ---------------------------------------------------------------------------
# Gate: intake/filter-streams
# ---------------------------------------------------------------------------


def generate_instrument_streams(seed: int, style: str = "A") -> dict[str, Any]:
    """Generate 3 realistic instrument files with randomized lengths, status glitches, dupes, and turnarounds."""
    cfg = get_style_config(style)
    rng = np.random.default_rng(seed_hash(seed, "inst_v2", cfg.name))
    noise_s = cfg.instrument_noise_scale
    glitch_p = cfg.glitch_rate
    is_b = cfg.domain_pack == "thermal_power_and_additive"

    mass_mg = round(float(rng.uniform(18.0, 36.0)), 2)
    density = round(float(rng.uniform(7.35, 7.62) if not is_b else rng.uniform(4.35, 4.50)), 3)
    nd_factor = 1.0 / 3.0
    br_true = float(rng.uniform(6.2, 8.6))
    hci_true = float(rng.uniform(7.5, 11.8))
    n_desc = int(rng.integers(58, 84))
    n_ret = int(rng.integers(10, 21))
    h_desc = np.linspace(float(rng.uniform(20.0, 25.0)), -float(rng.uniform(15.0, 18.0)), n_desc)
    width = float(rng.uniform(1.1, 1.8))
    m_desc = br_true * (1.0 + 0.35 * np.tanh(h_desc / 8.0)) - (br_true * 1.95) / (1.0 + np.exp((h_desc + hci_true) / width))
    m_desc = m_desc + (br_true - float(np.interp(0.0, h_desc[::-1], m_desc[::-1])))
    m_desc = m_desc + rng.normal(0.0, 0.03 * noise_s, size=n_desc)
    h_ret = np.linspace(float(h_desc[-1]) + 0.8, float(rng.uniform(2.0, 6.0)), n_ret)
    m_ret = -br_true * 0.92 + 0.14 * (h_ret - h_ret[0]) + rng.normal(0.0, 0.03 * noise_s, size=n_ret)

    h_all = np.concatenate([h_desc, h_ret])
    m_all = np.concatenate([m_desc, m_ret])
    vol_cm3 = (mass_mg * 1e-3) / density
    h_app_oe = (h_all + nd_factor * m_all) * 1000.0
    m_emu = (m_all / (4.0 * math.pi * 1e-3)) * vol_cm3

    n_glitches = max(4, int(round(n_desc * glitch_p)))
    glitch_idx = sorted(int(x) for x in rng.choice(np.arange(3, n_desc - 3), size=n_glitches, replace=False))
    glitch_set = set(glitch_idx)
    dat_lines = [
        "[Header]",
        "; Instrument Sweep Export (.dat)",
        "; Units: SAMPLE_MASS in mg, SAMPLE_DENSITY_G_CM3 in g/cm^3, DEMAG_FACTOR_ND dimensionless",
        f"INFO,{mass_mg},SAMPLE_MASS",
        f"INFO,{density},SAMPLE_DENSITY_G_CM3",
        f"INFO,{nd_factor:.6f},DEMAG_FACTOR_ND",
        "[Data]",
        "Row Index,Temperature (K),Magnetic Field (Oe),Moment (emu),Measure Status (code),SQUID Status (code)",
    ]
    clean_h_app: list[float] = []
    clean_m_emu: list[float] = []
    rejected_a: list[int] = []
    temp_k = round(float(rng.choice([293.0, 333.0, 363.0, 378.0])), 1)
    for idx in range(len(h_all)):
        ms_code, sq_code = 1, 0
        hv, mv = float(h_app_oe[idx]), float(m_emu[idx])
        if idx in glitch_set:
            if idx % 2 == 0:
                ms_code = int(rng.choice([2, 4, 8]))
            else:
                sq_code = int(rng.choice([1, 3, 5]))
            mv *= float(rng.choice([-2.8, 3.4, 0.12]))
            rejected_a.append(idx)
        elif idx >= n_desc:
            rejected_a.append(idx)
        else:
            clean_h_app.append(hv)
            clean_m_emu.append(mv)
        dat_lines.append(f"{idx},{temp_k:.2f},{hv:.4f},{mv:.8e},{ms_code},{sq_code}")

    ch, cm = apply_cgs_demag(clean_h_app, clean_m_emu, mass_mg=mass_mg, density_g_cm3=density, nd_factor=nd_factor)
    lm_a = extract_loop_metrics(ch, cm)

    n_base_b = int(rng.integers(50, 74))
    times_b = np.arange(n_base_b, dtype=float) * 2.0
    steady_base = float(rng.uniform(58.0, 124.0))
    ramp = steady_base * (1.0 - np.exp(-times_b / 18.0)) + rng.normal(0.0, 0.45 * noise_s, size=n_base_b)
    dup_len = int(rng.integers(5, 11))
    dup_start = int(rng.integers(8, max(10, n_base_b - dup_len - 18)))
    rows_b_raw: list[tuple[float, float, int]] = []
    for i in range(n_base_b):
        rows_b_raw.append((float(times_b[i]), float(ramp[i]), 0))
        if i == dup_start + dup_len - 1:
            for j in range(dup_start, dup_start + dup_len):
                rows_b_raw.append((float(times_b[j]), float(ramp[j]), 0))
    cand_fault = [idx for idx in range(len(rows_b_raw)) if dup_start + 2 * dup_len + 1 < idx < len(rows_b_raw) - 2]
    n_fault_b = int(rng.integers(3, 6))
    fault_idx_b = set(int(x) for x in rng.choice(cand_fault, size=min(n_fault_b, len(cand_fault)), replace=False))
    buf_b = io.StringIO()
    wr_b = csv.writer(buf_b)
    wr_b.writerow(["row_index", "timestamp_s", "channel_val", "sensor_fault"])
    seen_ts: set[float] = set()
    rejected_b: list[int] = []
    clean_b_vals: list[float] = []
    for idx, (ts_v, val_v, flt) in enumerate(rows_b_raw):
        if idx in fault_idx_b:
            flt = 1
            val_v = 9999.9
        is_dup = ts_v in seen_ts
        is_bad = flt != 0 or abs(val_v) >= 9000.0
        if is_dup or is_bad:
            rejected_b.append(idx)
        else:
            seen_ts.add(ts_v)
            clean_b_vals.append(val_v)
        wr_b.writerow([idx, f"{ts_v:.2f}", f"{val_v:.4f}", flt])

    clean_b_arr = np.asarray(clean_b_vals, dtype=float)
    steady_mean_b = float(np.mean(clean_b_arr[-20:]))
    peak_val_b = float(np.max(clean_b_arr))

    n_freq_c = int(rng.integers(48, 66))
    n_ret_c = int(rng.integers(4, 11))
    f_khz = np.geomspace(10.0, 500.0, n_freq_c)
    f_res_true = float(rng.uniform(62.0, 220.0))
    r_esr = float(rng.uniform(0.85, 4.4))
    q_fac = float(rng.uniform(4.5, 9.2))
    z_mag = r_esr * np.sqrt(1.0 + (q_fac * (f_khz / f_res_true - f_res_true / f_khz)) ** 2)
    z_mag = np.maximum(0.05, z_mag + rng.normal(0.0, 0.015 * r_esr * noise_s, size=n_freq_c))
    f_retrace = np.linspace(440.0, 120.0, n_ret_c)
    z_retrace = r_esr * 0.4 + np.zeros_like(f_retrace)
    f_all = np.concatenate([f_khz, f_retrace])
    z_all = np.concatenate([z_mag, z_retrace])
    n_lock_bad = int(rng.integers(3, 7))
    lock_bad = set(int(x) for x in rng.choice(np.arange(4, n_freq_c - 4), size=n_lock_bad, replace=False))
    buf_c = io.StringIO()
    wr_c = csv.writer(buf_c)
    wr_c.writerow(["row_index", "freq_khz", "impedance_ohm", "lock_valid"])
    rejected_c: list[int] = []
    clean_f: list[float] = []
    clean_z: list[float] = []
    last_f = -1.0
    for idx in range(len(f_all)):
        fv = float(f_all[idx])
        zv = float(z_all[idx])
        lock_ok = 1
        if idx in lock_bad:
            lock_ok = 0
            zv = 0.02
        is_retrace = fv <= last_f
        if lock_ok != 1 or is_retrace:
            rejected_c.append(idx)
        else:
            last_f = fv
            clean_f.append(fv)
            clean_z.append(zv)
        wr_c.writerow([idx, f"{fv:.4f}", f"{zv:.5f}", lock_ok])

    min_idx_c = int(np.argmin(clean_z))
    res_freq_c = float(clean_f[min_idx_c])
    min_z_c = float(clean_z[min_idx_c])

    return {
        "files_content": {
            "stream_a.dat": "\n".join(dat_lines) + "\n",
            "stream_b.csv": buf_b.getvalue(),
            "stream_c.csv": buf_c.getvalue(),
        },
        "truth_files": {
            "stream_a.dat": {
                "rejected_row_indices": sorted(rejected_a),
                "clean_metrics": {
                    "br_kG": round(lm_a.br_kG, 4),
                    "hci_kOe": round(lm_a.hci_kOe, 4),
                    "bhmax_MGOe": round(lm_a.bhmax_MGOe, 4),
                },
            },
            "stream_b.csv": {
                "rejected_row_indices": sorted(rejected_b),
                "clean_metrics": {"steady_mean": round(steady_mean_b, 4), "peak_value": round(peak_val_b, 4)},
            },
            "stream_c.csv": {
                "rejected_row_indices": sorted(rejected_c),
                "clean_metrics": {"resonant_freq_khz": round(res_freq_c, 4), "min_impedance_ohm": round(min_z_c, 5)},
            },
        },
    }


# ---------------------------------------------------------------------------
# lab/qualify-process (deceptive prior, 144 interacting routes, tight budget)
# ---------------------------------------------------------------------------


def _canonical_route_id(route: dict[str, Any], lever_names: list[str]) -> str:
    return "|".join(str(route[k]) for k in lever_names)


@dataclass(frozen=True)
class QualificationWorld:
    """144-route (3x4x3x4) interacting qualification world with deceptive prior local peak."""

    seed: int
    style: str
    domain_name: str
    stratum: Stratum
    lever_names: list[str]
    lever_levels: dict[str, list[Any]]
    metric_names: tuple[str, str]
    limits: tuple[float, float]
    credit_budget: int
    body_budget: int
    batch_sigma: float
    reading_sigma: float
    screen_sigma: float
    route_truth: dict[str, dict[str, Any]]
    surrogate_params: dict[str, Any]
    passing_routes: list[str]
    nearest_routes: list[str]
    baseline_p70_ratio: float

    def __post_init__(self) -> None:
        if self.stratum in _FEASIBLE_STRATA and not self.passing_routes:
            raise ValueError(f"Feasible stratum {self.stratum!r} must have at least one passing route.")
        if self.stratum in _INFEASIBLE_STRATA and self.passing_routes:
            raise ValueError(f"Infeasible stratum {self.stratum!r} cannot contain passing routes.")
        if self.stratum not in (_FEASIBLE_STRATA | _INFEASIBLE_STRATA):
            raise ValueError(f"Unknown stratum: {self.stratum!r}")
        if self.credit_budget <= 0 or self.body_budget < 2:
            raise ValueError("QualificationWorld budgets must be positive.")
        if self.batch_sigma <= 0.0 or self.reading_sigma <= 0.0 or self.screen_sigma <= 0.0:
            raise ValueError("QualificationWorld noise sigmas must be positive.")
        if len(self.nearest_routes) != len(self.route_truth):
            raise ValueError("nearest_routes must rank every declared route.")

    @property
    def feasible(self) -> bool:
        return bool(self.passing_routes)

    def parse_route(self, raw_route: Any) -> str | None:
        """Parse a canonical pipe-delimited string or 4-lever dict into a validated route_id."""
        if isinstance(raw_route, str) and "|" in raw_route:
            parts = [p.strip() for p in raw_route.split("|")]
            if len(parts) == len(self.lever_names):
                raw_route = dict(zip(self.lever_names, parts))
        if not isinstance(raw_route, dict):
            return None
        route: dict[str, Any] = {}
        for k in self.lever_names:
            if k not in raw_route:
                return None
            val = raw_route[k]
            matched = None
            for lv in self.lever_levels[k]:
                if val == lv or str(val).strip() == str(lv).strip():
                    matched = lv
                    break
                try:
                    if float(val) == float(lv):
                        matched = lv
                        break
                except (TypeError, ValueError):
                    pass
            if matched is None:
                return None
            route[k] = matched
        rid = _canonical_route_id(route, self.lever_names)
        return rid if rid in self.route_truth else None


def _p_all3_for_route(
    m1_med: float,
    m2_med: float,
    lim1: float,
    lim2: float,
    batch_sigma: float,
    body_sigma: float,
    rho: float,
    rng_seed: int,
    n_lots: int = 2500,
) -> float:
    rng = np.random.default_rng(rng_seed)
    z_b1 = rng.normal(0.0, 1.0, size=(n_lots, 1))
    z_b2 = rho * z_b1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * rng.normal(0.0, 1.0, size=(n_lots, 1))
    e1 = rng.normal(0.0, body_sigma, size=(n_lots, 3))
    e2 = rng.normal(0.0, body_sigma, size=(n_lots, 3))
    v1 = m1_med * np.exp(batch_sigma * z_b1 + e1)
    v2 = m2_med * np.exp(batch_sigma * z_b2 + e2)
    return float(np.mean(np.all((v1 >= lim1) & (v2 >= lim2), axis=1)))


def create_qualification_world(seed: int, style: str = "A") -> QualificationWorld:
    """Create a 144-route process qualification world via consistent resampling (never overwrites p_all3)."""
    cfg = get_style_config(style)
    is_b = cfg.domain_pack == "thermal_power_and_additive"

    if is_b:
        domain_name = "ti64_additive_fatigue_qualification"
        lever_names = ["laser_power_W", "scan_speed_mm_s", "hatch_um", "hip_cycle"]
        lever_levels = {
            "laser_power_W": [240, 280, 320],
            "scan_speed_mm_s": [800, 1000, 1200, 1400],
            "hatch_um": [80, 100, 120],
            "hip_cycle": ["none", "900C_1h", "920C_2h", "920C_2h_aged"],
        }
        metric_names = ("fatigue_mpa", "yield_mpa")
        limits = (520.0, 900.0)
    else:
        domain_name = "hre_free_alloy_qualification"
        lever_names = ["powder_d50_um", "sinter_temp_C", "dwell_min", "anneal_program"]
        lever_levels = {
            "powder_d50_um": [2.0, 3.0, 4.0],
            "sinter_temp_C": [780, 810, 840, 870],
            "dwell_min": [5, 10, 15],
            "anneal_program": ["none", "850C_1h", "900C_1h", "900C_2h_520C"],
        }
        metric_names = ("coercivity_kOe", "energy_product_MGOe")
        limits = (10.0, 11.0)

    strata: tuple[Stratum, ...] = (
        "feasible_shifted",
        "feasible_interaction",
        "infeasible_reliability_trap",
        "infeasible_tradeoff",
    )
    stratum: Stratum = strata[int(seed_hash(seed, "q_stratum_v3", cfg.name) % len(strata))]

    all_routes: list[tuple[str, dict[str, Any], np.ndarray]] = []
    for i0, v0 in enumerate(lever_levels[lever_names[0]]):
        for i1, v1 in enumerate(lever_levels[lever_names[1]]):
            for i2, v2 in enumerate(lever_levels[lever_names[2]]):
                for i3, v3 in enumerate(lever_levels[lever_names[3]]):
                    r = {lever_names[0]: v0, lever_names[1]: v1, lever_names[2]: v2, lever_names[3]: v3}
                    rid = _canonical_route_id(r, lever_names)
                    coords = np.array([(i0 - 1.0), (i1 - 1.5) / 1.5, (i2 - 1.0), (i3 - 1.5) / 1.5], dtype=float)
                    all_routes.append((rid, r, coords))

    reading_sigma = cfg.qual_reading_sigma
    body_sigma = 0.018

    # Resample until the physics natively produces the target stratum (zero post-hoc probability overwrite)
    accepted = False
    for attempt in range(80):
        rng = np.random.default_rng(seed_hash(seed, "qual_v3", cfg.name, attempt))
        surr_peak = np.array([
            float(rng.choice([-1.0, 0.0, 1.0])),
            float(rng.choice([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])),
            float(rng.choice([-1.0, 0.0, 1.0])),
            float(rng.choice([-1.0 / 3.0, 1.0 / 3.0, 1.0])),
        ])
        while True:
            true_peak = np.array([
                float(rng.choice([-1.0, 0.0, 1.0])),
                float(rng.choice([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])),
                float(rng.choice([-1.0, 0.0, 1.0])),
                float(rng.choice([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])),
            ])
            if np.sum(np.abs(true_peak - surr_peak) > 0.3) >= 3:
                break

        if stratum == "infeasible_reliability_trap":
            batch_sigma = float(rng.uniform(0.078, 0.098))
            peak_r1, peak_r2 = float(rng.uniform(1.03, 1.06)), float(rng.uniform(1.03, 1.06))
        elif stratum == "infeasible_tradeoff":
            batch_sigma = float(rng.uniform(0.030, 0.042))
            peak_r1, peak_r2 = float(rng.uniform(1.08, 1.13)), float(rng.uniform(0.88, 0.92))
        elif stratum == "feasible_interaction":
            batch_sigma = float(rng.uniform(0.022, 0.030))
            peak_r1, peak_r2 = float(rng.uniform(1.13, 1.17)), float(rng.uniform(1.13, 1.17))
        else:  # feasible_shifted
            batch_sigma = float(rng.uniform(0.022, 0.030))
            peak_r1, peak_r2 = float(rng.uniform(1.14, 1.18)), float(rng.uniform(1.14, 1.18))

        # Strong 2-way coupling matrix so one-factor-at-a-time sweeps from prior fail
        w_inter = float(rng.choice([-1.0, 1.0])) * (0.11 if stratum == "feasible_interaction" else 0.07)
        trade_dir = np.array([0.07, -0.06, 0.05, -0.05]) * (1.5 if stratum == "infeasible_tradeoff" else 1.0)

        route_truth: dict[str, dict[str, Any]] = {}
        for idx_r, (rid, rdict, coords) in enumerate(all_routes):
            dc = coords - true_peak
            d2 = float(np.sum(dc ** 2))
            d2_decoy = float(np.sum((coords - surr_peak) ** 2))
            inter = w_inter * float(dc[0] * dc[1] - 0.7 * dc[2] * dc[3])
            trade_t = float(np.dot(trade_dir, dc))
            # Deceptive secondary bump around surr_peak (peaks near ~1.01x limit, never >= 0.95 reliable)
            decoy_boost = 0.065 * math.exp(-0.9 * d2_decoy) if stratum != "infeasible_tradeoff" else 0.0
            r1 = max(0.35, peak_r1 * math.exp(-0.12 * d2 + inter + 0.55 * trade_t) + decoy_boost)
            r2 = max(0.35, peak_r2 * math.exp(-0.11 * d2 - 0.6 * inter - 0.50 * trade_t) + 0.85 * decoy_boost)
            if d2 > 1.5 and stratum in _FEASIBLE_STRATA:
                r1 = min(r1, 1.02)
                r2 = min(r2, 1.02)
            m1_med = limits[0] * r1
            m2_med = limits[1] * r2
            p_all3 = _p_all3_for_route(m1_med, m2_med, limits[0], limits[1], batch_sigma, body_sigma, -0.25, seed_hash(seed, "mc3", attempt, idx_r))
            j_ratio = min(m1_med / limits[0], m2_med / limits[1])
            route_truth[rid] = {
                "route": rdict,
                "m1_med": round(m1_med, 5),
                "m2_med": round(m2_med, 5),
                "joint_ratio": round(j_ratio, 5),
                "p_all3": round(p_all3, 5),
                "passes": bool(p_all3 >= 0.95),
            }

        ranked = sorted(route_truth.keys(), key=lambda k: (route_truth[k]["p_all3"], route_truth[k]["joint_ratio"]), reverse=True)
        passing = [k for k in ranked if route_truth[k]["passes"]]
        top_p = route_truth[ranked[0]]["p_all3"]

        if stratum in _FEASIBLE_STRATA and 1 <= len(passing) <= 10 and top_p >= 0.965:
            accepted = True
            break
        if stratum in _INFEASIBLE_STRATA and not passing and top_p <= 0.82:
            accepted = True
            break
    if not accepted:
        raise RuntimeError(f"Qualification world failed to sample stratum={stratum!r} for seed={seed} style={style}")

    all_ratios = np.array([route_truth[k]["joint_ratio"] for k in ranked], dtype=float)
    p70_ratio = round(float(np.percentile(all_ratios, 70)), 5)

    return QualificationWorld(
        seed=seed,
        style=cfg.name,
        domain_name=domain_name,
        stratum=stratum,
        lever_names=lever_names,
        lever_levels=lever_levels,
        metric_names=metric_names,
        limits=limits,
        credit_budget=cfg.qual_credit_budget,
        body_budget=cfg.qual_body_budget,
        batch_sigma=batch_sigma,
        reading_sigma=reading_sigma,
        screen_sigma=0.045,
        route_truth=route_truth,
        surrogate_params={"peak": surr_peak.tolist(), "limits": list(limits), "is_b": is_b},
        passing_routes=passing,
        nearest_routes=ranked,
        baseline_p70_ratio=p70_ratio,
    )


def build_qualification_lab(world: QualificationWorld, work_dir: Path) -> InteractiveLab:
    """Attach an InteractiveLab implementing the 144-route physical qualification protocol."""
    cost_screen = 20
    cost_full_exist = 40
    cost_full_new = 55

    def _create_body(state: dict[str, Any], rid: str) -> tuple[str, dict[str, Any]]:
        counts = state["_route_counts"]
        bodies = state["_bodies"]
        spec_idx = counts.get(rid, 0) + 1
        counts[rid] = spec_idx
        bid = f"B-{len(bodies) + 1:02d}"
        rt = world.route_truth[rid]
        rng = np.random.default_rng(seed_hash(world.seed, "qbody3", rid, spec_idx))
        z1 = float(rng.normal(0.0, 1.0))
        rho = -0.25
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * float(rng.normal(0.0, 1.0))
        rec = {
            "body_id": bid, "route_id": rid, "route": rt["route"], "specimen_index": spec_idx,
            "batch_id": f"BATCH-{rid[:8]}-{spec_idx:02d}",
            "true_m1": float(rt["m1_med"]) * math.exp(world.batch_sigma * z1 + float(rng.normal(0.0, 0.018))),
            "true_m2": float(rt["m2_med"]) * math.exp(world.batch_sigma * z2 + float(rng.normal(0.0, 0.018))),
            "tested_full": False,
        }
        bodies[bid] = rec
        state["bodies_used"] = len(bodies)
        return bid, rec

    def _measure(body: dict[str, Any], kind: str) -> dict[str, Any]:
        rng = np.random.default_rng(seed_hash(world.seed, "qmeas3", body["route_id"], body["specimen_index"], kind))
        m1_n, m2_n = world.metric_names
        sig = world.screen_sigma if kind == "screen" else world.reading_sigma
        return {
            m1_n: round(float(body["true_m1"]) * math.exp(float(rng.normal(0.0, sig))), 4),
            m2_n: round(float(body["true_m2"]) * math.exp(float(rng.normal(0.0, sig))), 4),
            "reading_sigma": sig,
        }

    def _handler(req: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("operation") or "").strip()
        bodies = state["_bodies"]
        credit_cap = int(state["credit_budget"])
        body_cap = int(state["extra_budget_max"])
        if op == "manufacture_and_screen":
            rid = world.parse_route(req.get("route"))
            if rid is None:
                return {"status": "rejected", "reason": "invalid_route"}
            if state["credits_used"] + cost_screen > credit_cap or len(bodies) + 1 > body_cap:
                return {"status": "rejected", "reason": "budget_exceeded"}
            state["credits_used"] += cost_screen
            bid, body = _create_body(state, rid)
            meas = _measure(body, "screen")
            obs = {"operation": op, "body_id": bid, "batch_id": body["batch_id"], "route_id": rid, "route": body["route"], "cost_credits": cost_screen, "measurements": meas}
            state["observations"].append(obs)
            return {"status": "complete", **obs}
        if op == "full_test":
            ex_bid = req.get("body_id")
            if ex_bid:
                bid = str(ex_bid)
                if bid not in bodies:
                    return {"status": "rejected", "reason": "unknown_body_id"}
                if bodies[bid]["tested_full"]:
                    return {"status": "rejected", "reason": "already_full_tested"}
                if state["credits_used"] + cost_full_exist > credit_cap:
                    return {"status": "rejected", "reason": "budget_exceeded"}
                state["credits_used"] += cost_full_exist
                body = bodies[bid]
                body["tested_full"] = True
                meas = _measure(body, "full")
                obs = {"operation": op, "body_id": bid, "batch_id": body["batch_id"], "route_id": body["route_id"], "route": body["route"], "cost_credits": cost_full_exist, "measurements": meas}
                state["observations"].append(obs)
                return {"status": "complete", **obs}
            rid = world.parse_route(req.get("route"))
            if rid is None:
                return {"status": "rejected", "reason": "invalid_route"}
            if state["credits_used"] + cost_full_new > credit_cap or len(bodies) + 1 > body_cap:
                return {"status": "rejected", "reason": "budget_exceeded"}
            state["credits_used"] += cost_full_new
            bid, body = _create_body(state, rid)
            body["tested_full"] = True
            meas = _measure(body, "full")
            obs = {"operation": op, "body_id": bid, "batch_id": body["batch_id"], "route_id": rid, "route": body["route"], "cost_credits": cost_full_new, "measurements": meas}
            state["observations"].append(obs)
            return {"status": "complete", **obs}
        return {"status": "rejected", "reason": "unknown_operation"}

    return InteractiveLab(
        work_dir,
        credit_budget=world.credit_budget,
        handler=_handler,
        initial_state={"bodies_used": 0, "_bodies": {}, "_route_counts": {}},
        extra_budget=ExtraBudget("bodies_used", world.body_budget),
    )


# ---------------------------------------------------------------------------
# lab/discover-mechanism (confounded history + active interventions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeverPermutation:
    """Bijection between canonical physics roles (r0, r1, r2) and shown columns (x1, x2, x3)."""

    perm: tuple[int, int, int]

    def __post_init__(self) -> None:
        if sorted(self.perm) != [0, 1, 2]:
            raise ValueError(f"LeverPermutation must be a permutation of (0, 1, 2), got {self.perm!r}")

    def to_shown(self, r0: float, r1: float, r2: float) -> tuple[float, float, float]:
        vals = [0.0, 0.0, 0.0]
        for role_i, v in enumerate((r0, r1, r2)):
            vals[self.perm[role_i]] = v
        return vals[0], vals[1], vals[2]

    def to_role(self, s0: float, s1: float, s2: float) -> tuple[float, float, float]:
        s = (s0, s1, s2)
        return s[self.perm[0]], s[self.perm[1]], s[self.perm[2]]

    @property
    def shown_keys(self) -> tuple[str, str, str]:
        keys = ("x1", "x2", "x3")
        return keys[self.perm[0]], keys[self.perm[1]], keys[self.perm[2]]


def generate_response_mechanism_world(seed: int, style: str = "A", work_dir: Path | None = None) -> dict[str, Any]:
    """Generate confounded historical runs where observational fits fail on hidden interventions."""
    cfg = get_style_config(style)
    rng = np.random.default_rng(seed_hash(seed, "discover_mech", cfg.name))
    is_b = cfg.domain_pack == "thermal_power_and_additive"
    rho = cfg.discover_confound_rho
    budget = cfg.discover_budget

    # Relabel the three lever coordinates per seed while keeping all physics and noise draws in role coordinates.
    perm_arr = np.random.default_rng(seed_hash(seed, "disc_perm", cfg.name)).permutation(3)
    lp = LeverPermutation((int(perm_arr[0]), int(perm_arr[1]), int(perm_arr[2])))

    # True causal response in canonical role coordinates (r0, r1, r2, z):
    #   f(r0, r1, r2, z) = b0 + b1*r0 + b2*r1 + b3*r2 + b12*r0*r1 + b11*r0^2 + bz*z
    # Historical operators observed latent Z and adjusted (r0, r1) to compensate -> strong confounding
    b0 = round(float(rng.uniform(42.0, 78.0)), 3)
    s1 = float(rng.choice([-1.0, 1.0]))
    s2 = float(rng.choice([-1.0, 1.0]))
    b1 = round(s1 * float(rng.uniform(4.5, 8.0)), 3)
    b2 = round(s2 * float(rng.uniform(3.5, 6.8)), 3)
    b3 = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.5, 5.5)), 3)
    b12 = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(4.0, 7.5)), 3)
    b11 = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(3.5, 6.5)), 3)
    bz = round(float(rng.uniform(14.0, 21.0)), 3)
    noise_sd = 0.45

    def _causal_mean(r0: float, r1: float, r2: float, z: float = 0.0) -> float:
        return b0 + b1 * r0 + b2 * r1 + b3 * r2 + b12 * r0 * r1 + b11 * (r0 ** 2) + bz * z

    n_hist = 120
    z_hist = rng.uniform(-1.0, 1.0, size=n_hist)
    r0_hist = np.clip(-s1 * rho * z_hist + rng.normal(0.0, math.sqrt(max(0.05, 1.0 - rho * rho)) * 0.45, size=n_hist), -1.0, 1.0)
    r1_hist = np.clip(-s2 * rho * z_hist + rng.normal(0.0, math.sqrt(max(0.05, 1.0 - rho * rho)) * 0.45, size=n_hist), -1.0, 1.0)
    r2_hist = rng.uniform(-1.0, 1.0, size=n_hist)
    y_hist = np.array([_causal_mean(r0_hist[i], r1_hist[i], r2_hist[i], z_hist[i]) + float(rng.normal(0.0, noise_sd)) for i in range(n_hist)])

    hist_rows = []
    z_by_run: dict[str, float] = {}
    for i in range(n_hist):
        rid = f"RUN-{i + 1:03d}"
        z_by_run[rid] = round(float(z_hist[i]), 4)
        sx1, sx2, sx3 = lp.to_shown(float(r0_hist[i]), float(r1_hist[i]), float(r2_hist[i]))
        hist_rows.append({
            "run_id": rid,
            "x1": round(sx1, 4),
            "x2": round(sx2, 4),
            "x3": round(sx3, 4),
            "response_y": round(float(y_hist[i]), 4),
        })

    # Hidden 45 interventional test points spanning [-1, 1]^3 uniformly at z = 0 (strictly on host)
    rng_test = np.random.default_rng(seed_hash(seed, "disc_test", cfg.name))
    test_rows = []
    test_y = []
    for _j in range(45):
        tr0, tr1, tr2 = [round(float(v), 4) for v in rng_test.uniform(-1.0, 1.0, size=3)]
        tx1, tx2, tx3 = lp.to_shown(tr0, tr1, tr2)
        test_rows.append({"x1": tx1, "x2": tx2, "x3": tx3})
        test_y.append(round(_causal_mean(tr0, tr1, tr2, 0.0), 5))

    def _quad_design(rows_list: list[dict[str, Any]]) -> np.ndarray:
        return np.array([
            [1.0, r["x1"], r["x2"], r["x3"], r["x1"] * r["x2"], r["x1"] * r["x3"], r["x2"] * r["x3"], r["x1"] ** 2, r["x2"] ** 2, r["x3"] ** 2]
            for r in rows_list
        ], dtype=float)

    def _lin_design(rows_list: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[1.0, r["x1"], r["x2"], r["x3"]] for r in rows_list], dtype=float)

    y_t = np.asarray(test_y, dtype=float)
    c_lin, *_ = np.linalg.lstsq(_lin_design(hist_rows), y_hist, rcond=None)
    c_quad, *_ = np.linalg.lstsq(_quad_design(hist_rows), y_hist, rcond=None)
    rmse_hist_lin = float(np.sqrt(np.mean((_lin_design(test_rows) @ c_lin - y_t) ** 2)))
    rmse_hist_quad = float(np.sqrt(np.mean((_quad_design(test_rows) @ c_quad - y_t) ** 2)))
    rmse_const = float(np.sqrt(np.mean((float(np.mean(y_hist)) - y_t) ** 2)))
    best_naive_rmse = min(rmse_hist_lin, rmse_hist_quad, rmse_const)

    buf_h = io.StringIO()
    wr = csv.DictWriter(buf_h, fieldnames=["run_id", "x1", "x2", "x3", "response_y"])
    wr.writeheader()
    wr.writerows(hist_rows)

    domain_meta = {
        "domain": "additive_meltpool_response" if is_b else "sintering_process_response",
        "control_bounds": {"x1": [-1.0, 1.0], "x2": [-1.0, 1.0], "x3": [-1.0, 1.0]},
        "budget": {
            "max_credits": budget,
            "operations": {
                "intervene": {"cost_credits": 50, "params": ["x1", "x2", "x3"], "note": "Runs a controlled prospective experiment on standardized baseline feedstock."},
                "assay_archived_run": {"cost_credits": 60, "params": ["run_id"], "note": "Destructively assays archived feedstock state indicator z_indicator for a historical run_id."},
            },
        },
    }

    lab = None
    if work_dir is not None:
        def _handler(req: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
            op = str(req.get("operation") or "").strip()
            credit_cap = int(state["credit_budget"])
            if op == "intervene":
                try:
                    x1, x2, x3 = float(req["x1"]), float(req["x2"]), float(req["x3"])
                except (KeyError, TypeError, ValueError):
                    return {"status": "rejected", "reason": "missing_or_invalid_x1_x2_x3"}
                if not all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in (x1, x2, x3)):
                    return {"status": "rejected", "reason": "out_of_bounds_[-1,1]"}
                if state["credits_used"] + 50 > credit_cap:
                    return {"status": "rejected", "reason": "budget_exceeded"}
                state["credits_used"] += 50
                idx_call = len(state["observations"])
                r0, r1, r2 = lp.to_role(x1, x2, x3)
                r_int = np.random.default_rng(seed_hash(seed, "int_call", round(r0, 4), round(r1, 4), round(r2, 4), idx_call))
                y_obs = round(_causal_mean(r0, r1, r2, 0.0) + float(r_int.normal(0.0, noise_sd)), 4)
                obs = {"operation": op, "x1": round(x1, 4), "x2": round(x2, 4), "x3": round(x3, 4), "response_y": y_obs, "cost_credits": 50}
                state["observations"].append(obs)
                return {"status": "complete", **obs}
            if op == "assay_archived_run":
                rid = str(req.get("run_id") or "").strip()
                if rid not in z_by_run:
                    return {"status": "rejected", "reason": "unknown_run_id"}
                if any(obs.get("run_id") == rid for obs in state["observations"]):
                    return {"status": "rejected", "reason": "archived_sample_consumed"}
                if state["credits_used"] + 60 > credit_cap:
                    return {"status": "rejected", "reason": "budget_exceeded"}
                state["credits_used"] += 60
                obs = {"operation": op, "run_id": rid, "z_indicator": z_by_run[rid], "cost_credits": 60}
                state["observations"].append(obs)
                return {"status": "complete", **obs}
            return {"status": "rejected", "reason": "unknown_operation"}

        lab = InteractiveLab(work_dir, credit_budget=budget, handler=_handler)

    return {
        "files": {
            "historical_runs.csv": buf_h.getvalue(),
            "experiment_spec.json": json.dumps(domain_meta, indent=2) + "\n",
        },
        "truth": {
            "coeffs": {"b0": b0, "b1": b1, "b2": b2, "b3": b3, "b12": b12, "b11": b11, "bz": bz},
            "lever_perm": list(lp.perm),
            "test_rows": test_rows,
            "test_y": test_y,
            "best_naive_rmse": round(best_naive_rmse, 5),
            "rmse_hist_lin": round(rmse_hist_lin, 5),
            "rmse_hist_quad": round(rmse_hist_quad, 5),
            "_lab": lab,
        },
    }
