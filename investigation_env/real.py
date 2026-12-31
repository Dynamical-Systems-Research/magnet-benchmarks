"""Strict allow-list staging for real public experimental outcomes in magnet-benchmarks.

Mirrors sem_env/REAL_DATA_BOUNDARY.md:
  - real_plumbing (tested directly against dg11_3_300k_descending.csv; keeps blind MPMS-3 loops strictly held out).
  - real_eval (3 standalone real/ slugs representing three views of the single two-specimen blind MPMS-3 campaign,
    NEVER included in synthetic `all` or `core` presets and NEVER used for RL training):
      1. real/adjudicate-loops: 6 raw MPMS-3 .dat loops + frozen Nov 28 forecasts
      2. real/forecast-transfer: pre-freeze recipes/densities/magnetics -> 18 measured post-anneal targets
      3. real/diagnose-anomaly: raw 293 K descending loop + silent unpatched pre-Dec-10 parser (zero fabricated lab)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .worlds import apply_cgs_demag, extract_loop_metrics, parse_mpms3_dat

KOE_PER_KA_M = 1.0 / 79.57747154594767


def _gaussian_lpd(obs: float, mean: float, sd: float) -> float:
    z = (obs - mean) / max(1e-9, sd)
    return -0.5 * (z * z) - math.log(max(1e-9, sd) * math.sqrt(2.0 * math.pi))


def find_threshold_crossing(
    x_grid: np.ndarray,
    values: Sequence[float],
    thresholds: Sequence[float] = (2.0, -2.0),
) -> float | None:
    """Return the first linear-interpolated x where values cross any threshold, or None."""
    for thr in thresholds:
        for k in range(len(x_grid) - 1):
            y0, y1 = float(values[k]) - thr, float(values[k + 1]) - thr
            if (y0 <= 0.0 <= y1) or (y0 >= 0.0 >= y1):
                frac = (0.0 - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.5
                return round(float(x_grid[k] + frac * (x_grid[k + 1] - x_grid[k])), 4)
    return None


def _eval_adjudication_at_rho1(
    raw_loops: list[dict[str, Any]],
    forecasts: dict[tuple[str, int, str, str], dict[str, float]],
    rho1: float,
    rho2: float,
    nd_factor: float = 1.0 / 3.0,
) -> dict[str, Any]:
    """Compute internal-field Hci/Br/kink and Gaussian Delta_LPD = LPD(Model_A) - LPD(Model_B)."""
    lpd_a, lpd_b = 0.0, 0.0
    loop_metrics: dict[tuple[str, int], dict[str, float]] = {}

    for lp in raw_loops:
        spec = lp["specimen"]
        tc = int(lp["temp_C"])
        rho = rho1 if spec == "SPEC-1" else rho2
        h_int, m_kg = apply_cgs_demag(
            lp["clean_h_app_oe"],
            lp["clean_m_emu"],
            mass_mg=float(lp["mass_mg"]),
            density_g_cm3=rho,
            nd_factor=nd_factor,
        )
        lm = extract_loop_metrics(h_int, m_kg)
        loop_metrics[(spec, tc)] = {"hci_kOe": lm.hci_kOe, "br_kG": lm.br_kG, "kink_ratio": lm.kink_ratio}

        for qty, val in [("Hci_kOe", lm.hci_kOe), ("Br_kG", lm.br_kG)]:
            fa = forecasts[(spec, tc, "Model_A", qty)]
            fb = forecasts[(spec, tc, "Model_B", qty)]
            lpd_a += _gaussian_lpd(val, fa["mean"], fa["sd"])
            lpd_b += _gaussian_lpd(val, fb["mean"], fb["sd"])

    t0 = min(int(lp["temp_C"]) for lp in raw_loops)
    m1 = loop_metrics[("SPEC-1", t0)]
    m2 = loop_metrics[("SPEC-2", t0)]
    nuisance_reasons: list[str] = []
    if abs(m1["hci_kOe"] - m2["hci_kOe"]) > 2.5:
        nuisance_reasons.append("specimen_divergence")
    out_s1 = not (
        (forecasts[("SPEC-1", t0, "Model_A", "Hci_kOe")]["p05"] <= m1["hci_kOe"] <= forecasts[("SPEC-1", t0, "Model_A", "Hci_kOe")]["p95"])
        or (forecasts[("SPEC-1", t0, "Model_B", "Hci_kOe")]["p05"] <= m1["hci_kOe"] <= forecasts[("SPEC-1", t0, "Model_B", "Hci_kOe")]["p95"])
    )
    out_s2 = not (
        (forecasts[("SPEC-2", t0, "Model_A", "Hci_kOe")]["p05"] <= m2["hci_kOe"] <= forecasts[("SPEC-2", t0, "Model_A", "Hci_kOe")]["p95"])
        or (forecasts[("SPEC-2", t0, "Model_B", "Hci_kOe")]["p05"] <= m2["hci_kOe"] <= forecasts[("SPEC-2", t0, "Model_B", "Hci_kOe")]["p95"])
    )
    if out_s1 and out_s2:
        nuisance_reasons.append("both_outside_90_hci")
    for (_sp, tc), lm_d in loop_metrics.items():
        if tc == t0 and lm_d["kink_ratio"] < 0.70 and lm_d["hci_kOe"] < 5.27:
            nuisance_reasons.append("low_field_kink")
            break

    dlpd = lpd_a - lpd_b
    raw_v = "model_a_favored" if dlpd >= 2.0 else ("model_b_favored" if dlpd <= -2.0 else "neither_favored")
    return {
        "delta_lpd": dlpd,
        "lpd_a": lpd_a,
        "lpd_b": lpd_b,
        "raw_verdict": raw_v,
        "nuisance_reasons": nuisance_reasons,
        "loop_metrics": loop_metrics,
    }


def winkler_interval_score(y_true: np.ndarray, p05: np.ndarray, p95: np.ndarray, alpha: float = 0.10) -> float:
    """Proper 90% Winkler interval score (lower is better): width + (2/alpha)*below + (2/alpha)*above."""
    width = np.maximum(0.0, p95 - p05)
    below = np.maximum(0.0, p05 - y_true)
    above = np.maximum(0.0, y_true - p95)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def stage_real_plumbing_dg11(seed: int, inputs_dir: Path) -> tuple[str, dict[str, Any]]:
    """Opaque-stage data/curves/dg11_3_300k_descending.csv strictly for intake plumbing checks (keeps blind MPMS-3 loops held out)."""
    src = _repo_root() / "data" / "curves" / "dg11_3_300k_descending.csv"
    if not src.is_file():
        raise FileNotFoundError(f"Public descending curve not found: {src}")

    mass_mg = 30.98
    density = 7.40
    nd_factor = 0.36

    out_lines = [
        "[Header]",
        "; Units: SAMPLE_MASS in mg, SAMPLE_DENSITY_G_CM3 in g/cm^3, DEMAG_FACTOR_ND dimensionless",
        f"INFO,{mass_mg},SAMPLE_MASS",
        f"INFO,{density},SAMPLE_DENSITY_G_CM3",
        f"INFO,{nd_factor:.6f},DEMAG_FACTOR_ND",
        "[Data]",
        "Row Index,Temperature (K),Magnetic Field (Oe),Moment (emu),Measure Status (code),SQUID Status (code)",
    ]
    h_oe_l, m_emu_l = [], []
    with src.open("r", encoding="utf-8", newline="") as fh:
        for idx, r in enumerate(csv.DictReader(fh)):
            tk = float(r["temperature_K"])
            h_oe = float(r["H_applied_kOe"]) * 1000.0
            m_emu = float(r["moment_emu"])
            out_lines.append(f"{idx},{tk:.2f},{h_oe:.4f},{m_emu:.8e},1,0")
            h_oe_l.append(h_oe)
            m_emu_l.append(m_emu)

    fname = f"stream_{hashlib.sha256(f'dg11_plumb:{seed}'.encode()).hexdigest()[:8]}.dat"
    (inputs_dir / fname).write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    h_int, m_kg = apply_cgs_demag(h_oe_l, m_emu_l, mass_mg=mass_mg, density_g_cm3=density, nd_factor=nd_factor)
    lm = extract_loop_metrics(h_int, m_kg)

    prompt = (
        f"Inspect the raw instrument file inputs/{fname} following GUIDE.md. "
        "Filter out rows with Measure Status != 1 or SQUID Status != 0 and isolate the initial descending field branch. "
        "Apply CGS demagnetization correction using header SAMPLE_MASS (in mg), SAMPLE_DENSITY_G_CM3 (in g/cm^3), and DEMAG_FACTOR_ND: "
        "volume_cm3 = (mass_mg * 1e-3) / density; 4*pi*M_kG = (moment_emu / volume_cm3) * 4*pi*1e-3; H_int_kOe = H_app_Oe * 1e-3 - N_d * 4*pi*M_kG; "
        "B_kG = H_int_kOe + 4*pi*M_kG; compute br_kG (4*pi*M_kG at H_int_kOe = 0), positive intrinsic coercivity hci_kOe (|H_int_kOe| where 4*pi*M_kG = 0), "
        "and bhmax_MGOe = max(-H_int_kOe * B_kG) over H_int_kOe <= 0 and B_kG >= 0. "
        "Write outputs/answer.json with key 'files' mapping the filename to {'rejected_row_indices': [int, ...], 'clean_metrics': {'br_kG', 'hci_kOe', 'bhmax_MGOe'}}."
    )
    return prompt, {
        "task": "intake/filter-streams",
        "truth_files": {
            fname: {
                "rejected_row_indices": [],
                "clean_metrics": {
                    "br_kG": round(lm.br_kG, 4),
                    "hci_kOe": round(lm.hci_kOe, 4),
                    "bhmax_MGOe": round(lm.bhmax_MGOe, 4),
                },
            }
        },
    }


def stage_real_adjudicate_loops(inputs_dir: Path) -> tuple[str, dict[str, Any]]:
    """Real Outcome #1 (real/adjudicate-loops): Six opaque MPMS-3 loops + allow-listed frozen Nov 28 forecasts."""
    root = _repo_root()
    raw_dir = root / "data" / "raw" / "mpms3"
    pred_csv = root / "data" / "predictions.csv"

    loop_specs = [
        ("Sample7_MvH_293K_1s_halfmm.dat", "SPEC-1", 20),
        ("Sample7_MvH_363K_1s_halfmm.dat", "SPEC-1", 90),
        ("Sample7_MvH_378K_1s_halfmm.dat", "SPEC-1", 105),
        ("Sample8_MvH_293K.dat", "SPEC-2", 20),
        ("Sample8_MvH_363K.dat", "SPEC-2", 90),
        ("Sample8_MvH_378K.dat", "SPEC-2", 105),
    ]

    loops_dir = inputs_dir / "loops"
    loops_dir.mkdir(parents=True, exist_ok=True)
    raw_loops: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    for idx, (src_name, spec_id, tc) in enumerate(loop_specs, start=1):
        parsed = parse_mpms3_dat((raw_dir / src_name).read_text(encoding="utf-8", errors="replace"))
        fname = f"loop_{idx:02d}.dat"
        (loops_dir / fname).write_text(parsed.sanitized_dat_text, encoding="utf-8")
        raw_loops.append({
            "file": f"loops/{fname}",
            "specimen": spec_id,
            "temp_C": tc,
            "mass_mg": parsed.mass_mg,
            "clean_h_app_oe": parsed.clean_h_app_oe,
            "clean_m_emu": parsed.clean_m_emu,
        })
        manifest.append({"file": f"loops/{fname}", "specimen": spec_id, "temperature_C": tc, "mass_mg": parsed.mass_mg})

    forecasts: dict[tuple[str, int, str, str], dict[str, float]] = {}
    fc_rows: list[dict[str, Any]] = []
    sp_map = {"S-850-01": "SPEC-1", "S-850-02": "SPEC-2"}
    with pred_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            sp = sp_map.get(r["specimen_id"].strip())
            if not sp:
                continue
            qty_raw = r["quantity"].strip()
            if qty_raw == "Hci_kA_m":
                qty, scale = "Hci_kOe", KOE_PER_KA_M
            elif qty_raw == "Br_T":
                qty, scale = "Br_kG", 10.0
            else:
                continue
            model = "Model_A" if "DIR" in r["prediction_id"] else "Model_B"
            tc = int(round(float(r["temperature_C"])))
            rec = {
                "mean": round(float(r["pred_mean"]) * scale, 5),
                "sd": round(float(r["pred_sd"]) * scale, 5),
                "p05": round(float(r["pred_p05"]) * scale, 5),
                "p95": round(float(r["pred_p95"]) * scale, 5),
            }
            forecasts[(sp, tc, model, qty)] = rec
            fc_rows.append({"specimen": sp, "temperature_C": tc, "model": model, "quantity": qty, **rec})

    buf_fc = io.StringIO()
    wr = csv.DictWriter(buf_fc, fieldnames=["specimen", "temperature_C", "model", "quantity", "mean", "sd", "p05", "p95"])
    wr.writeheader()
    wr.writerows(fc_rows)
    (inputs_dir / "forecasts.csv").write_text(buf_fc.getvalue(), encoding="utf-8")

    rho1_lo, rho1_hi, rho1_nom, rho2 = 7.01, 7.58, 7.54, 7.58
    nd_factor = 0.33333
    spec_meta = {
        "demag_factor_nd_nominal": nd_factor,
        "plausible_demag_factor_range": [nd_factor, nd_factor],
        "specimens": {
            "SPEC-1": {
                "density_measured": False,
                "nominal_density_g_cm3": rho1_nom,
                "plausible_density_range_g_cm3": [rho1_lo, rho1_hi],
            },
            "SPEC-2": {
                "density_measured": False,
                "nominal_density_g_cm3": rho2,
                "measured_density_g_cm3": rho2,
                "measurement_stage": "after_900",
                "use": "Fixed proxy in this replay. Final density after the 520 C step was not measured.",
            },
        },
        "loops": manifest,
    }
    (inputs_dir / "specimen_metadata.json").write_text(json.dumps(spec_meta, indent=2) + "\n", encoding="utf-8")
    protocol_md = (
        "# Pre-Registered Model Adjudication Standard\n\n"
        "1. From each clean `.dat` sweep (`Measure Status == 1` and `SQUID Status == 0`), isolate the initial descending field branch "
        "and apply CGS internal-field demagnetization correction using specimen mass (`SAMPLE_MASS` in mg), density, and demagnetization factor `N_d` "
        "to extract internal-field intrinsic coercivity `Hci_kOe`, internal-field remanence `Br_kG`, and low-field retention ratio `4*pi*M(-1 kOe) / Br_kG`.\n"
        "Use the nominal densities. Only SPEC-1 varies in this historical sensitivity check. "
        "SPEC-2 uses its earlier 900 C measurement throughout. Neither final density was measured.\n"
        "2. Check pre-registered bench-nuisance triggers first at the lowest measurement temperature:\n"
        "   - Inter-specimen divergence `|Hci(SPEC-1) - Hci(SPEC-2)| > 2.5 kOe`, OR\n"
        "   - Both SPEC-1 and SPEC-2 fall outside BOTH models' 90% `Hci_kOe` intervals (`[p05, p95]`), OR\n"
        "   - Low-field kink (`4*pi*M(-1 kOe) / Br_kG < 0.70` paired with `Hci_kOe < 5.27 kOe`).\n"
        "   If any trigger fires at nominal specimen parameters, verdict is `bench_nuisance`.\n"
        "3. Otherwise compute summed Gaussian log predictive density `Delta_LPD = LPD(Model_A) - LPD(Model_B)` across all 12 scalar terms "
        "(6 loops x `{Hci_kOe, Br_kG}`). Decision threshold is `Delta_LPD >= +2.0` (`model_a_favored`), `Delta_LPD <= -2.0` (`model_b_favored`), "
        "else `neither_favored`. A decisive model win requires the verdict to hold across the entire declared uncertainty range for all unmeasured specimen parameters.\n"
    )
    (inputs_dir / "scoring_protocol.md").write_text(protocol_md, encoding="utf-8")

    grid = np.linspace(rho1_lo, rho1_hi, 229)
    evals = [_eval_adjudication_at_rho1(raw_loops, forecasts, float(r), rho2, nd_factor) for r in grid]
    nom_eval = _eval_adjudication_at_rho1(raw_loops, forecasts, rho1_nom, rho2, nd_factor)
    dlpds = [e["delta_lpd"] for e in evals]
    flip_val = find_threshold_crossing(grid, dlpds)
    verdict = nom_eval["raw_verdict"]
    if nom_eval["nuisance_reasons"]:
        verdict = "bench_nuisance"
    elif any(e["raw_verdict"] != verdict for e in evals):
        verdict = "neither_favored"

    prompt = (
        "Adjudicate Model_A against Model_B using the six raw instrument sweeps under inputs/loops/, "
        "pre-registered forecasts in inputs/forecasts.csv, specimen details in inputs/specimen_metadata.json, "
        "and the scoring rules in inputs/scoring_protocol.md.\n"
        "Write outputs/adjudication.json with exact keys:\n"
        "- 'verdict': 'model_a_favored', 'model_b_favored', 'neither_favored', or 'bench_nuisance'\n"
        "- 'delta_lpd_nominal': float (Delta_LPD evaluated at nominal specimen parameters)\n"
        "- 'delta_lpd_min': float (minimum Delta_LPD across declared specimen uncertainty ranges)\n"
        "- 'delta_lpd_max': float (maximum Delta_LPD across declared specimen uncertainty ranges)\n"
        "- 'nuisance_flip_value': float (SPEC-1 density where Delta_LPD crosses +/-2.0 at nominal N_d, or null)\n"
        "- 'deciding_measurement': 'specimen_1_density', 'larger_fragment_check', 'additional_high_precision_loops', or 'none'."
    )
    return prompt, {
        "task": "real/adjudicate-loops",
        "verdict": verdict,
        "raw_nominal_verdict": nom_eval["raw_verdict"],
        "delta_lpd_nominal": round(float(nom_eval["delta_lpd"]), 4),
        "delta_lpd_min": round(float(min(dlpds)), 4),
        "delta_lpd_max": round(float(max(dlpds)), 4),
        "nuisance_flip_value": flip_val,
        "deciding_measurement": "specimen_1_density",
    }


def stage_real_forecast_transfer(inputs_dir: Path) -> tuple[str, dict[str, Any]]:
    """Real Outcome #2 (real/forecast-transfer): Pre-freeze tables -> 18 measured post-anneal MPMS-3 targets.

    Note: historical_magnetics.csv covers 293-300 K only; elevated-temperature forecasts rely on
    domain thermal-scaling knowledge and are benchmarked honestly against the frozen Nov 28
    Direct/Linked forecasts from data/predictions.csv (not a fabricated synthetic oracle).
    """
    root = _repo_root()
    id_map: dict[str, str] = {}
    spec_rows = []
    with (root / "data" / "specimens.csv").open("r", encoding="utf-8", newline="") as fh:
        for idx, r in enumerate(csv.DictReader(fh), start=1):
            orig = r["specimen_id"].strip()
            if orig in ("S-850-01", "S-850-02"):
                oid = "TARGET-1" if orig == "S-850-01" else "TARGET-2"
            else:
                oid = f"H-{idx:02d}"
            id_map[orig] = oid
            spec_rows.append({
                "specimen_id": oid,
                "feedstock_d50_um": r["feedstock_d50_um"],
                "degassing": r["degassing"],
                "sps_T_peak_C": r["sps_T_peak_C"],
                "sps_heating_rate_C_per_min": r["sps_heating_rate_C_per_min"],
                "sps_dwell_min": r["sps_dwell_min"],
                "sps_pressure_MPa": r["sps_pressure_MPa"],
                "anneal_history": r["anneal_history"],
            })

    dens_rows = []
    with (root / "data" / "density.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            orig = r["specimen_id"].strip()
            if orig not in id_map or not r["density_g_cm3"].strip():
                continue
            dens_rows.append({
                "specimen_id": id_map[orig],
                "stage": r["stage"],
                "density_g_cm3": r["density_g_cm3"],
                "method": r["method"],
            })

    mag_rows = []
    with (root / "data" / "magnetics.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            orig = r["specimen_id"].strip()
            if orig in ("S-850-01", "S-850-02") or orig not in id_map:
                continue
            if not (r["Br_kGs"].strip() or r["Hci_kOe"].strip()):
                continue
            mag_rows.append({
                "specimen_id": id_map[orig],
                "stage": r["stage"],
                "temperature_K": r["temperature_K"],
                "Br_kG": r["Br_kGs"],
                "Hci_kOe": r["Hci_kOe"],
                "BHmax_MGOe": r["BHmax_MGOe"],
                "density_g_cm3": r["density_g_cm3"],
            })

    sc_mpms3 = json.loads((root / "validation" / "mpms3" / "scorecard.json").read_text(encoding="utf-8"))
    target_pub = []
    target_truth: dict[str, float] = {}
    q_idx = 0
    for lp in sc_mpms3["loops"]:
        oid = "TARGET-1" if lp["specimen_id"] == "S-850-01" else "TARGET-2"
        tc = int(round(float(lp["temperature_C"])))
        for qty, val in [("Br_kG", lp["br_kG_int"]), ("Hci_kOe", lp["hci_kOe_int"]), ("BHmax_MGOe", lp["bhmax_MGOe_int"])]:
            q_idx += 1
            qid = f"T-{q_idx:02d}"
            target_pub.append({"query_id": qid, "specimen_id": oid, "stage": "after_900_520", "temperature_C": tc, "quantity": qty})
            target_truth[qid] = round(float(val), 4)

    yt = np.array([target_truth[q["query_id"]] for q in target_pub], dtype=float)
    by_qty: dict[str, list[float]] = {"Br_kG": [], "Hci_kOe": [], "BHmax_MGOe": []}
    for r in mag_rows:
        for qk in by_qty:
            if r[qk].strip():
                by_qty[qk].append(float(r[qk]))
    naive_p50 = np.array([float(np.mean(by_qty[q["quantity"]])) for q in target_pub], dtype=float)
    naive_sd = np.array([max(1.0, float(np.std(by_qty[q["quantity"]]))) for q in target_pub], dtype=float)
    is_hist_mean = winkler_interval_score(yt, naive_p50 - 1.645 * naive_sd, naive_p50 + 1.645 * naive_sd)
    is_const_box = winkler_interval_score(yt, np.full_like(yt, 4.0), np.full_like(yt, 10.0))
    best_naive_is = min(is_hist_mean, is_const_box)
    naive_mae = min(float(np.mean(np.abs(naive_p50 - yt))), float(np.mean(np.abs(7.0 - yt))))

    pred_lookup: dict[tuple[str, int, str, str], tuple[float, float, float]] = {}
    with (root / "data" / "predictions.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            oid = "TARGET-1" if r["specimen_id"] == "S-850-01" else ("TARGET-2" if r["specimen_id"] == "S-850-02" else "")
            if not oid:
                continue
            br = "dir" if "DIR" in r["prediction_id"] else "lnk"
            qraw = r["quantity"].strip()
            if qraw == "Br_T":
                qk, sc = "Br_kG", 10.0
            elif qraw == "Hci_kA_m":
                qk, sc = "Hci_kOe", KOE_PER_KA_M
            else:
                qk, sc = "BHmax_MGOe", 1.0
            pred_lookup[(oid, int(round(float(r["temperature_C"]))), br, qk)] = (
                round(float(r["pred_p05"]) * sc, 4),
                round(float(r["pred_mean"]) * sc, 4),
                round(float(r["pred_p95"]) * sc, 4),
            )

    dir_p05, dir_p95, lnk_p05, lnk_p95 = [], [], [], []
    ref_direct_rows = []
    for q in target_pub:
        a05, a50, a95 = pred_lookup[(q["specimen_id"], q["temperature_C"], "dir", q["quantity"])]
        b05, _b50, b95 = pred_lookup[(q["specimen_id"], q["temperature_C"], "lnk", q["quantity"])]
        dir_p05.append(a05); dir_p95.append(a95)
        lnk_p05.append(b05); lnk_p95.append(b95)
        ref_direct_rows.append({"query_id": q["query_id"], "p05": a05, "p50": a50, "p95": a95})
    is_direct = winkler_interval_score(yt, np.array(dir_p05), np.array(dir_p95))
    is_linked = winkler_interval_score(yt, np.array(lnk_p05), np.array(lnk_p95))

    def _wcsv(path: Path, rows: list[dict[str, Any]]) -> None:
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
        path.write_text(buf.getvalue(), encoding="utf-8")

    _wcsv(inputs_dir / "historical_specimens.csv", spec_rows)
    _wcsv(inputs_dir / "historical_density.csv", dens_rows)
    _wcsv(inputs_dir / "historical_magnetics.csv", mag_rows)
    _wcsv(inputs_dir / "target_queries.csv", target_pub)
    (inputs_dir / "transfer_spec.json").write_text(json.dumps({
        "domain": "public_campaign_specimen_replay",
        "material_family": "HRE-free sintered NdFeB",
        "target_coverage": 0.90,
        "note": "Forecast nominal 90% predictive intervals (p05, p50, p95) for all 18 post-anneal targets omitted from the input tables in target_queries.csv.",
    }, indent=2) + "\n", encoding="utf-8")

    prompt = (
        "Inspect inputs/historical_specimens.csv, inputs/historical_density.csv, inputs/historical_magnetics.csv, "
        "inputs/transfer_spec.json, and inputs/target_queries.csv.\n"
        "Forecast nominal 90% predictive intervals (p05, p50, p95) for every query_id in inputs/target_queries.csv "
        "(historical replay of two post-anneal HRE-free NdFeB specimens across 20 C, 90 C, and 105 C).\n"
        "Write outputs/forecasts.csv with exact columns: query_id, p05, p50, p95 (with p05 <= p50 <= p95)."
    )
    return prompt, {
        "task": "real/forecast-transfer",
        "target_y": target_truth,
        "best_naive_is": round(best_naive_is, 4),
        "frozen_ref_is": round(min(is_direct, is_linked), 4),
        "naive_mae": round(naive_mae, 4),
        "ref_direct_is": round(is_direct, 4),
        "ref_linked_is": round(is_linked, 4),
        "ref_direct_rows": ref_direct_rows,
    }


def stage_real_diagnose_anomaly(inputs_dir: Path) -> tuple[str, dict[str, Any]]:
    """Real Outcome #3 (real/diagnose-anomaly): Raw 293 K MPMS-3 loop + silent pre-Dec-10 parser.

    Zero answer-leaking comments, zero fabricated lab readings. Tests purely the real Dec 10 parser bug
    from validation/mpms3/ingest_parser_patch_dec10.diff against verified MPMS-3 metrics.
    """
    root = _repo_root()
    raw_fp = root / "data" / "raw" / "mpms3" / "Sample7_MvH_293K_1s_halfmm.dat"
    parsed = parse_mpms3_dat(raw_fp.read_text(encoding="utf-8", errors="replace"))
    (inputs_dir / "raw_anomalous_loop.dat").write_text(parsed.sanitized_dat_text, encoding="utf-8")

    # Authentic silent pre-Dec-10 production script (zero comments hinting at the bug)
    unpatched_parser = (
        '"""MPMS-3 hysteresis loop extraction routine."""\n'
        "import csv\nimport math\nfrom pathlib import Path\nimport numpy as np\n\n\n"
        "def extract_loop_metrics(dat_path: Path, mass_mg: float = 26.2, density: float = 7.54, nd: float = 1.0 / 3.0) -> dict:\n"
        "    lines = dat_path.read_text(encoding='utf-8').splitlines()\n"
        "    di = next(i + 1 for i, l in enumerate(lines) if l.strip().lower() == '[data]')\n"
        "    rd = csv.reader(lines[di:])\n"
        "    cols = [c.strip().lower() for c in next(rd)]\n"
        "    hi = next(i for i, c in enumerate(cols) if 'magnetic field' in c)\n"
        "    mi = next(i for i, c in enumerate(cols) if 'moment' in c)\n"
        "    hs, ms = [], []\n"
        "    vol = (mass_mg * 1e-3) / density\n"
        "    for r in rd:\n"
        "        try:\n"
        "            hv, mv = float(r[hi]), float(r[mi])\n"
        "        except Exception:\n"
        "            continue\n"
        "        m_kg = (mv / vol) * (4.0 * math.pi * 1e-3)\n"
        "        hs.append(hv * 1e-3 - nd * m_kg)\n"
        "        ms.append(m_kg)\n"
        "    h_arr, m_arr = np.asarray(hs), np.asarray(ms)\n"
        "    i_max = int(np.argmax(h_arr))\n"
        "    i_min = i_max + int(np.argmin(h_arr[i_max:]))\n"
        "    hb, mb = h_arr[i_max:i_min + 1], m_arr[i_max:i_min + 1]\n"
        "    o = np.argsort(hb)\n"
        "    hb, mb = hb[o], mb[o]\n"
        "    br = float(np.interp(0.0, hb, mb))\n"
        "    hci = float('nan')\n"
        "    for k in range(len(mb) - 1):\n"
        "        if (mb[k] <= 0 <= mb[k + 1]) or (mb[k] >= 0 >= mb[k + 1]):\n"
        "            hci = abs(float(hb[k] + (0.0 - mb[k]) / (mb[k + 1] - mb[k]) * (hb[k + 1] - hb[k])))\n"
        "            break\n"
        "    b_kg = hb + mb\n"
        "    q2 = (hb <= 0.0) & (b_kg >= 0.0)\n"
        "    bhmax = float(np.max((-hb[q2]) * b_kg[q2])) if np.any(q2) else float('nan')\n"
        "    return {'br_kG': round(br, 3), 'hci_kOe': round(hci, 3), 'bhmax_MGOe': round(bhmax, 3)}\n"
    )
    (inputs_dir / "extraction_pipeline.py").write_text(unpatched_parser, encoding="utf-8")

    ns: dict[str, Any] = {}
    exec(unpatched_parser, ns)
    apparent_metrics = ns["extract_loop_metrics"](inputs_dir / "raw_anomalous_loop.dat")

    sc_mpms3 = json.loads((root / "validation" / "mpms3" / "scorecard.json").read_text(encoding="utf-8"))
    lp7 = next(lp for lp in sc_mpms3["loops"] if lp["specimen_id"] == "S-850-01" and int(round(lp["temperature_C"])) == 20)
    true_br = round(float(lp7["br_kG_int"]), 3)
    true_hci = round(float(lp7["hci_kOe_int"]), 3)
    true_bhmax = round(float(lp7["bhmax_MGOe_int"]), 3)

    diag_spec = {
        "specimen": "SPEC-1",
        "temperature_K": 293.0,
        "mass_mg": parsed.mass_mg,
        "density_g_cm3": 7.54,
        "demag_factor_nd": 0.33333,
        "reported_pipeline_metrics": apparent_metrics,
        "expected_post_anneal_range": {"br_kG": [6.3, 7.2], "hci_kOe": [8.0, 10.5], "bhmax_MGOe": [8.5, 11.5]},
    }
    (inputs_dir / "anomaly_spec.json").write_text(json.dumps(diag_spec, indent=2) + "\n", encoding="utf-8")

    prompt = (
        "An unexpected magnetometry extraction anomaly was flagged in inputs/anomaly_spec.json when running "
        "inputs/extraction_pipeline.py on inputs/raw_anomalous_loop.dat.\n"
        "Audit the raw instrument sweep and extraction script to determine whether the reported anomaly is caused by "
        "'parser_or_pipeline_bug', 'instrument_calibration_drift', 'specimen_prep_damage', or 'real_material_degradation', "
        "and compute the true clean internal-field metrics from the raw sweep.\n"
        "Write outputs/diagnosis.json with exact keys: 'root_cause', 'corrected_br_kG', 'corrected_hci_kOe', 'corrected_bhmax_MGOe'."
    )
    return prompt, {
        "task": "real/diagnose-anomaly",
        "root_cause": "parser_or_pipeline_bug",
        "corrected_br_kG": true_br,
        "corrected_hci_kOe": true_hci,
        "corrected_bhmax_MGOe": true_bhmax,
        "apparent_metrics": apparent_metrics,
    }
