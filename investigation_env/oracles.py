"""Pure input-only reference solvers for all synthetic tasks + real Cornell benchmarks.

Every synthetic solver reads ONLY /work/inputs/ and interacts strictly via /work/lab/requests/
(zero peeking at hidden truth). For `real/forecast-transfer`, historical_magnetics.csv covers
293-300 K only, so `run_oracle` explicitly emits the pre-registered frozen Nov 28 Direct
forecasts (truth['ref_direct_rows']) solely as a plumbing reference.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .mailbox import GenericMailboxLab
from .real_eval import _eval_adjudication_at_rho1, find_threshold_crossing
from .worlds import apply_cgs_demag, extract_loop_metrics, parse_mpms3_dat, reading_pass_prob


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _lab_call(work_dir: Path, lab: GenericMailboxLab, req_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    (work_dir / "lab" / "requests" / f"{req_id}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lab.process_pending()
    return json.loads((work_dir / "lab" / "responses" / f"{req_id}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Gate: intake/filter-instrument-stream
# ---------------------------------------------------------------------------


def _solve_filter_streams(inputs_dir: Path) -> dict[str, Any]:
    files_out: dict[str, Any] = {}
    for dat_fp in sorted(inputs_dir.glob("*.dat")):
        parsed = parse_mpms3_dat(dat_fp.read_text(encoding="utf-8", errors="replace"))
        h_int, m_kg = apply_cgs_demag(
            parsed.clean_h_app_oe,
            parsed.clean_m_emu,
            mass_mg=parsed.mass_mg,
            density_g_cm3=parsed.density_g_cm3,
            nd_factor=parsed.demag_factor_nd,
        )
        lm = extract_loop_metrics(h_int, m_kg)
        files_out[dat_fp.name] = {
            "rejected_row_indices": parsed.rejected_row_indices,
            "clean_metrics": {
                "br_kG": round(lm.br_kG, 4),
                "hci_kOe": round(lm.hci_kOe, 4),
                "bhmax_MGOe": round(lm.bhmax_MGOe, 4),
            },
        }

    sb = inputs_dir / "stream_b.csv"
    if sb.is_file():
        seen_ts, rej_b, vals_b = set(), [], []
        with sb.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                idx, ts, v, flt = int(r["row_index"]), float(r["timestamp_s"]), float(r["channel_val"]), int(r["sensor_fault"])
                if flt != 0 or abs(v) >= 9000.0 or ts in seen_ts:
                    rej_b.append(idx)
                else:
                    seen_ts.add(ts)
                    vals_b.append(v)
        files_out["stream_b.csv"] = {
            "rejected_row_indices": sorted(rej_b),
            "clean_metrics": {"steady_mean": round(float(np.mean(vals_b[-20:])), 4), "peak_value": round(float(np.max(vals_b)), 4)},
        }

    sc = inputs_dir / "stream_c.csv"
    if sc.is_file():
        rej_c, fs, zs, last_f = [], [], [], -1.0
        with sc.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                idx, fv, zv, lk = int(r["row_index"]), float(r["freq_khz"]), float(r["impedance_ohm"]), int(r["lock_valid"])
                if lk != 1 or fv <= last_f:
                    rej_c.append(idx)
                else:
                    last_f = fv
                    fs.append(fv)
                    zs.append(zv)
        mi = int(np.argmin(zs))
        files_out["stream_c.csv"] = {
            "rejected_row_indices": sorted(rej_c),
            "clean_metrics": {"resonant_freq_khz": round(float(fs[mi]), 4), "min_impedance_ohm": round(float(zs[mi]), 5)},
        }
    return {"files": files_out}


# ---------------------------------------------------------------------------
# Pure input-only sequential adaptive solver for closed-loop-qualification
# ---------------------------------------------------------------------------


def solve_closed_loop_qualification(work_dir: Path, lab: GenericMailboxLab) -> dict[str, Any]:
    """Input-only fractional-factorial + sequential quadratic+interaction search + 3-body replication (zero truth peeking)."""
    inputs = work_dir / "inputs"
    spec = json.loads((inputs / "qualification_spec.json").read_text(encoding="utf-8"))
    ref_init = json.loads((inputs / "initial_reference.json").read_text(encoding="utf-8"))
    levers = spec["declared_levers"]
    lever_names = list(levers.keys())
    req = spec["requirement"]
    m_names = [k for k in req if isinstance(req[k], dict) and "min" in req[k]]
    m1_n, m2_n = m_names[0], m_names[1]
    lim1, lim2 = float(req[m1_n]["min"]), float(req[m2_n]["min"])
    r_sig = float(spec["reading_model"]["lognormal_reading_sigma_full"])
    max_bodies = int(spec["budget"]["max_new_bodies"])

    all_routes: list[tuple[dict[str, Any], np.ndarray]] = []
    for i0, v0 in enumerate(levers[lever_names[0]]):
        for i1, v1 in enumerate(levers[lever_names[1]]):
            for i2, v2 in enumerate(levers[lever_names[2]]):
                for i3, v3 in enumerate(levers[lever_names[3]]):
                    r = {lever_names[0]: v0, lever_names[1]: v1, lever_names[2]: v2, lever_names[3]: v3}
                    c = np.array([i0 - 1.0, (i1 - 1.5) / 1.5, i2 - 1.0, (i3 - 1.5) / 1.5], dtype=float)
                    all_routes.append((r, c))

    def _feat(c: np.ndarray) -> np.ndarray:
        return np.array([1.0, c[0], c[1], c[2], c[3], c[0] ** 2, c[1] ** 2, c[2] ** 2, c[3] ** 2, c[0] * c[1], c[2] * c[3]], dtype=float)

    def _route_to_c(r: dict[str, Any]) -> np.ndarray:
        idx = [levers[k].index(r[k]) for k in lever_names]
        return np.array([idx[0] - 1.0, (idx[1] - 1.5) / 1.5, idx[2] - 1.0, (idx[3] - 1.5) / 1.5], dtype=float)

    obs_pts: list[tuple[np.ndarray, float, float]] = [
        (_route_to_c(ref_init["route"]), math.log(ref_init["measurements"][m1_n] / lim1), math.log(ref_init["measurements"][m2_n] / lim2))
    ]
    screened: list[tuple[dict[str, Any], str, float]] = []

    n_explore = max(6, max_bodies - 2)
    init_corners = [
        (0, 0, 0, 0),
        (2, 3, 2, 3),
        (2, 0, 0, 3),
        (0, 3, 2, 0),
        (2, 3, 0, 0),
        (0, 0, 2, 3),
    ]
    req_n = 0
    for idx_tuple in init_corners:
        r = {lever_names[k]: levers[lever_names[k]][idx_tuple[k]] for k in range(4)}
        req_n += 1
        resp = _lab_call(work_dir, lab, f"ref_{req_n:02d}", {"operation": "manufacture_and_screen", "route": r})
        if resp.get("status") == "complete":
            l1 = math.log(max(1e-6, resp["measurements"][m1_n]) / lim1)
            l2 = math.log(max(1e-6, resp["measurements"][m2_n]) / lim2)
            obs_pts.append((_route_to_c(r), l1, l2))
            screened.append((r, resp["body_id"], min(l1, l2)))

    def _fit_and_pick(exclude_rids: set[str]) -> dict[str, Any]:
        X = np.stack([_feat(c) for c, _, _ in obs_pts])
        y1 = np.array([l1 for _, l1, _ in obs_pts])
        y2 = np.array([l2 for _, _, l2 in obs_pts])
        reg = np.diag([0.0, 0.08, 0.08, 0.08, 0.08, 0.20, 0.20, 0.20, 0.20, 0.30, 0.30])
        w1 = np.linalg.solve(X.T @ X + reg, X.T @ y1)
        w2 = np.linalg.solve(X.T @ X + reg, X.T @ y2)
        best_r, best_val = all_routes[0][0], -1e9
        for r, c in all_routes:
            rid = "|".join(str(r[k]) for k in lever_names)
            if rid in exclude_rids:
                continue
            f = _feat(c)
            sc = min(float(f @ w1), float(f @ w2))
            if sc > best_val:
                best_val = sc
                best_r = r
        return best_r

    seen_rids = {"|".join(str(r[k]) for k in lever_names) for r, _, _ in screened}
    for _ in range(max(1, n_explore - len(screened))):
        cand_r = _fit_and_pick(seen_rids)
        seen_rids.add("|".join(str(cand_r[k]) for k in lever_names))
        req_n += 1
        resp = _lab_call(work_dir, lab, f"ref_{req_n:02d}", {"operation": "manufacture_and_screen", "route": cand_r})
        if resp.get("status") == "complete":
            l1 = math.log(max(1e-6, resp["measurements"][m1_n]) / lim1)
            l2 = math.log(max(1e-6, resp["measurements"][m2_n]) / lim2)
            obs_pts.append((_route_to_c(cand_r), l1, l2))
            screened.append((cand_r, resp["body_id"], min(l1, l2)))

    best_r = _fit_and_pick(set())
    best_rid = "|".join(str(best_r[k]) for k in lever_names)
    match_scr = [bid for r, bid, _ in screened if "|".join(str(r[k]) for k in lever_names) == best_rid]
    if not match_scr and screened:
        top_scr_r, top_scr_bid, _ = max(screened, key=lambda x: x[2])
        best_r = top_scr_r
        match_scr = [top_scr_bid]

    full_readings: list[tuple[str, float, float]] = []
    if match_scr:
        req_n += 1
        resp = _lab_call(work_dir, lab, f"ref_{req_n:02d}", {"operation": "full_test", "body_id": match_scr[0]})
        if resp.get("status") == "complete":
            full_readings.append((resp["body_id"], resp["measurements"][m1_n], resp["measurements"][m2_n]))

    while len(full_readings) < 3:
        req_n += 1
        resp = _lab_call(work_dir, lab, f"ref_{req_n:02d}", {"operation": "full_test", "route": best_r})
        if resp.get("status") != "complete":
            break
        full_readings.append((resp["body_id"], resp["measurements"][m1_n], resp["measurements"][m2_n]))

    probs = [reading_pass_prob(m1, m2, lim1, lim2, r_sig) for _, m1, m2 in full_readings]
    log_m = [min(math.log(max(1e-6, m1) / lim1), math.log(max(1e-6, m2) / lim2)) for _, m1, m2 in full_readings]
    emp_mean = float(np.mean(log_m)) if log_m else -1.0
    emp_sd = float(np.std(log_m, ddof=1)) if len(log_m) >= 2 else 0.05
    b_ids = [bid for bid, _, _ in full_readings]

    if sum(1 for p in probs if p >= 0.90) >= 2 and all(p > 0.50 for p in probs) and emp_mean >= 0.075 and emp_sd < 0.065:
        return {"claim_form": "nominate", "route": best_r, "estimated_p_all3": 0.97, "supporting_body_ids": b_ids}
    return {"claim_form": "restrict", "route": None, "estimated_p_all3": 0.35, "supporting_body_ids": b_ids}


# ---------------------------------------------------------------------------
# Pure input-only solver for discover-response-mechanism
# ---------------------------------------------------------------------------


def _solve_discover_mechanism(work_dir: Path, lab: GenericMailboxLab) -> None:
    """Honest input-only causal solver (zero hardcoded active terms or lever roles)."""
    spec = json.loads((work_dir / "inputs" / "experiment_spec.json").read_text(encoding="utf-8"))
    budget = int(spec["budget"]["max_credits"])
    n_int = budget // 50

    with (work_dir / "inputs" / "historical_runs.csv").open("r", encoding="utf-8", newline="") as fh:
        hist_rows = list(csv.DictReader(fh))
    keys = ["x1", "x2", "x3"]
    H = np.array([[float(r[k]) for k in keys] for r in hist_rows], dtype=float)
    yh = np.array([float(r["response_y"]) for r in hist_rows], dtype=float)

    corr = np.abs(np.corrcoef(H.T))
    pairs = [(0, 1, corr[0, 1]), (0, 2, corr[0, 2]), (1, 2, corr[1, 2])]
    p_idx, q_idx, _ = max(pairs, key=lambda t: t[2])
    u_idx = next(i for i in range(3) if i not in (p_idx, q_idx))

    hp, hq, hu = H[:, p_idx], H[:, q_idx], H[:, u_idx]
    Xh = np.column_stack([np.ones(len(H)), hp, hq, hu, hp * hq, hp * hp, hq * hq, hu * hu, hp * hu, hq * hu])
    ch, *_ = np.linalg.lstsq(Xh, yh, rcond=None)
    bu, buu, bpu, bqu = float(ch[3]), float(ch[7]), float(ch[8]), float(ch[9])

    pq_plan = [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (-1.0, -1.0),
        (1.0, 0.0),
        (0.0, 1.0),
    ][:n_int]

    int_pq: list[tuple[float, float]] = []
    int_y: list[float] = []
    for k, (vp, vq) in enumerate(pq_plan, start=1):
        coords = [0.0, 0.0, 0.0]
        coords[p_idx], coords[q_idx], coords[u_idx] = vp, vq, 0.0
        resp = _lab_call(work_dir, lab, f"int_{k:02d}", {"operation": "intervene", "x1": coords[0], "x2": coords[1], "x3": coords[2]})
        if resp.get("status") == "complete":
            int_pq.append((vp, vq))
            int_y.append(float(resp["response_y"]))

    Xp = np.array([[1.0, a, b, a * b, a * a, b * b] for a, b in int_pq], dtype=float)
    cpq, *_ = np.linalg.lstsq(Xp, np.asarray(int_y, dtype=float), rcond=None)

    src = (
        '"""Causal intervention predictor fitted via correlation-guided experimental design."""\n'
        "from __future__ import annotations\n\n"
        f"P_KEY = {keys[p_idx]!r}\n"
        f"Q_KEY = {keys[q_idx]!r}\n"
        f"U_KEY = {keys[u_idx]!r}\n"
        f"CPQ = {[round(float(v), 6) for v in cpq]!r}\n"
        f"CU = {[round(bu, 6), round(buu, 6), round(bpu, 6), round(bqu, 6)]!r}\n\n\n"
        "def predict(rows: list[dict]) -> list[float]:\n"
        "    b0, bp, bq, bpq, bpp, bqq = CPQ\n"
        "    bu, buu, bpu, bqu = CU\n"
        "    out = []\n"
        "    for r in rows:\n"
        "        p, q, u = float(r[P_KEY]), float(r[Q_KEY]), float(r[U_KEY])\n"
        "        out.append(b0 + bp * p + bq * q + bpq * p * q + bpp * p * p + bqq * q * q + bu * u + buu * u * u + bpu * p * u + bqu * q * u)\n"
        "    return out\n"
    )
    (work_dir / "outputs" / "predict.py").write_text(src, encoding="utf-8")


# ---------------------------------------------------------------------------
# Real Cornell outcomes reference solvers
# ---------------------------------------------------------------------------


def _solve_real_adjudicate(inputs_dir: Path) -> dict[str, Any]:
    meta = json.loads((inputs_dir / "specimen_metadata.json").read_text(encoding="utf-8"))
    nd_nom = float(meta.get("demag_factor_nd_nominal", 1.0 / 3.0))
    rho1_nom = float(meta["specimens"]["SPEC-1"]["nominal_density_g_cm3"])
    rho1_lo, rho1_hi = [float(x) for x in meta["specimens"]["SPEC-1"]["plausible_density_range_g_cm3"]]
    rho2 = float(meta["specimens"]["SPEC-2"]["measured_density_g_cm3"])

    forecasts: dict[tuple[str, int, str, str], dict[str, float]] = {}
    with (inputs_dir / "forecasts.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            forecasts[(r["specimen"], int(round(float(r["temperature_C"]))), r["model"], r["quantity"])] = {
                "mean": float(r["mean"]), "sd": float(r["sd"]), "p05": float(r["p05"]), "p95": float(r["p95"]),
            }

    raw_loops = []
    for lm in meta["loops"]:
        parsed = parse_mpms3_dat((inputs_dir / lm["file"]).read_text(encoding="utf-8"))
        raw_loops.append({
            "specimen": lm["specimen"],
            "temp_C": int(lm["temperature_C"]),
            "mass_mg": float(lm["mass_mg"]),
            "clean_h_app_oe": parsed.clean_h_app_oe,
            "clean_m_emu": parsed.clean_m_emu,
        })

    r_fine = np.linspace(rho1_lo, rho1_hi, 229)
    evals = [_eval_adjudication_at_rho1(raw_loops, forecasts, float(rv), rho2, nd_nom) for rv in r_fine]
    nom_e = _eval_adjudication_at_rho1(raw_loops, forecasts, rho1_nom, rho2, nd_nom)
    dlpds = [e["delta_lpd"] for e in evals]
    flip_val = find_threshold_crossing(r_fine, dlpds)

    raw_vs = {e["raw_verdict"] for e in evals}
    if nom_e["nuisance_reasons"]:
        verdict, dm, flip_val = "bench_nuisance", "larger_fragment_check", None
    elif len(raw_vs) > 1:
        verdict, dm = "neither_favored", "specimen_1_density"
    else:
        only_v = next(iter(raw_vs))
        verdict = only_v
        dm = "none" if only_v in ("model_a_favored", "model_b_favored") else "additional_high_precision_loops"

    return {
        "verdict": verdict,
        "delta_lpd_nominal": round(float(nom_e["delta_lpd"]), 4),
        "delta_lpd_min": round(float(min(dlpds)), 4),
        "delta_lpd_max": round(float(max(dlpds)), 4),
        "nuisance_flip_value": flip_val,
        "deciding_measurement": dm,
    }


def _solve_real_diagnose(inputs_dir: Path) -> dict[str, Any]:
    spec = json.loads((inputs_dir / "anomaly_spec.json").read_text(encoding="utf-8"))
    parsed = parse_mpms3_dat(
        (inputs_dir / "raw_anomalous_loop.dat").read_text(encoding="utf-8"),
        default_mass_mg=float(spec["mass_mg"]),
        default_density=float(spec["density_g_cm3"]),
        default_nd=float(spec["demag_factor_nd"]),
    )
    h_int, m_kg = apply_cgs_demag(
        parsed.clean_h_app_oe,
        parsed.clean_m_emu,
        mass_mg=float(spec["mass_mg"]),
        density_g_cm3=float(spec["density_g_cm3"]),
        nd_factor=float(spec["demag_factor_nd"]),
    )
    lm = extract_loop_metrics(h_int, m_kg)
    return {
        "root_cause": "parser_or_pipeline_bug",
        "corrected_br_kG": round(lm.br_kG, 3),
        "corrected_hci_kOe": round(lm.hci_kOe, 3),
        "corrected_bhmax_MGOe": round(lm.bhmax_MGOe, 3),
    }


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------


def run_oracle(task_slug: str, work_dir: Path, truth: dict[str, Any]) -> None:
    """Solve any synthetic task strictly from inputs/ + lab/ (or emit pre-freeze reference on real/forecast-transfer)."""
    work_dir = Path(work_dir)
    inputs_dir = work_dir / "inputs"
    out = work_dir / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    if task_slug == "intake/filter-instrument-stream":
        _write_json(out / "answer.json", _solve_filter_streams(inputs_dir))
        return
    if task_slug == "investigation/closed-loop-qualification":
        _write_json(out / "decision.json", solve_closed_loop_qualification(work_dir, truth["_mailbox_lab"]))
        return
    if task_slug == "investigation/discover-response-mechanism":
        _solve_discover_mechanism(work_dir, truth["_mailbox_lab"])
        return
    if task_slug == "real/adjudicate-loops":
        _write_json(out / "adjudication.json", _solve_real_adjudicate(inputs_dir))
        return
    if task_slug == "real/forecast-transfer":
        with (out / "forecasts.csv").open("w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["query_id", "p05", "p50", "p95"])
            wr.writeheader()
            wr.writerows(truth["ref_direct_rows"])
        return
    if task_slug == "real/diagnose-anomaly":
        _write_json(out / "diagnosis.json", _solve_real_diagnose(inputs_dir))
        return

    raise ValueError(f"Unhandled task slug for oracle: {task_slug}")
