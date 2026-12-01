"""Schema, relational integrity, physical bounds, and public hygiene tests for data/."""

from __future__ import annotations

import csv
import datetime as dt
import math
import pathlib
import re
import subprocess

from magnet_benchmarks.curves import KOE_TO_A_M, MU0, VALID_BRANCHES, compute_curve_metrics

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
KOE_TO_KA_M = KOE_TO_A_M / 1000.0

# filename -> (ordered columns with primary key first, numeric columns)
SCHEMAS: dict[str, tuple[str, str]] = {
    "specimens.csv": ("specimen_id label cohort magnetic_alignment status failure_mode failure_root_cause powder_lot_id preparation_group preparation_link_status feedstock_d50_um degassing sps_T_peak_C sps_heating_rate_C_per_min sps_dwell_min sps_pressure_MPa sps_pressure_mode glovebox_o2_ppm anneal_history notes", "feedstock_d50_um sps_T_peak_C sps_heating_rate_C_per_min sps_dwell_min sps_pressure_MPa glovebox_o2_ppm"),
    "density.csv": ("measurement_id specimen_id label piece_id stage density_g_cm3 reported_td_pct td_reference_g_cm3 method pairing replicate_type diameter_mm thickness_mm mass_g ideal_cylinder_g_cm3 ideal_cylinder_diff_pct status notes", "density_g_cm3 reported_td_pct td_reference_g_cm3 diameter_mm thickness_mm mass_g ideal_cylinder_g_cm3 ideal_cylinder_diff_pct"),
    "magnetics.csv": ("measurement_id specimen_id piece_id stage replicate_type magnetic_alignment Br_T Br_kGs Hci_kA_m Hci_kOe BHmax_MGOe field_basis demag_N density_g_cm3 mass_mg temperature_K field_min_kOe field_max_kOe instrument status notes", "Br_T Br_kGs Hci_kA_m Hci_kOe BHmax_MGOe demag_N density_g_cm3 mass_mg temperature_K field_min_kOe field_max_kOe"),
    "microstructure.csv": ("measurement_id specimen_id stage surface_prep quantity value_min value_median value_max unit method status notes", "value_min value_median value_max"),
    "images.csv": ("image_id sha256 specimen_id stage instrument detector voltage_kV hfw_um magnification_x surface_prep summary", "voltage_kV hfw_um magnification_x"),
    "predictions.csv": ("prediction_id specimen_id stage magnetic_alignment temperature_C quantity pred_mean pred_sd pred_p05 pred_p95 unit model_description model_version_or_commit declared_assumptions predicted_at_utc outcome_status", "temperature_C pred_mean pred_sd pred_p05 pred_p95"),
    "sps_kinetics.csv": ("specimen_id label log_duration_s heating_rate_C_per_min dwell_T_median_C dwell_duration_s compaction_onset_t_s compaction_onset_T_C compaction_jump_mm compaction_duration_s initial_30s_cooling_rate_C_per_min temp_channel_status disp_channel_status pressure_channel_present notes", "log_duration_s heating_rate_C_per_min dwell_T_median_C dwell_duration_s compaction_onset_t_s compaction_onset_T_C compaction_jump_mm compaction_duration_s initial_30s_cooling_rate_C_per_min"),
}
CURVE_CORE_COLS = ("point_index", "measurement_id", "specimen_id", "branch", "temperature_K", "H_internal_A_m", "J_T")
CURVE_OPT_COLS = ("H_applied_kOe", "moment_emu", "moment_se_emu")
CURVE_BRANCHES = set(VALID_BRANCHES) | {"initial", "ascending"}
FIELD_BASES = {"applied", "internal_demag_corrected", "internal_direct", "unspecified"}
REPLICATE_TYPES = {"single_measurement", "same_piece_repeat", "same_piece_stage_pair", "same_body_section", "same_prep_body", "independent_prep", "unconfirmed"}
SPS_TEMP_STATUS = {"ocr_minor_flips", "ocr_dwell_flips", "ocr_dwell_and_cooling_flips", "absent_duplicated"}
SPS_DISP_STATUS = {"ocr_filtered", "ocr_filtered_zero_step"}
SPS_PANEL_IDS = {"S-750-01", "S-750-02", "S-750-03", "S-800-01", "S-800-02", "S-800-03"}
SPS_TEMP_COLS = ("heating_rate_C_per_min", "dwell_T_median_C", "dwell_duration_s", "compaction_onset_T_C", "initial_30s_cooling_rate_C_per_min")
PRED_UNITS = {"Br_T": "T", "Hci_kA_m": "kA/m", "BHmax_MGOe": "MGOe"}
PRED_MODELS = {"Direct empirical SPS model", "Structure-linked micromagnetic model"}
HYGIENE_PATTERNS = (
    ("local_path", r"(?:/h" + r"ome/|/U" + r"sers/|/w" + r"orkspace/|C:\\U" + r"sers\\)"),
    ("gmail_hex_id", r"\b1[6-9a-fA-F][0-9a-fA-F]{14}\b"),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("currency", r"\$\d"),
    ("em_dash", chr(0x2014)),
)


def _read_csv(name: str) -> tuple[list[str], list[dict[str, str]]]:
    raw = (DATA_DIR / name).read_bytes()
    stripped = raw.replace(b"\r\n", b"")
    assert raw.endswith(b"\r\n") and b"\n" not in stripped and b"\r" not in stripped, f"{name} must use pure CRLF"
    with (DATA_DIR / name).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows and all(len(r) == len(rows[0]) for r in rows[1:]), f"{name} has ragged rows"
    assert all(c == c.strip() for row in rows for c in row), f"{name} has padded cells"
    return rows[0], [dict(zip(rows[0], r)) for r in rows[1:]]


def _f(val: str) -> float | None:
    assert val == val.strip(), f"Stray whitespace in numeric value: {val!r}"
    if not val:
        return None
    assert math.isfinite(x := float(val)), f"Non-finite value: {val!r}"
    return x


def _req_f(val: str) -> float:
    assert (x := _f(val)) is not None, f"Missing numeric value: {val!r}"
    return x


def _is_internal_field_eligible(row: dict[str, str]) -> bool:
    fb, n_d = row["field_basis"], _f(row["demag_N"])
    if fb == "internal_demag_corrected":
        return n_d is not None and 0.0 < n_d < 1.0
    return fb == "internal_direct" and (n_d is None or 0.0 < n_d < 1.0)


def _is_prediction_eligible(row: dict[str, str], quantity: str) -> bool:
    if _is_internal_field_eligible(row):
        return True
    return quantity == "Hci_kA_m" and row["field_basis"] == "applied"


def _validate_curve_contract(header: list[str], rows: list[dict[str, str]], mags: dict[str, dict[str, str]]) -> None:
    assert header[: len(CURVE_CORE_COLS)] == list(CURVE_CORE_COLS), f"Bad curve core columns: {header}"
    opt_cols = header[len(CURVE_CORE_COLS) :]
    assert opt_cols == [c for c in CURVE_OPT_COLS if c in opt_cols], f"Bad curve optional columns: {opt_cols}"
    assert "moment_se_emu" not in opt_cols or "moment_emu" in opt_cols, "moment_se_emu requires moment_emu column"
    assert len(rows) >= 2 and [r["point_index"] for r in rows] == [str(i) for i in range(1, len(rows) + 1)]
    mids = {r["measurement_id"] for r in rows}
    assert len(mids) == 1 and (mid := next(iter(mids))) in mags, f"Curve must join one known measurement_id: {mids!r}"
    mag = mags[mid]
    assert mag["status"] == "measured" and _is_internal_field_eligible(mag)
    t_mag = _req_f(mag["temperature_K"])
    n_d = _req_f(mag["demag_N"]) if mag["field_basis"] == "internal_demag_corrected" else None
    rho_m, mass_mg = _f(mag.get("density_g_cm3", "")), _f(mag.get("mass_mg", ""))
    branch_counts: dict[str, int] = {}
    for r in rows:
        assert r["specimen_id"] == mag["specimen_id"] and (br := r["branch"]) in CURVE_BRANCHES
        branch_counts[br] = branch_counts.get(br, 0) + 1
        t_k = _req_f(r["temperature_K"])
        assert t_k > 0 and abs(t_k - t_mag) <= 5.0
        h_int, j_t = _req_f(r["H_internal_A_m"]), _req_f(r["J_T"])
        opt_vals = {col: _f(r[col]) for col in opt_cols}
        if (se := opt_vals.get("moment_se_emu")) is not None:
            assert se > 0 and opt_vals.get("moment_emu") is not None
        if n_d is not None and (h_app := opt_vals.get("H_applied_kOe")) is not None:
            h_exp = h_app * KOE_TO_A_M - n_d * j_t / MU0
            assert abs(h_int - h_exp) <= max(500.0, 1e-4 * abs(h_exp))
        if (mom := opt_vals.get("moment_emu")) is not None:
            assert mom * j_t >= 0
            if rho_m is not None and mass_mg is not None:
                assert rho_m > 0 and mass_mg > 0
                j_exp = 0.4 * math.pi * mom * rho_m / mass_mg
                assert abs(j_t - j_exp) <= max(1e-3, 2e-2 * abs(j_exp))
    assert all(n >= 2 for n in branch_counts.values()), f"Each curve branch needs >= 2 points: {branch_counts}"


def test_schemas_keys_and_joins() -> None:
    curve_csvs = sorted(p.relative_to(DATA_DIR).as_posix() for p in (DATA_DIR / "curves").glob("*.csv"))
    assert curve_csvs and {p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*.csv")} == set(SCHEMAS) | set(curve_csvs)
    tables: dict[str, list[dict[str, str]]] = {}
    for name, (cols_s, num_s) in SCHEMAS.items():
        cols, (header, rows) = cols_s.split(), _read_csv(name)
        assert header == cols and rows, f"{name} schema/empty mismatch"
        ids = [r[cols[0]] for r in rows]
        assert all(i and i == i.strip() for i in ids) and len(ids) == len(set(ids)), f"{name} bad primary key"
        [_f(r[col]) for r in rows for col in num_s.split()]
        tables[name] = rows
    specs = {r["specimen_id"]: r for r in tables["specimens.csv"]}
    assert all(r["specimen_id"] in specs for c in SCHEMAS if c != "specimens.csv" for r in tables[c])
    assert all(r["label"] == specs[r["specimen_id"]]["label"] for c in ("density.csv", "sps_kinetics.csv") for r in tables[c])
    assert all(r["magnetic_alignment"] == specs[r["specimen_id"]]["magnetic_alignment"] for c in ("magnetics.csv", "predictions.csv") for r in tables[c])
    hashes = [r["sha256"] for r in tables["images.csv"]]
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes) and len(hashes) == len(set(hashes))


def test_physical_consistency() -> None:
    for r in _read_csv("density.csv")[1]:
        rho, td, ref, d, t, m, cyl, diff = (_f(r[c]) for c in SCHEMAS["density.csv"][1].split())
        assert (rho is None or 0 < rho < 8.5) and (td is None or 0 < td < 105) and (ref is None or 7 < ref < 8)
        assert all(x is None or x > 0 for x in (d, t, m, cyl)), f"Non-positive geometry on {r['measurement_id']}"
        if None not in (d, t, m, cyl):
            calc = m / (math.pi * (0.5 * d) ** 2 * t * 1e-3)
            assert abs(calc - cyl) < 0.01 and (rho is None or diff is None or abs((calc - rho) / rho * 100 - diff) < 0.05)
    for r in _read_csv("magnetics.csv")[1]:
        br_t, br_kg, hc_ka, hc_koe, bh, n_d, rho_m, mass_mg, t_k, fmin, fmax = (_f(r[c]) for c in SCHEMAS["magnetics.csv"][1].split())
        assert (br_t is None) == (br_kg is None) and (br_t is None or (br_t >= 0 and br_kg >= 0 and abs(br_t - 0.1 * br_kg) < 1e-3 and (r["magnetic_alignment"] != "isotropic" or br_t < 1.0)))
        assert (hc_ka is None) == (hc_koe is None) and (hc_ka is None or (hc_ka >= 0 and hc_koe >= 0 and abs(hc_ka - hc_koe * KOE_TO_KA_M) < 0.5))
        assert (bh is None or bh >= 0) and (n_d is None or 0 < n_d < 1) and (rho_m is None or 0 < rho_m < 8.5) and (mass_mg is None or mass_mg > 0) and (fmin is None or fmax is None or fmin < fmax)
        if r["status"] == "measured":
            assert t_k is not None and t_k > 0 and r["field_basis"] in FIELD_BASES
            assert r["field_basis"] != "internal_demag_corrected" or (n_d is not None and 0 < n_d < 1)
        else:
            assert r["field_basis"] == "" and (t_k is None or t_k > 0)
    for r in _read_csv("microstructure.csv")[1]:
        vals = [v for c in SCHEMAS["microstructure.csv"][1].split() if (v := _f(r[c])) is not None]
        assert vals == sorted(vals)


def test_replicates_and_failure_modes() -> None:
    bad = {"unconfirmed", "unknown", "tbd", "n/a", "none"}
    specs, dens, mags = _read_csv("specimens.csv")[1], _read_csv("density.csv")[1], _read_csv("magnetics.csv")[1]
    failed: dict[str, str] = {}
    for r in specs:
        lot, grp = r["powder_lot_id"], r["preparation_group"]
        assert r["preparation_link_status"] in {"confirmed", "unconfirmed"} and lot == lot.strip() and grp == grp.strip() and {lot.lower(), grp.lower()}.isdisjoint(bad)
        assert (grp != "") if r["preparation_link_status"] == "confirmed" else (grp == "")
        if r["status"].startswith("failed_"):
            assert re.fullmatch(r"[a-z0-9_]+", r["failure_mode"]) and r["failure_root_cause"].strip()
            failed[r["specimen_id"]] = r["status"]
        else:
            assert r["failure_mode"] == r["failure_root_cause"] == ""
    for rows, ok_st, blank_cols, num_cols in ((dens, {"measured", "flagged_geometry_discrepancy"}, ["density_g_cm3"], SCHEMAS["density.csv"][1].split()),
                                              (mags, {"measured"}, ["field_basis", *SCHEMAS["magnetics.csv"][1].split()], SCHEMAS["magnetics.csv"][1].split())):
        pairs, seen_failed = {}, set()
        for r in rows:
            if r["specimen_id"] in failed:
                assert r["status"] == failed[r["specimen_id"]] and all(r[c] == "" for c in num_cols)
                seen_failed.add(r["specimen_id"])
            if r["status"] in ok_st:
                assert (rt := r["replicate_type"]) in REPLICATE_TYPES and (rt not in {"same_piece_repeat", "same_piece_stage_pair"} or r["piece_id"].strip())
                if rt == "same_piece_stage_pair":
                    pairs.setdefault((r["specimen_id"], r["piece_id"]), set()).add(r["stage"])
            else:
                assert r["replicate_type"] == "" and all(r[c] == "" for c in blank_cols)
        assert seen_failed == set(failed) and all(len(s) >= 2 for s in pairs.values())
    d_map, m_map = {r["measurement_id"]: r for r in dens}, {r["measurement_id"]: r for r in mags}
    assert d_map["D-850-02-AS"]["piece_id"] == d_map["D-850-02-A900"]["piece_id"] != "" and {d_map["D-850-02-AS"]["replicate_type"], d_map["D-850-02-A900"]["replicate_type"]} == {"same_piece_stage_pair"} and {d_map["D-850-02-AS"]["pairing"], d_map["D-850-02-A900"]["pairing"]} == {"paired_same_fragment"}
    assert all(m_map[k]["piece_id"] == "" and m_map[k]["replicate_type"] == "unconfirmed" and tag in m_map[k]["notes"] for k, tag in (("M-HIST-E-01", "E_1"), ("M-HIST-E-02", "E_2"), ("M-HIST-E-03", "E_3")))
    assert (m_map["M-HIST-DG11-3"]["piece_id"], m_map["M-HIST-DG11-3"]["stage"], m_map["M-HIST-DG11-3"]["replicate_type"]) == ("DG11-3-center-cube", "as_sintered", "unconfirmed")
    assert all(_req_f(m_map[k]["temperature_K"]) == 293.15 and "PFM" in m_map[k]["instrument"] for k in ("M-HIST-E-900", "M-HIST-E-900-520"))
    assert next((r["failure_mode"], r["failure_root_cause"]) for r in specs if r["specimen_id"] == "S-850-03") == ("oxidation_alpha_fe", "unconfirmed")


def test_predictions_contract() -> None:
    spec_status = {r["specimen_id"]: r["status"] for r in _read_csv("specimens.csv")[1]}
    measured_mags = [(m, _req_f(m["temperature_K"]) - 273.15) for m in _read_csv("magnetics.csv")[1] if m["status"] == "measured"]
    assert all(t_m > -273.15 for _, t_m in measured_mags)
    grid, versions = {}, {}
    for r in _read_csv("predictions.csv")[1]:
        q, ts = r["quantity"], r["predicted_at_utc"]
        assert r["stage"] == "after_900_520" and q in PRED_UNITS and r["unit"] == PRED_UNITS[q] and r["outcome_status"] in {"pending_measurement", "resolved_in_90pct_interval", "resolved_outside_90pct_interval"}
        assert r["model_description"] in PRED_MODELS and r["model_version_or_commit"].strip() and r["declared_assumptions"].strip() and versions.setdefault(r["model_description"], r["model_version_or_commit"]) == r["model_version_or_commit"]
        assert ts.endswith("Z") and "T" in ts and dt.datetime.fromisoformat(ts).tzinfo == dt.timezone.utc
        t_c, mean_v, sd_v, p05, p95 = (_req_f(r[c]) for c in SCHEMAS["predictions.csv"][1].split())
        assert -273.15 < t_c < 400 and sd_v > 0 and 0 <= p05 < p95 and mean_v > 0 and (not (r["magnetic_alignment"] == "isotropic" and q == "Br_T") or (mean_v < 1.0 and p95 < 1.1))
        assert (key := (r["specimen_id"], r["model_description"], q, t_c)) not in grid
        grid[key] = (mean_v, sd_v, p05, p95)
        # Br_T and BHmax_MGOe require internal field; Hci_kA_m (M = 0) also scores on applied field.
        obs = [v for m, t_m in measured_mags if _is_prediction_eligible(m, q) and m["specimen_id"] == r["specimen_id"] and m["stage"] == r["stage"] and (v := _f(m[q])) is not None
               and abs(t_m - t_c) <= 5]
        assert (not spec_status[r["specimen_id"]].startswith("failed_") and not obs) if r["outcome_status"] == "pending_measurement" else (obs and all(p05 <= v <= p95 for v in obs) == (r["outcome_status"] == "resolved_in_90pct_interval"))
    specs_pair, temps = ("S-850-01", "S-850-02"), (20.0, 90.0, 105.0)
    assert set(grid) == {(s, m, q, t) for s in specs_pair for m in PRED_MODELS for q in PRED_UNITS for t in temps}
    assert all(grid[(s, m, q, 20.0)][0] > grid[(s, m, q, 90.0)][0] > grid[(s, m, q, 105.0)][0] for s in specs_pair for m in PRED_MODELS for q in PRED_UNITS)
    assert all(grid[("S-850-01", m, q, t)] == grid[("S-850-02", m, q, t)] for m in PRED_MODELS for q in PRED_UNITS for t in temps)
    assert _is_internal_field_eligible({"field_basis": "internal_demag_corrected", "demag_N": "0.36"}) and _is_internal_field_eligible({"field_basis": "internal_direct", "demag_N": ""})
    assert _is_prediction_eligible({"field_basis": "applied", "demag_N": ""}, "Hci_kA_m")
    assert not any(_is_prediction_eligible({"field_basis": "applied", "demag_N": ""}, q) for q in ("Br_T", "BHmax_MGOe"))
    assert not any(_is_internal_field_eligible({"field_basis": fb, "demag_N": nd}) for fb, nd in (
        ("internal_demag_corrected", ""), ("internal_demag_corrected", "0"), ("internal_demag_corrected", "1"), ("internal_direct", "0"), ("internal_direct", "1"), ("applied", "0.36"), ("unspecified", "0.36"), ("", "")))


def test_curves_contract() -> None:
    mags = {r["measurement_id"]: r for r in _read_csv("magnetics.csv")[1]}
    curves = {p.relative_to(DATA_DIR).as_posix(): _read_csv(p.relative_to(DATA_DIR).as_posix()) for p in sorted((DATA_DIR / "curves").glob("*.csv"))}
    assert curves
    for header, rows in curves.values():
        _validate_curve_contract(header, rows, mags)
    # Verify minimal closed-circuit ASTM A977 curves (core columns only, blank demag_N, noisy points) pass contract
    a977_mags = {"M-A977": {"specimen_id": "S-850-01", "status": "measured", "field_basis": "internal_direct", "demag_N": "", "temperature_K": "293.15"}}
    a977_rows = [dict(zip(CURVE_CORE_COLS, v)) for v in (
        ("1", "M-A977", "S-850-01", "descending", "293.15", "0.0", "0.750"),
        ("2", "M-A977", "S-850-01", "descending", "293.15", "-10000.0", "0.751"),
        ("3", "M-A977", "S-850-01", "descending", "293.15", "-9950.0", "0.748"),
    )]
    _validate_curve_contract(list(CURVE_CORE_COLS), a977_rows, a977_mags)
    # DG11-3 local fixture checks
    header, curve = curves["curves/dg11_3_300k_descending.csv"]
    mag = mags["M-HIST-DG11-3"]
    assert header == list(CURVE_CORE_COLS + CURVE_OPT_COLS) and len(curve) == 1799 and mag["field_basis"] == "internal_demag_corrected"
    rho, n_d, mass_mg, t_mag = (_req_f(mag[c]) for c in ("density_g_cm3", "demag_N", "mass_mg", "temperature_K"))
    pts = []
    for r in curve:
        assert r["measurement_id"] == "M-HIST-DG11-3" and r["specimen_id"] == mag["specimen_id"] and r["branch"] == "descending"
        t_k, hi, jt, ha, mom, se = (_req_f(r[c]) for c in ("temperature_K", "H_internal_A_m", "J_T", "H_applied_kOe", "moment_emu", "moment_se_emu"))
        assert abs(t_k - t_mag) < 0.5 and se > 0
        jt_exact = 0.4 * math.pi * mom * rho / mass_mg
        assert r["J_T"] == f"{jt_exact:.6f}" and r["H_internal_A_m"] == f"{ha * KOE_TO_A_M - n_d * jt_exact / MU0:.2f}"
        pts.append((ha, hi, mom, jt))
    h_app, h_int, mom_vals, j_t = (list(col) for col in zip(*pts))
    assert all(a > b for seq in (h_app, h_int, mom_vals, j_t) for a, b in zip(seq, seq[1:]))
    assert abs(h_app[0] - _req_f(mag["field_max_kOe"])) < 0.02 and abs(h_app[-1] - _req_f(mag["field_min_kOe"])) < 0.02
    cross = [i for i in range(1, len(h_int)) if h_int[i - 1] >= 0.0 > h_int[i]]
    assert len(cross) == 1
    i0 = cross[0]
    j0 = j_t[i0 - 1] + (j_t[i0] - j_t[i0 - 1]) * (-h_int[i0 - 1]) / (h_int[i0] - h_int[i0 - 1])
    metrics = compute_curve_metrics([0.0, *h_int[i0:]], [j0, *j_t[i0:]])
    assert abs(metrics["jr_T"] - _req_f(mag["Br_T"])) < 0.003 and abs(metrics["hci_A_m"] / 1000.0 - _req_f(mag["Hci_kA_m"])) < 0.6
    assert abs(metrics["hci_kOe"] - _req_f(mag["Hci_kOe"])) < 0.01 and abs(metrics["bhmax_MGOe"] - _req_f(mag["BHmax_MGOe"])) < 0.01


def test_sps_kinetics() -> None:
    specs = {r["specimen_id"]: r for r in _read_csv("specimens.csv")[1]}
    sps = _read_csv("sps_kinetics.csv")[1]
    sps_by_id = {r["specimen_id"]: r for r in sps}
    assert SPS_PANEL_IDS.issubset(sps_by_id)
    assert {sid for sid in SPS_PANEL_IDS if sps_by_id[sid]["temp_channel_status"] == "absent_duplicated"} == {"S-750-03"}
    for r in sps:
        spec = specs[r["specimen_id"]]
        assert spec["cohort"] == "sps_panel"
        assert r["temp_channel_status"] in SPS_TEMP_STATUS and r["disp_channel_status"] in SPS_DISP_STATUS and r["pressure_channel_present"] == "false" and r["notes"].strip()
        assert all(re.fullmatch(r"\d+", r[c]) for c in ("log_duration_s", "compaction_onset_t_s", "compaction_duration_s"))
        dur, t_on, jump, c_dur = (_req_f(r[c]) for c in ("log_duration_s", "compaction_onset_t_s", "compaction_jump_mm", "compaction_duration_s"))
        assert dur > t_on + c_dur and t_on > 0 and c_dur > 0 and 0 < jump < 10
        if r["temp_channel_status"] == "absent_duplicated":
            assert all(r[c] == "" for c in SPS_TEMP_COLS)
            if spec["sps_pressure_mode"] == "cooling" and all(spec[c] for c in ("sps_T_peak_C", "sps_heating_rate_C_per_min", "sps_dwell_min")):
                assert t_on > (_req_f(spec["sps_T_peak_C"]) - 100.0) / _req_f(spec["sps_heating_rate_C_per_min"]) * 60.0 + 60.0 * _req_f(spec["sps_dwell_min"])
        else:
            assert re.fullmatch(r"\d+", r["dwell_duration_s"])
            heat, dwell_t, dwell_d, on_t, cool = (_req_f(r[c]) for c in SPS_TEMP_COLS)
            assert heat > 0 and dwell_t > 0 and 0 < dwell_d < dur and 0 < on_t <= dwell_t + 5.0 and cool > 0
            assert spec["sps_pressure_mode"] != "cooling" or t_on > (dwell_t - 100.0) / heat * 60.0 + dwell_d
            assert (not spec["sps_heating_rate_C_per_min"] or abs(heat - _req_f(spec["sps_heating_rate_C_per_min"])) < 1.0)
            assert (not spec["sps_T_peak_C"] or abs(dwell_t - _req_f(spec["sps_T_peak_C"])) < 5.0)
            assert (not spec["sps_dwell_min"] or abs(dwell_d - 60.0 * _req_f(spec["sps_dwell_min"])) <= 30.0)


def test_public_release_hygiene() -> None:
    files = ([REPO_ROOT / p for p in subprocess.check_output(["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]).decode().split("\0") if p]
             if (REPO_ROOT / ".git").exists() else [p for p in REPO_ROOT.rglob("*") if p.is_file() and not {".git", ".pytest_cache", "__pycache__"} & set(p.parts)])
    text_files = [p for p in sorted(set(files)) if p.is_file() and b"\x00" not in p.read_bytes()]
    assert len(text_files) >= 12
    for path in text_files:
        text = path.read_text(encoding="utf-8")
        for label, pat in HYGIENE_PATTERNS:
            assert not re.search(pat, text), f"{path.relative_to(REPO_ROOT).as_posix()} matched {label}"
    prose = re.split(r"(?m)^[ \t]*```.*$", (REPO_ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(prose) % 2 == 1 and all(":" not in re.sub(r"https?://\S+", "", c) for c in prose[::2]), "README.md prose colon or unclosed fence"
