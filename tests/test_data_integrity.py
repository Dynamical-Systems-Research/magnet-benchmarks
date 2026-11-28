"""Schema, relational integrity, physical bounds, and public hygiene tests for data/."""

from __future__ import annotations

import csv
import datetime as dt
import math
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
KOE_TO_KA_M = 1000.0 / (4.0 * math.pi)

# filename -> (ordered columns with primary key first, numeric columns)
SCHEMAS: dict[str, tuple[str, str]] = {
    "specimens.csv": ("specimen_id label cohort magnetic_alignment status failure_mode failure_root_cause powder_lot_id preparation_group preparation_link_status feedstock_d50_um degassing sps_T_peak_C sps_heating_rate_C_per_min sps_dwell_min sps_pressure_MPa sps_pressure_mode glovebox_o2_ppm anneal_history notes", "feedstock_d50_um sps_T_peak_C sps_heating_rate_C_per_min sps_dwell_min sps_pressure_MPa glovebox_o2_ppm"),
    "density.csv": ("measurement_id specimen_id label piece_id stage density_g_cm3 reported_td_pct td_reference_g_cm3 method pairing replicate_type diameter_mm thickness_mm mass_g ideal_cylinder_g_cm3 ideal_cylinder_diff_pct status notes", "density_g_cm3 reported_td_pct td_reference_g_cm3 diameter_mm thickness_mm mass_g ideal_cylinder_g_cm3 ideal_cylinder_diff_pct"),
    "magnetics.csv": ("measurement_id specimen_id piece_id stage replicate_type magnetic_alignment Br_T Br_kGs Hci_kA_m Hci_kOe BHmax_MGOe demag_N density_g_cm3 temperature_K field_min_kOe field_max_kOe instrument status notes", "Br_T Br_kGs Hci_kA_m Hci_kOe BHmax_MGOe demag_N density_g_cm3 temperature_K field_min_kOe field_max_kOe"),
    "microstructure.csv": ("measurement_id specimen_id stage surface_prep quantity value_min value_median value_max unit method status notes", "value_min value_median value_max"),
    "images.csv": ("image_id sha256 specimen_id stage instrument detector voltage_kV hfw_um magnification_x surface_prep summary", "voltage_kV hfw_um magnification_x"),
    "predictions.csv": ("prediction_id specimen_id stage magnetic_alignment temperature_C quantity pred_mean pred_sd pred_p05 pred_p95 unit model_description model_version_or_commit declared_assumptions predicted_at_utc outcome_status", "temperature_C pred_mean pred_sd pred_p05 pred_p95"),
    "sps_kinetics.csv": ("specimen_id label log_duration_s heating_rate_C_per_min dwell_T_median_C dwell_duration_s compaction_onset_t_s compaction_onset_T_C compaction_jump_mm compaction_duration_s initial_30s_cooling_rate_C_per_min temp_channel_status disp_channel_status pressure_channel_present notes", "log_duration_s heating_rate_C_per_min dwell_T_median_C dwell_duration_s compaction_onset_t_s compaction_onset_T_C compaction_jump_mm compaction_duration_s initial_30s_cooling_rate_C_per_min"),
    "curves/dg11_3_300k_descending.csv": ("point_index measurement_id specimen_id temperature_K H_applied_kOe moment_emu moment_se_emu H_internal_kOe J_T", "point_index temperature_K H_applied_kOe moment_emu moment_se_emu H_internal_kOe J_T"),
}
REPLICATE_TYPES = {"single_measurement", "same_piece_repeat", "same_piece_stage_pair", "same_body_section", "same_prep_body", "independent_prep", "unconfirmed"}
SPS_TEMP_STATUS = {"ocr_minor_flips", "ocr_dwell_flips", "ocr_dwell_and_cooling_flips", "absent_duplicated"}
SPS_DISP_STATUS = {"ocr_filtered", "ocr_filtered_zero_step"}
SPS_TEMP_COLS = ("heating_rate_C_per_min", "dwell_T_median_C", "dwell_duration_s", "compaction_onset_T_C", "initial_30s_cooling_rate_C_per_min")
PRED_UNITS = {"Br_T": "T", "Hci_kA_m": "kA/m", "BHmax_MGOe": "MGOe"}
PRED_MODELS = {"Direct empirical SPS model", "Structure-linked micromagnetic model"}
DEMAG_POS_RE = re.compile(r"\b(?:demag\w*[- ]corrected|demag\w*\s+correction\s+applied|internal[- ]field\s+corrected)\b", re.I)
DEMAG_NEG_RE = re.compile(
    r"(?<!from )(?<!from the )\bapplied[- ]field\b|\b(?:(?:without|no|not(?:\s+yet)?|partially)\s+(?:demag\w*|internal[- ]field)|not\s+corrected\s+for\s+demag\w*|uncorrected|geometry\s+only"
    r"|corrected\s+for\s+\w+\s+only|(?:demag\w*|internal[- ]field)[^.;,]*\bpending|(?:demag\w*|internal[- ]field)[^.;,()]*\b(?:not\s+(?:applied|corrected|calculated|performed|used)|omitted|skipped))\b", re.I)
HYGIENE_PATTERNS = (
    ("local_path", r"(?:/h" + r"ome/|/U" + r"sers/|/w" + r"orkspace/|C:\\U" + r"sers\\)"),
    ("gmail_hex_id", r"\b1[6-9a-fA-F][0-9a-fA-F]{14}\b"),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("currency", r"\$\d"),
    ("em_dash", chr(0x2014)),
)


def _read_csv(name: str) -> tuple[list[str], list[dict[str, str]]]:
    with (DATA_DIR / name).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows and all(len(r) == len(rows[0]) for r in rows[1:]), f"{name} has ragged rows"
    return rows[0], [dict(zip(rows[0], r)) for r in rows[1:]]


def _f(val: str) -> float | None:
    if not (s := val.strip()):
        return None
    assert math.isfinite(x := float(s)), f"Non-finite value: {val!r}"
    return x


def _req_f(val: str) -> float:
    assert (x := _f(val)) is not None, f"Missing numeric value: {val!r}"
    return x


def _is_demag_corrected(demag_n: float | None, notes: str) -> bool:
    return demag_n is not None and 0.0 < demag_n < 1.0 and bool(DEMAG_POS_RE.search(notes)) and not DEMAG_NEG_RE.search(notes)


def test_schemas_keys_and_joins() -> None:
    assert {p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*.csv")} == set(SCHEMAS)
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
        br_t, br_kg, hc_ka, hc_koe, bh, n_d, rho_m, t_k, fmin, fmax = (_f(r[c]) for c in SCHEMAS["magnetics.csv"][1].split())
        assert (br_t is None) == (br_kg is None) and (br_t is None or (br_t >= 0 and br_kg >= 0 and abs(br_t - 0.1 * br_kg) < 1e-3 and (r["magnetic_alignment"] != "isotropic" or br_t < 1.0)))
        assert (hc_ka is None) == (hc_koe is None) and (hc_ka is None or (hc_ka >= 0 and hc_koe >= 0 and abs(hc_ka - hc_koe * KOE_TO_KA_M) < 0.5))
        assert (bh is None or bh >= 0) and (n_d is None or 0 < n_d < 1) and (rho_m is None or 0 < rho_m < 8.5) and (fmin is None or fmax is None or fmin < fmax)
        assert (t_k is not None and t_k > 0) if r["status"] == "measured" else (t_k is None or t_k > 0)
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
                                              (mags, {"measured"}, SCHEMAS["magnetics.csv"][1].split(), SCHEMAS["magnetics.csv"][1].split())):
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
    assert (m_map["M-HIST-DG11-3"]["piece_id"], m_map["M-HIST-DG11-3"]["replicate_type"]) == ("DG11-3-center-cube", "unconfirmed") and next((r["failure_mode"], r["failure_root_cause"]) for r in specs if r["specimen_id"] == "S-850-03") == ("oxidation_alpha_fe", "unconfirmed")


def test_predictions_contract() -> None:
    spec_status = {r["specimen_id"]: r["status"] for r in _read_csv("specimens.csv")[1]}
    measured_mags = [(m, _req_f(m["temperature_K"]) - 273.15, _is_demag_corrected(_f(m["demag_N"]), m["notes"])) for m in _read_csv("magnetics.csv")[1] if m["status"] == "measured"]
    assert all(t_m > -273.15 for _, t_m, _ in measured_mags)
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
        needs_demag = "demagnetization-corrected" in r["declared_assumptions"].lower()
        obs = [v for m, t_m, has_demag in measured_mags if m["specimen_id"] == r["specimen_id"] and m["stage"] == r["stage"] and (v := _f(m[q])) is not None
               and ((15 <= t_m <= 28) if abs(t_c - 20) < 1e-6 else abs(t_m - t_c) <= 5) and (not needs_demag or has_demag)]  # room temp incl. 300 K
        assert (not spec_status[r["specimen_id"]].startswith("failed_") and not obs) if r["outcome_status"] == "pending_measurement" else (obs and all(p05 <= v <= p95 for v in obs) == (r["outcome_status"] == "resolved_in_90pct_interval"))
    specs_pair, temps = ("S-850-01", "S-850-02"), (20.0, 90.0, 105.0)
    assert set(grid) == {(s, m, q, t) for s in specs_pair for m in PRED_MODELS for q in PRED_UNITS for t in temps}
    assert all(grid[(s, m, q, 20.0)][0] > grid[(s, m, q, 90.0)][0] > grid[(s, m, q, 105.0)][0] for s in specs_pair for m in PRED_MODELS for q in PRED_UNITS)
    assert all(grid[("S-850-01", m, q, t)] == grid[("S-850-02", m, q, t)] for m in PRED_MODELS for q in PRED_UNITS for t in temps)
    assert _is_demag_corrected(0.36, "demagnetization-corrected from applied field") and _is_demag_corrected(0.36, "Internal field corrected with N=0.36")
    assert not any(_is_demag_corrected(0.36, s) for s in ("Internal field was not calculated.", "Correction to internal field pending; values reported against applied field.", "Demagnetization factor recorded for geometry only; loop uses applied field", "Not yet demagnetization-corrected.", "Demagnetization-corrected values pending.", "Internal field corrected for Br only. Hci reported in applied field."))


def _crossing(xs: list[float], ys: list[float]) -> float:
    hits = [y0 + (y1 - y0) * (-x0) / (x1 - x0) for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]) if x0 >= 0 > x1]
    assert len(hits) == 1
    return hits[0]


def test_curves_and_sps_kinetics() -> None:
    mags, specs = {r["measurement_id"]: r for r in _read_csv("magnetics.csv")[1]}, {r["specimen_id"]: r for r in _read_csv("specimens.csv")[1]}
    curve, mag = _read_csv("curves/dg11_3_300k_descending.csv")[1], mags["M-HIST-DG11-3"]
    rho, n_d, t_mag, mass_mg = _req_f(mag["density_g_cm3"]), _req_f(mag["demag_N"]), _req_f(mag["temperature_K"]), 30.98
    assert "30.98 mg" in mag["notes"] and "data/curves/dg11_3_300k_descending.csv" in mag["notes"] and len(curve) == 1799 and [r["point_index"] for r in curve] == [str(i) for i in range(1, 1800)]
    pts = []
    for r in curve:
        assert r["measurement_id"] == "M-HIST-DG11-3" and r["specimen_id"] == mag["specimen_id"]
        t_k, ha, m, se, hi, jt = (_req_f(r[c]) for c in ("temperature_K", "H_applied_kOe", "moment_emu", "moment_se_emu", "H_internal_kOe", "J_T"))
        assert abs(t_k - t_mag) < 0.5 and se > 0 and abs(jt - 0.4 * math.pi * m * rho / mass_mg) < 2e-6 and abs(hi - (ha - 10.0 * n_d * jt)) < 3e-6
        pts.append((ha, hi, m, jt))
    h_app, h_int, mom, j_t = (list(col) for col in zip(*pts))
    assert all(a > b for seq in (h_app, h_int, mom, j_t) for a, b in zip(seq, seq[1:]))
    assert abs(h_app[0] - _req_f(mag["field_max_kOe"])) < 0.02 and abs(h_app[-1] - _req_f(mag["field_min_kOe"])) < 0.02
    br, hci = _crossing(h_int, j_t), -_crossing(j_t, h_int)
    bhmax = max(-h * (h + 10.0 * j) for h, j in zip(h_int, j_t) if h <= 0 and h + 10.0 * j >= 0)
    assert (m_br := re.search(r"interpolated Br=([0-9.]+) T", mag["notes"])) is not None and abs(br - float(m_br.group(1))) < 5e-4
    assert abs(br - _req_f(mag["Br_T"])) < 0.003 and abs(hci - _req_f(mag["Hci_kOe"])) < 0.01 and abs(bhmax - _req_f(mag["BHmax_MGOe"])) < 0.01
    sps = _read_csv("sps_kinetics.csv")[1]
    assert [r["specimen_id"] for r in sps] == ["S-750-01", "S-750-02", "S-750-03", "S-800-01", "S-800-02", "S-800-03"]
    assert {r["specimen_id"] for r in sps if r["disp_channel_status"] == "ocr_filtered_zero_step"} == {"S-750-01", "S-750-02", "S-800-02"}
    assert {r["specimen_id"]: r["temp_channel_status"] for r in sps} == {"S-750-01": "ocr_minor_flips", "S-750-02": "ocr_dwell_and_cooling_flips", "S-750-03": "absent_duplicated", "S-800-01": "ocr_dwell_and_cooling_flips", "S-800-02": "ocr_dwell_flips", "S-800-03": "ocr_dwell_and_cooling_flips"}
    for r in sps:
        sid, spec = r["specimen_id"], specs[r["specimen_id"]]
        assert r["temp_channel_status"] in SPS_TEMP_STATUS and r["disp_channel_status"] in SPS_DISP_STATUS and r["pressure_channel_present"] == "false" and r["notes"].strip() and all(re.fullmatch(r"\d+", r[c]) for c in ("log_duration_s", "compaction_onset_t_s", "compaction_duration_s"))
        dur, t_on, jump, c_dur = (_req_f(r[c]) for c in ("log_duration_s", "compaction_onset_t_s", "compaction_jump_mm", "compaction_duration_s"))
        m_j = re.search(r"compaction jump \+([0-9.]+) mm", spec["notes"])
        assert dur > t_on + c_dur > 4000 and 0.5 < jump < 2.0 and 5 <= c_dur <= 60 and ((m_j is not None and abs(jump - float(m_j.group(1))) < 1e-6) if sid in {"S-750-03", "S-800-02"} else m_j is None)
        if r["temp_channel_status"] == "absent_duplicated":
            assert sid == "S-750-03" and all(r[c] == "" for c in SPS_TEMP_COLS)
        else:
            assert sid != "S-750-03" and re.fullmatch(r"\d+", r["dwell_duration_s"])
            heat, dwell_t, dwell_d, on_t, cool = (_req_f(r[c]) for c in SPS_TEMP_COLS)
            assert abs(heat - _req_f(spec["sps_heating_rate_C_per_min"])) < 1.0 and abs(dwell_t - _req_f(spec["sps_T_peak_C"])) < 5.0 and abs(dwell_d - 60.0 * _req_f(spec["sps_dwell_min"])) <= 30.0
            m_c = re.search(r"initial 30 s cooling ~([0-9.]+) C/min", spec["notes"])
            assert dwell_t - 20.0 < on_t <= dwell_t + 2.0 and 100.0 < cool < 260.0 and ((m_c is not None and round(cool) == int(m_c.group(1))) if sid != "S-800-02" else m_c is None)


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
