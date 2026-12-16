"""Verification tests for the open Cornell MPMS-3 blind validation and December analysis release."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib

from magnet_benchmarks.curves import compute_curve_metrics

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data/raw/cornell_mpms3"
CURVE_DIR = REPO_ROOT / "data/curves"
VAL_CORNELL = REPO_ROOT / "validation/cornell"
VAL_DEC = REPO_ROOT / "validation/december_analysis"


def test_cornell_raw_checksums_and_scorecard_parity() -> None:
    sums_lines = [
        ln.strip()
        for ln in (RAW_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(sums_lines) == 6
    expected_hashes: dict[str, str] = {}
    for ln in sums_lines:
        digest, fname = ln.split()
        raw_file = RAW_DIR / fname
        assert raw_file.is_file()
        assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == digest
        expected_hashes[fname] = digest

    scorecard = json.loads((VAL_CORNELL / "cornell_scorecard.json").read_text(encoding="utf-8"))
    assert len(scorecard["loops"]) == 6
    assert abs(scorecard["summary"]["mae_hci_all_kOe"]["direct"] - 0.283) < 0.002
    assert abs(scorecard["summary"]["mae_hci_all_kOe"]["linked"] - 0.481) < 0.002
    assert abs(scorecard["summary"]["delta_lpd"] - 2.026) < 0.002
    assert scorecard["summary"]["final_verdict"] == "neither_favored"

    for lp in scorecard["loops"]:
        assert expected_hashes[lp["source_file"]] == lp["source_sha256"]
        sid = lp["specimen_id"]
        tk = int(round(lp["temperature_K"]))
        mid = f"M-{sid[2:]}-{tk}K"
        cpath = CURVE_DIR / f"{mid.lower().replace('-', '_')}_descending.csv"
        assert cpath.is_file()
        with cpath.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        h_int = [float(r["H_internal_A_m"]) for r in rows]
        j_t = [float(r["J_T"]) for r in rows]
        cross = [i for i in range(1, len(h_int)) if h_int[i - 1] >= 0.0 > h_int[i]]
        assert len(cross) == 1
        i0 = cross[0]
        j0 = j_t[i0 - 1] + (j_t[i0] - j_t[i0 - 1]) * (-h_int[i0 - 1]) / (h_int[i0] - h_int[i0 - 1])
        metrics = compute_curve_metrics([0.0, *h_int[i0:]], [j0, *j_t[i0:]])
        assert abs(metrics["hci_kOe"] - lp["hci_kOe_int"]) < 0.015
        assert abs(metrics["jr_T"] - lp["br_T_int"]) < 0.003
        assert abs(metrics["bhmax_MGOe"] - lp["bhmax_MGOe_int"]) < 0.03


def test_frozen_protocol_and_december_tables_present() -> None:
    tpl = VAL_CORNELL / "PRE_REGISTERED_VERDICT_TEMPLATES.md"
    assert hashlib.sha256(tpl.read_bytes()).hexdigest() == "41dce313a423f1358a7a64824d6b72fdc05375cfb9091cc74278a7b79945dee3"
    assert (VAL_CORNELL / "ingest_parser_patch_dec10.diff").is_file()
    assert (VAL_CORNELL / "ingest_cornell_mpms3.py").is_file()

    expected_dec = (
        "stage_progression_4um_20261204.csv",
        "postfreeze_crossed_matrix_20261205.csv",
        "unrun_route_stress_test_20261205.csv",
        "rq3_grain_survival_20261205.csv",
        "rq3_ndox_crossover_20261205.csv",
        "rq4_planning_accounting_20261205.csv",
        "rq2_variance_budget_20261205.csv",
    )
    for name in expected_dec:
        p = VAL_DEC / name
        assert p.is_file() and p.stat().st_size > 1000
    with (VAL_DEC / "postfreeze_crossed_matrix_20261205.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 472
