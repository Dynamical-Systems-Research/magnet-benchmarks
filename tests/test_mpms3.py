"""Verification tests for the open MPMS-3 blind validation and December analysis release."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

from magnet_benchmarks.curves import compute_curve_metrics

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data/raw/mpms3"
CURVE_DIR = REPO_ROOT / "data/curves"
VAL_MPMS3 = REPO_ROOT / "validation/mpms3"
VAL_DEC = REPO_ROOT / "validation/december_analysis"


def test_mpms3_raw_checksums_and_scorecard_parity() -> None:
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

    scorecard = json.loads((VAL_MPMS3 / "scorecard.json").read_text(encoding="utf-8"))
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


def _reduce(script, output, predictions=None):
    args = [sys.executable, str(script), "--out-dir", str(output)]
    if predictions is not None:
        args.extend(["--predictions", str(predictions)])
    for n, specimen in [(7, "S-850-01"), (8, "S-850-02")]:
        for kelvin, celsius in [(293, 20), (363, 90), (378, 105)]:
            raw, = RAW_DIR.glob(f"Sample{n}_MvH_{kelvin}K*.dat")
            args.extend(["--dat", str(raw), "--specimen", specimen, "--temp-c", str(celsius)])
    subprocess.run(args, check=True)


def test_full_reduction_matches_published_scorecard(tmp_path: pathlib.Path) -> None:
    """Run the maintained CLI from the instrument files, including the density sweep."""
    _reduce(VAL_MPMS3 / "ingest.py", tmp_path)
    assert json.loads((tmp_path / "scorecard.json").read_text()) == json.loads((VAL_MPMS3 / "scorecard.json").read_text())


def test_frozen_protocol_and_december_tables_present() -> None:
    tpl = VAL_MPMS3 / "PRE_REGISTERED_VERDICT_TEMPLATES.md"
    assert hashlib.sha256(tpl.read_bytes()).hexdigest() == "41dce313a423f1358a7a64824d6b72fdc05375cfb9091cc74278a7b79945dee3"
    assert (VAL_MPMS3 / "ingest_parser_patch_dec10.diff").is_file()
    assert (VAL_MPMS3 / "ingest.py").is_file()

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

def test_portable_pre_and_post_patch(tmp_path):
    """Recover both historical reductions from the public portable source."""
    if not (REPO_ROOT / ".git").exists() or not all(map(shutil.which, ("git", "patch"))):
        pytest.skip("requires Git checkout with historical tags and patch")

    def tagged(ref, name, digest):
        git = ["git", "-C", str(REPO_ROOT)]
        if subprocess.run([*git, "rev-parse", "--verify", "--quiet", ref.split(":")[0]], stdout=subprocess.DEVNULL).returncode:
            pytest.skip(f"missing historical tag for {ref}")
        path = tmp_path / name
        path.write_bytes(subprocess.check_output([*git, "show", ref]))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        return path

    predictions = tagged("pre-cornell-freeze-20261128:data/predictions.csv", "predictions.csv",
                         "9225e85c05a981e2542ff6c31d89996b62473325f4a050d46174894ad4cea7af")
    after = tagged("v1.0.0:validation/cornell/ingest_cornell_mpms3.py", "after.py",
                   "bae3c9fd2d2d52c76d88f2ccb56d8f59f4934d47848a81170c89b9ec67f84170")
    before = tmp_path / "before.py"
    subprocess.run(["patch", "--batch", "--fuzz=0", "-R", "-o", str(before), str(after)],
                   input=(VAL_MPMS3 / "ingest_parser_patch_dec10.diff").read_bytes(), check=True)
    assert hashlib.sha256(before.read_bytes()).hexdigest() == "0c21c4927158a7b55b5a4d3328c67fcb8655ac44db5a18904c328ba248a470cd"
    for script in (before, after):
        _reduce(script, tmp_path / script.stem, predictions)
    old = json.loads((tmp_path / "before/cornell_scorecard.json").read_text())
    new = (tmp_path / "after/cornell_scorecard.json").read_bytes()
    assert new == (VAL_MPMS3 / "scorecard.json").read_bytes()
    assert old["summary"]["final_verdict"] == "bench_nuisance"
    old_h = [row["hci_kOe_int"] for row in old["loops"]]
    new_h = [row["hci_kOe_int"] for row in json.loads(new)["loops"]]
    assert (old_h[0], new_h[0]) == (48.63, 8.813)
    assert old_h[1:] == new_h[1:]
