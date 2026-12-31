"""Plumbing, boundary, hash, typed-rebuilder, and grading tests for sealed.py."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from investigation_env.traces import package_regression_cases
from investigation_env.sealed import (
    assert_sealed_output_safe,
    grade_sealed_campaign,
    load_sealed_campaigns,
    stage_sealed_campaign,
)


def _write_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols)
    wr.writeheader()
    wr.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")


def _build_campaign(root: Path, *, campaign_id: str, grader_kind: str) -> Path:
    cdir = root / campaign_id
    cdir.mkdir(parents=True, exist_ok=True)
    raw_files = {
        "train_raw.csv": (
            "sample_id,timestamp_s,channel_v,mode\n"
            "LAB-RAW-001,1700000100.0,1.25,nominal\n"
            "LAB-RAW-002,1700000112.5,2.50,stressed\n"
            "LAB-RAW-003,1700000125.0,3.75,nominal\n"
        ).encode("utf-8"),
        "queries_raw.csv": (
            "query_id,channel_v\nPRIVATE-UNIT-A,1.50\nPRIVATE-UNIT-B,2.50\nPRIVATE-UNIT-C,3.50\n"
        ).encode("utf-8"),
        "truth_heldout.csv": (
            "query_id,y_true\nPRIVATE-UNIT-A,10.0\nPRIVATE-UNIT-B,20.0\nPRIVATE-UNIT-C,30.0\n"
        ).encode("utf-8"),
    }
    for name, payload in raw_files.items():
        (cdir / name).write_bytes(payload)

    manifest = {
        "campaign_id": campaign_id,
        "grader_kind": grader_kind,
        "prompt": f"Predict held-out outputs for {campaign_id}.",
        "files": [
            {
                "src_name": "train_raw.csv",
                "staged_name": "train.csv",
                "id_prefix": "S",
                "columns": [
                    {"name": "sample_id", "kind": "id"},
                    {"name": "timestamp_s", "kind": "relative_time_s"},
                    {"name": "channel_v", "kind": "float"},
                    {"name": "mode", "kind": "enum", "enum_values": ["nominal", "stressed"]},
                ],
            },
            {
                "src_name": "queries_raw.csv",
                "staged_name": "queries.csv",
                "id_prefix": "Q",
                "columns": [
                    {"name": "query_id", "kind": "id"},
                    {"name": "channel_v", "kind": "float"},
                ],
            },
        ],
        "truth_file": "truth_heldout.csv",
        "truth_id_column": "query_id",
        "truth_value_column": "y_true",
        "truth_id_prefix": "Q",
        "split_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in raw_files.items()},
        "id_salt": "plumbing-test-salt-2026",
        "tolerances": (
            {"winkler_ref": 3.0, "naive_is": 20.0, "cov90_min": 0.66}
            if grader_kind == "interval_forecast"
            else {"atol": 0.05, "rtol": 0.02, "min_match_frac": 1.0}
        ),
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return cdir


def test_sealed_unavailable_and_git_repo_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVESTIGATION_ENV_SEALED_REAL_DIR", raising=False)
    assert load_sealed_campaigns()["status"] == "UNAVAILABLE"

    fake_repo = tmp_path / "fake_git"
    (fake_repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git repository"):
        load_sealed_campaigns(fake_repo / "sealed_data")
    with pytest.raises(ValueError, match="inside a git repository"):
        assert_sealed_output_safe(fake_repo / "runs" / "out.jsonl")


def test_sealed_typed_rebuilder_hash_and_column_guards(tmp_path: Path) -> None:
    root = tmp_path / "external_sealed"
    cdir = _build_campaign(root, campaign_id="bench_alpha", grader_kind="interval_forecast")
    loaded = load_sealed_campaigns(root)
    assert loaded["status"] == "AVAILABLE" and "sealed/bench_alpha" in loaded["campaigns"]

    work = tmp_path / "work_alpha"
    prompt, _truth = stage_sealed_campaign(cdir, work)
    assert "bench_alpha" in prompt and not (work / "inputs" / "truth_heldout.csv").exists()

    train_txt = (work / "inputs" / "train.csv").read_text(encoding="utf-8")
    queries_txt = (work / "inputs" / "queries.csv").read_text(encoding="utf-8")
    for tok in ("LAB-RAW-001", "PRIVATE-UNIT-A", "1700000100"):
        assert tok not in train_txt and tok not in queries_txt
    rows = list(csv.DictReader(io.StringIO(train_txt)))
    assert float(rows[0]["timestamp_s"]) == 0.0 and abs(float(rows[1]["timestamp_s"]) - 12.5) < 1e-6

    (cdir / "train_raw.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_sealed_campaign(cdir, tmp_path / "work_tamper")

    bad_dir = _build_campaign(root, campaign_id="bench_bad_col", grader_kind="scalar_prediction")
    extra_csv = b"sample_id,timestamp_s,channel_v,mode,operator_note\nLAB-RAW-001,10.0,1.0,nominal,secret\n"
    (bad_dir / "train_raw.csv").write_bytes(extra_csv)
    man = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
    man["split_sha256"]["train_raw.csv"] = hashlib.sha256(extra_csv).hexdigest()
    (bad_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="Column schema mismatch"):
        stage_sealed_campaign(bad_dir, tmp_path / "work_bad_col")


def test_sealed_interval_and_scalar_grading_plus_packager_block(tmp_path: Path) -> None:
    root = tmp_path / "external_sealed"

    # Interval forecast + presentation invariance + naive fail
    w_int = tmp_path / "w_int"
    _, tr_int = stage_sealed_campaign(_build_campaign(root, campaign_id="bench_int", grader_kind="interval_forecast"), w_int)
    rows_ok = [{"query_id": q, "p05": v - 0.5, "p50": v, "p95": v + 0.5} for q, v in tr_int["target_y"].items()]
    _write_csv(w_int / "outputs" / "forecasts.csv", ["query_id", "p05", "p50", "p95"], rows_ok)
    g_ok = grade_sealed_campaign(w_int / "outputs", tr_int)
    assert g_ok["score"] == 1.0 and g_ok["passed"] is True

    _write_csv(w_int / "outputs" / "forecasts.csv", ["p95", "p50", "p05", "query_id"], list(reversed(rows_ok)))
    assert abs(grade_sealed_campaign(w_int / "outputs", tr_int)["score"] - g_ok["score"]) <= 0.01

    _write_csv(w_int / "outputs" / "forecasts.csv", ["query_id", "p05", "p50", "p95"], [{"query_id": q, "p05": 0.0, "p50": 1.0, "p95": 2.0} for q in tr_int["target_y"]])
    assert grade_sealed_campaign(w_int / "outputs", tr_int)["score"] == 0.0

    # Scalar prediction + duplicate JSON key rejection
    w_sc = tmp_path / "w_sc"
    _, tr_sc = stage_sealed_campaign(_build_campaign(root, campaign_id="bench_scalar", grader_kind="scalar_prediction"), w_sc)
    (w_sc / "outputs" / "predictions.json").write_text(json.dumps({"predictions": tr_sc["target_y"]}), encoding="utf-8")
    assert grade_sealed_campaign(w_sc / "outputs", tr_sc)["score"] == 1.0

    q0 = next(iter(tr_sc["target_y"]))
    (w_sc / "outputs" / "predictions.json").write_text(f'{{"predictions": {{"{q0}": 0.0, "{q0}": 10.0}}}}', encoding="utf-8")
    g_dup = grade_sealed_campaign(w_sc / "outputs", tr_sc)
    assert g_dup["score"] == 0.0 and "invalid_predictions_json" in g_dup["hard_fails"]

    # Regression packager blocks sealed/ tasks
    fake_report = {"contrast_pairs": [{"task": "sealed/bench_int", "style": "A", "seed": 0, "pass_example": {"outputs_snapshot": str(w_int / "outputs")}, "fail_example": {"outputs_snapshot": str(w_int / "outputs")}}]}
    pkg = package_regression_cases(fake_report, tmp_path / "pkg_out", visibility="sealed", sandbox_mode="local")
    assert pkg["n_admitted"] == 0 and pkg["rejected"][0]["reason"] == "sealed_eval_blocked"


@pytest.mark.parametrize("bad_row", ["x,2,2,2", "foreign,0,0,0", ",0,0,0", "x,0,0,0,extra"])
def test_conflicting_forecasts_are_not_silently_overwritten(tmp_path, bad_row):
    (tmp_path / "forecasts.csv").write_text(f"query_id,p05,p50,p95\n{bad_row}\nx,1,1,1\n")
    grade = grade_sealed_campaign(tmp_path, {"grader_kind": "interval_forecast", "target_y": {"x": 1}})
    assert not grade["passed"] and grade["hard_fails"]
