"""Plumbing, boundary, hash-verification, typed-rebuilder, and grading tests for sealed.py.

All fixtures here are synthetic real_plumbing fixtures generated inside tmp_path (outside git);
no real physical datasets are stored inside this repository.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from investigation_env.miner import package_mined_cases
from investigation_env.sealed import (
    assert_sealed_output_safe,
    grade_sealed_campaign,
    load_sealed_campaigns,
    stage_sealed_campaign,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _build_plumbing_campaign(
    root: Path,
    *,
    campaign_id: str,
    grader_kind: str,
) -> tuple[Path, dict[str, float]]:
    cdir = root / campaign_id
    cdir.mkdir(parents=True, exist_ok=True)

    train_csv = (
        "sample_id,timestamp_s,channel_v,mode\n"
        "LAB-RAW-001,1700000100.0,1.25,nominal\n"
        "LAB-RAW-002,1700000112.5,2.50,stressed\n"
        "LAB-RAW-003,1700000125.0,3.75,nominal\n"
    ).encode("utf-8")
    queries_csv = (
        "query_id,channel_v\n"
        "PRIVATE-UNIT-A,1.50\n"
        "PRIVATE-UNIT-B,2.50\n"
        "PRIVATE-UNIT-C,3.50\n"
    ).encode("utf-8")
    truth_csv = (
        "query_id,y_true\n"
        "PRIVATE-UNIT-A,10.0\n"
        "PRIVATE-UNIT-B,20.0\n"
        "PRIVATE-UNIT-C,30.0\n"
    ).encode("utf-8")

    (cdir / "train_raw.csv").write_bytes(train_csv)
    (cdir / "queries_raw.csv").write_bytes(queries_csv)
    (cdir / "truth_heldout.csv").write_bytes(truth_csv)

    tolerances: dict[str, float] = (
        {"winkler_ref": 3.0, "naive_is": 20.0, "cov90_min": 0.66}
        if grader_kind == "interval_forecast"
        else {"atol": 0.05, "rtol": 0.02, "min_match_frac": 1.0}
    )

    manifest: dict[str, Any] = {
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
        "split_sha256": {
            "train_raw.csv": _sha256(train_csv),
            "queries_raw.csv": _sha256(queries_csv),
            "truth_heldout.csv": _sha256(truth_csv),
        },
        "id_salt": "plumbing-test-salt-2026",
        "tolerances": tolerances,
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return cdir, {"PRIVATE-UNIT-A": 10.0, "PRIVATE-UNIT-B": 20.0, "PRIVATE-UNIT-C": 30.0}


def test_sealed_unavailable_and_git_repo_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVESTIGATION_ENV_SEALED_REAL_DIR", raising=False)
    res = load_sealed_campaigns()
    assert res["status"] == "UNAVAILABLE" and res["campaigns"] == {}

    fake_repo = tmp_path / "fake_git"
    (fake_repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git repository"):
        load_sealed_campaigns(fake_repo / "sealed_data")
    with pytest.raises(ValueError, match="inside a git repository"):
        assert_sealed_output_safe(fake_repo / "runs" / "out.jsonl")


def test_sealed_typed_rebuilder_hash_and_column_guards(tmp_path: Path) -> None:
    sealed_root = tmp_path / "external_sealed"
    cdir, _ = _build_plumbing_campaign(sealed_root, campaign_id="bench_alpha", grader_kind="interval_forecast")

    loaded = load_sealed_campaigns(sealed_root)
    assert loaded["status"] == "AVAILABLE"
    assert "sealed/bench_alpha" in loaded["campaigns"]

    work = tmp_path / "work_alpha"
    prompt, truth = stage_sealed_campaign(cdir, work)
    assert "bench_alpha" in prompt
    assert not (work / "inputs" / "truth_heldout.csv").exists()

    # Raw lab identifiers and epoch timestamps must be stripped/remapped
    train_txt = (work / "inputs" / "train.csv").read_text(encoding="utf-8")
    queries_txt = (work / "inputs" / "queries.csv").read_text(encoding="utf-8")
    for raw_tok in ("LAB-RAW-001", "PRIVATE-UNIT-A", "1700000100"):
        assert raw_tok not in train_txt and raw_tok not in queries_txt
    rows = list(csv.DictReader(io.StringIO(train_txt)))
    assert float(rows[0]["timestamp_s"]) == 0.0
    assert abs(float(rows[1]["timestamp_s"]) - 12.5) < 1e-6

    # Hash tamper fails closed
    (cdir / "train_raw.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_sealed_campaign(cdir, tmp_path / "work_tamper")

    # Unknown column fails closed even when manifest hash is updated
    bad_dir, _ = _build_plumbing_campaign(sealed_root, campaign_id="bench_bad_col", grader_kind="scalar_prediction")
    extra_csv = (
        "sample_id,timestamp_s,channel_v,mode,operator_note\n"
        "LAB-RAW-001,10.0,1.0,nominal,secret_partner\n"
    ).encode("utf-8")
    (bad_dir / "train_raw.csv").write_bytes(extra_csv)
    man = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
    man["split_sha256"]["train_raw.csv"] = _sha256(extra_csv)
    (bad_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError, match="Column schema mismatch"):
        stage_sealed_campaign(bad_dir, tmp_path / "work_bad_col")


def test_sealed_interval_and_scalar_grading_plus_miner_block(tmp_path: Path) -> None:
    sealed_root = tmp_path / "external_sealed"

    # 1. Interval forecast campaign
    c_int, _ = _build_plumbing_campaign(sealed_root, campaign_id="bench_int", grader_kind="interval_forecast")
    w_int = tmp_path / "w_int"
    _, tr_int = stage_sealed_campaign(c_int, w_int)
    rows_ok = [
        {"query_id": qid, "p05": val - 0.5, "p50": val, "p95": val + 0.5}
        for qid, val in tr_int["target_y"].items()
    ]
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=["query_id", "p05", "p50", "p95"])
    wr.writeheader()
    wr.writerows(rows_ok)
    (w_int / "outputs" / "forecasts.csv").write_text(buf.getvalue(), encoding="utf-8")
    g_ok = grade_sealed_campaign(w_int / "outputs", tr_int)
    assert g_ok["score"] == 1.0 and g_ok["passed"] is True

    # Presentation invariance (reversed rows and columns)
    buf_rev = io.StringIO()
    wr_rev = csv.DictWriter(buf_rev, fieldnames=["p95", "p50", "p05", "query_id"])
    wr_rev.writeheader()
    wr_rev.writerows(reversed(rows_ok))
    (w_int / "outputs" / "forecasts.csv").write_text(buf_rev.getvalue(), encoding="utf-8")
    g_rev = grade_sealed_campaign(w_int / "outputs", tr_int)
    assert abs(g_rev["score"] - g_ok["score"]) <= 0.01

    # Naive constant forecast fails
    buf_bad = io.StringIO()
    wr_bad = csv.DictWriter(buf_bad, fieldnames=["query_id", "p05", "p50", "p95"])
    wr_bad.writeheader()
    wr_bad.writerows([{"query_id": qid, "p05": 0.0, "p50": 1.0, "p95": 2.0} for qid in tr_int["target_y"]])
    (w_int / "outputs" / "forecasts.csv").write_text(buf_bad.getvalue(), encoding="utf-8")
    g_bad = grade_sealed_campaign(w_int / "outputs", tr_int)
    assert g_bad["score"] == 0.0 and g_bad["passed"] is False

    # 2. Scalar prediction campaign
    c_sc, _ = _build_plumbing_campaign(sealed_root, campaign_id="bench_scalar", grader_kind="scalar_prediction")
    w_sc = tmp_path / "w_sc"
    _, tr_sc = stage_sealed_campaign(c_sc, w_sc)
    (w_sc / "outputs" / "predictions.json").write_text(json.dumps({"predictions": tr_sc["target_y"]}), encoding="utf-8")
    gs_ok = grade_sealed_campaign(w_sc / "outputs", tr_sc)
    assert gs_ok["score"] == 1.0 and gs_ok["passed"] is True

    # Duplicate JSON keys rejected
    q0 = next(iter(tr_sc["target_y"]))
    (w_sc / "outputs" / "predictions.json").write_text(
        f'{{"predictions": {{"{q0}": 0.0, "{q0}": 10.0}}}}',
        encoding="utf-8",
    )
    gs_dup = grade_sealed_campaign(w_sc / "outputs", tr_sc)
    assert gs_dup["score"] == 0.0 and "invalid_predictions_json" in gs_dup["hard_fails"]

    # 3. Miner packager refuses sealed/ tasks
    fake_manifest = {
        "goldilocks": [
            {
                "task": "sealed/bench_int",
                "style": "A",
                "seed": 0,
                "pass_example": {"outputs_snapshot": str(w_int / "outputs")},
                "fail_example": {"outputs_snapshot": str(w_int / "outputs")},
            }
        ]
    }
    pkg = package_mined_cases(fake_manifest, tmp_path / "pkg_out", visibility="sealed", sandbox_mode="local")
    assert pkg["n_admitted"] == 0 and pkg["rejected"][0]["reason"] == "sealed_eval_blocked"
