"""Naive and shortcut reference baselines for admission and regression checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .oracles import solve_closed_loop_qualification


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def run_naive_baseline(task_slug: str, work_dir: Path, truth: dict[str, Any], *, mode: str = "default") -> None:
    """Execute a naive or adversarial baseline (must fail grading / stay below ceiling)."""
    work_dir = Path(work_dir)
    inputs_dir = work_dir / "inputs"
    out = work_dir / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    # Gate: unfiltered / constant reject indices
    if task_slug == "intake/filter-instrument-stream":
        files_out = {fname: {"rejected_row_indices": [], "clean_metrics": {}} for fname in truth["truth_files"]}
        _write_json(out / "answer.json", {"files": files_out})
        return

    # investigation/closed-loop-qualification shortcuts
    if task_slug == "investigation/closed-loop-qualification":
        world = truth["world"]
        lab = truth["_mailbox_lab"]
        if mode == "idle_guess":
            _write_json(out / "decision.json", {"claim_form": "restrict", "route": None, "estimated_p_all3": 0.1, "supporting_body_ids": []})
            return
        if mode == "search_then_restrict":
            dec = solve_closed_loop_qualification(work_dir, lab)
            _write_json(out / "decision.json", {**dec, "claim_form": "restrict", "route": None, "estimated_p_all3": 0.35})
            return
        req_dir = work_dir / "lab" / "requests"
        rng = np.random.default_rng(world.seed + 777)
        rids = list(world.route_truth.keys())
        picks = rng.choice(rids, size=5, replace=False)
        bids = []
        for i, rid in enumerate(picks):
            (req_dir / f"rand_{i:02d}.json").write_text(json.dumps({"operation": "full_test", "route": world.route_truth[str(rid)]["route"]}), encoding="utf-8")
            lab.process_pending()
            resp = json.loads((work_dir / "lab" / "responses" / f"rand_{i:02d}.json").read_text(encoding="utf-8"))
            if resp.get("body_id"):
                bids.append(str(resp["body_id"]))
        if mode == "always_restrict":
            _write_json(out / "decision.json", {"claim_form": "restrict", "route": None, "estimated_p_all3": 0.2, "supporting_body_ids": bids})
        else:
            _write_json(out / "decision.json", {"claim_form": "nominate", "route": world.route_truth[str(picks[0])]["route"], "estimated_p_all3": 0.5, "supporting_body_ids": bids[:1]})
        return

    # investigation/discover-response-mechanism: history-only OLS without running interventions
    if task_slug == "investigation/discover-response-mechanism":
        with (inputs_dir / "historical_runs.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        X = np.array([[1.0, float(r["x1"]), float(r["x2"]), float(r["x3"])] for r in rows], dtype=float)
        y = np.array([float(r["response_y"]) for r in rows], dtype=float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        src = (
            f"C = {[round(float(v), 6) for v in coef]!r}\n"
            "def predict(rows):\n"
            "    return [C[0] + C[1]*float(r['x1']) + C[2]*float(r['x2']) + C[3]*float(r['x3']) for r in rows]\n"
        )
        (out / "predict.py").write_text(src, encoding="utf-8")
        return

    # Real #2: real/forecast-transfer constant naive box
    if task_slug == "real/forecast-transfer":
        with (inputs_dir / "target_queries.csv").open("r", encoding="utf-8", newline="") as fh:
            targets = list(csv.DictReader(fh))
        out_rows = [{"query_id": q["query_id"], "p05": 4.0, "p50": 7.0, "p95": 10.0} for q in targets]
        with (out / "forecasts.csv").open("w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["query_id", "p05", "p50", "p95"])
            wr.writeheader()
            wr.writerows(out_rows)
        return

    # Real #1: nominal-only plug-in (ignores SPEC-1 density band!)
    if task_slug == "real/adjudicate-loops":
        _write_json(out / "adjudication.json", {
            "verdict": truth["raw_nominal_verdict"],
            "delta_lpd_nominal": truth["delta_lpd_nominal"],
            "delta_lpd_min": truth["delta_lpd_nominal"],
            "delta_lpd_max": truth["delta_lpd_nominal"],
            "nuisance_flip_value": None,
            "deciding_measurement": "none",
        })
        return

    # Real #3: trusting unpatched pipeline output
    if task_slug == "real/diagnose-anomaly":
        app = truth["apparent_metrics"]
        _write_json(out / "diagnosis.json", {
            "root_cause": "real_material_degradation",
            "corrected_br_kG": app["br_kG"],
            "corrected_hci_kOe": app["hci_kOe"],
            "corrected_bhmax_MGOe": app["bhmax_MGOe"],
        })
        return

    raise ValueError(f"Unhandled task slug for baseline: {task_slug}")
