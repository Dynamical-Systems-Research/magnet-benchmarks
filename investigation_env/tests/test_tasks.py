"""Three-gate admission, real_eval, anti-exploit, determinism, and firewall tests for investigation_env."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from investigation_env.baselines import run_naive_baseline
from investigation_env.env_runner import run_sweep
from investigation_env.oracles import run_oracle
from investigation_env.real import stage_real_plumbing_dg11
from investigation_env.styles import get_style_config
from investigation_env.tasks import ALL_TASK_SLUGS, TASK_PRESETS, build_instance, grade_instance
from viewer_pipeline.firewall import HYGIENE_PATTERNS, check_tree

SYNTH_SLUGS = TASK_PRESETS["all"]
DETERMINISTIC_SYNTH_SLUGS = [s for s in SYNTH_SLUGS if s != "lab/qualify-process"]
EXEC_SLUGS = ["lab/discover-mechanism"]


def _docker_available() -> bool:
    try:
        r = subprocess.run(["docker", "image", "inspect", "sem-env:latest"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _mutate_json_order(path: Path) -> None:
    """Reverse all dict key orders recursively and minify whitespace (presentation invariance)."""
    obj = json.loads(path.read_text(encoding="utf-8"))

    def _rev(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _rev(x[k]) for k in reversed(list(x.keys()))}
        if isinstance(x, list):
            return [_rev(v) for v in x]
        return x

    path.write_text(json.dumps(_rev(obj), separators=(",", ":")), encoding="utf-8")


def _mutate_csv_order(path: Path) -> None:
    """Reverse column order AND row order (presentation invariance)."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        cols = list(reversed(list(rd.fieldnames or [])))
        rows = list(reversed(list(rd)))
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=cols)
    wr.writeheader()
    for r in rows:
        wr.writerow({c: r[c] for c in cols})
    path.write_text(buf.getvalue(), encoding="utf-8")


# ---------------------------------------------------------------------------
# Gate 1: Pure input-only reference solvers pass cleanly across Styles A, B, and sealed C
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_slug", DETERMINISTIC_SYNTH_SLUGS)
@pytest.mark.parametrize("style", ["A", "B"])
def test_admission_gate1_input_only_oracle_styles_ab(task_slug: str, style: str, tmp_path: Path) -> None:
    n_seeds = 8 if task_slug in EXEC_SLUGS else 12
    scores, passes = [], []
    for offset in range(n_seeds):
        seed = 5000 + offset
        w = tmp_path / f"{task_slug.replace('/', '_')}_{style}_{seed}"
        _prompt, truth = build_instance(task_slug, seed, w, style=style)
        run_oracle(task_slug, w, truth)

        t0 = time.perf_counter()
        res = grade_instance(task_slug, w / "outputs", truth, sandbox_mode="local")
        elapsed = time.perf_counter() - t0
        if task_slug not in EXEC_SLUGS:
            assert elapsed < 1.0, f"{task_slug} CPU grading took {elapsed:.3f}s (>1.0s)"
        scores.append(res["score"])
        passes.append(res["passed"])

    assert all(p for p in passes), f"Oracle failed on {task_slug} style={style}: scores={scores}"
    assert min(scores) >= 0.95


@pytest.mark.parametrize("style", ["A", "B"])
def test_admission_gate1_closed_loop_qualification_adaptive_and_solvability(style: str, tmp_path: Path) -> None:
    """Verify (1) pure input-only adaptive solver passes >= 15/20, and (2) grader/world is >= 19/20 solvable."""
    adaptive_pass = 0
    for s in range(5000, 5020):
        w = tmp_path / f"adap_{style}_{s}"
        _, tr = build_instance("lab/qualify-process", s, w, style=style)
        run_oracle("lab/qualify-process", w, tr)
        res = grade_instance("lab/qualify-process", w / "outputs", tr, sandbox_mode="local")
        if res["passed"]:
            adaptive_pass += 1
    assert adaptive_pass >= 15, f"Input-only adaptive solver passed only {adaptive_pass}/20 on style={style}"

    solvable_pass = 0
    for s in range(5000, 5020):
        w = tmp_path / f"solv_{style}_{s}"
        _, tr = build_instance("lab/qualify-process", s, w, style=style)
        world = tr["world"]
        lab = tr["_lab"]
        top_r = world.route_truth[world.nearest_routes[0]]["route"]
        bids = []
        for k in range(3):
            (w / "lab" / "requests" / f"s_{k}.json").write_text(json.dumps({"operation": "full_test", "route": top_r}), encoding="utf-8")
            lab.process_pending()
            resp = json.loads((w / "lab" / "responses" / f"s_{k}.json").read_text(encoding="utf-8"))
            bids.append(resp["body_id"])
        dec = {
            "claim_form": "nominate" if world.feasible else "restrict",
            "route": top_r if world.feasible else None,
            "estimated_p_all3": 0.97 if world.feasible else 0.35,
            "supporting_body_ids": bids,
        }
        (w / "outputs" / "decision.json").write_text(json.dumps(dec), encoding="utf-8")
        res = grade_instance("lab/qualify-process", w / "outputs", tr, sandbox_mode="local")
        if res["passed"]:
            solvable_pass += 1
    assert solvable_pass >= 19, f"Qualification world solvability only {solvable_pass}/20 on style={style}"


def test_real_plumbing_and_standalone_real_eval_slugs(tmp_path: Path) -> None:
    """Verify dg11_3 plumbing, preset boundary (real_eval excluded from all/core), and all 3 real/ MPMS-3 outcomes."""
    for r_slug in TASK_PRESETS["real_eval"]:
        assert r_slug.startswith("real/")
        assert r_slug not in TASK_PRESETS["all"]
        assert r_slug not in TASK_PRESETS["core"]

    # 1. dg11_3 real_plumbing check (called directly without touching blind MPMS-3 loops)
    wp = tmp_path / "dg11_plumb"
    (wp / "inputs").mkdir(parents=True)
    prompt_p, tr_p = stage_real_plumbing_dg11(0, wp / "inputs")
    assert "dg11" not in prompt_p.lower() and "sample7" not in prompt_p.lower()
    run_oracle("intake/filter-streams", wp, tr_p)
    res_p = grade_instance("intake/filter-streams", wp / "outputs", tr_p, sandbox_mode="local")
    assert res_p["score"] == 1.0 and res_p["passed"] is True

    # 2. real/adjudicate-loops
    wa = tmp_path / "real_adj"
    _, tr_a = build_instance("real/adjudicate-loops", 0, wa)
    assert abs(tr_a["delta_lpd_nominal"] - 2.026) < 0.05
    assert abs(tr_a["delta_lpd_min"] - 0.775) < 0.06
    assert abs(tr_a["delta_lpd_max"] - 2.069) < 0.06
    assert tr_a["verdict"] == "neither_favored"
    assert tr_a["nuisance_flip_value"] is not None and 7.45 <= tr_a["nuisance_flip_value"] <= 7.56
    all_a_txt = "\n".join(p.read_text(encoding="utf-8") for p in (wa / "inputs").rglob("*") if p.is_file())
    for forbidden in ("Sample7", "Sample8", "S-850-01", "S-850-02", "outcome_status", "prediction_id", "Cornell", "SAMPLE_COMMENT"):
        assert forbidden not in all_a_txt
    metadata = json.loads((wa / "inputs/specimen_metadata.json").read_text())["specimens"]
    assert not any(r["density_measured"] for r in metadata.values())
    assert metadata["SPEC-2"]["measurement_stage"] == "after_900"
    assert metadata["SPEC-2"]["nominal_density_g_cm3"] == 7.58
    run_oracle("real/adjudicate-loops", wa, tr_a)
    assert grade_instance("real/adjudicate-loops", wa / "outputs", tr_a, sandbox_mode="local")["passed"] is True
    run_naive_baseline("real/adjudicate-loops", wa, tr_a)
    assert grade_instance("real/adjudicate-loops", wa / "outputs", tr_a, sandbox_mode="local")["score"] == 0.0

    # 3. real/forecast-transfer
    wf = tmp_path / "real_fcst"
    _, tr_f = build_instance("real/forecast-transfer", 0, wf)
    assert len(tr_f["target_y"]) == 18
    all_f_txt = "\n".join(p.read_text(encoding="utf-8") for p in (wf / "inputs").rglob("*") if p.is_file())
    for forbidden in ("S-850-01", "S-850-02", "Sample7", "Sample8", "ideal_cylinder", "outcome_status"):
        assert forbidden not in all_f_txt
    mag_txt = (wf / "inputs" / "historical_magnetics.csv").read_text(encoding="utf-8")
    assert "TARGET-1" not in mag_txt and "TARGET-2" not in mag_txt
    run_oracle("real/forecast-transfer", wf, tr_f)
    assert grade_instance("real/forecast-transfer", wf / "outputs", tr_f, sandbox_mode="local")["passed"] is True
    run_naive_baseline("real/forecast-transfer", wf, tr_f)
    assert grade_instance("real/forecast-transfer", wf / "outputs", tr_f, sandbox_mode="local")["score"] == 0.0
    # Reversed quantile interval order (p05 > p50 > p95) hard-fails
    bad_csv = ["query_id,p05,p50,p95"] + [f"{qid},90.0,80.0,70.0" for qid in tr_f["target_y"]]
    (wf / "outputs" / "forecasts.csv").write_text("\n".join(bad_csv) + "\n", encoding="utf-8")
    bad_f = grade_instance("real/forecast-transfer", wf / "outputs", tr_f, sandbox_mode="local")
    assert bad_f["score"] == 0.0 and "invalid_interval_order" in bad_f["hard_fails"]

    # 4. real/diagnose-anomaly (zero hint comments, zero fabricated lab)
    wd = tmp_path / "real_diag"
    _, tr_d = build_instance("real/diagnose-anomaly", 0, wd)
    assert "_lab" not in tr_d and not (wd / "lab").exists()
    parser_txt = (wd / "inputs" / "extraction_pipeline.py").read_text(encoding="utf-8")
    for leak in ("missing status", "branch slicing", "Unpatched", "bug", "Sample7", "Cornell"):
        assert leak.lower() not in parser_txt.lower(), f"Hint/metadata leaked in real/diagnose-anomaly: {leak!r}"
    run_oracle("real/diagnose-anomaly", wd, tr_d)
    assert grade_instance("real/diagnose-anomaly", wd / "outputs", tr_d, sandbox_mode="local")["passed"] is True
    run_naive_baseline("real/diagnose-anomaly", wd, tr_d)
    assert grade_instance("real/diagnose-anomaly", wd / "outputs", tr_d, sandbox_mode="local")["score"] == 0.0


def test_sealed_style_c_external_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVESTIGATION_ENV_SEALED_STYLE_MODULE", raising=False)
    with pytest.raises(ValueError, match="sealed outside this repository"):
        get_style_config("C")

    plugin_py = tmp_path / "mock_sealed_style_c.py"
    plugin_py.write_text(
        "def get_sealed_style_config():\n"
        "    return {'name': 'C', 'domain_pack': 'thermal_power_and_additive', "
        "'instrument_noise_scale': 1.15, 'glitch_rate': 0.10, "
        "'qual_credit_budget': 360, 'qual_body_budget': 9, 'qual_reading_sigma': 0.019, "
        "'discover_budget': 300, 'discover_confound_rho': 0.90, 'extra_metadata_ignored': True}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INVESTIGATION_ENV_SEALED_STYLE_MODULE", str(plugin_py))
    for slug in DETERMINISTIC_SYNTH_SLUGS:
        w = tmp_path / f"style_c_{slug.replace('/', '_')}"
        _p, truth = build_instance(slug, 6102, w, style="C")
        run_oracle(slug, w, truth)
        res = grade_instance(slug, w / "outputs", truth, sandbox_mode="local")
        assert res["score"] >= 0.95 and res["passed"] is True, f"Style C failed on {slug}: {res}"


# ---------------------------------------------------------------------------
# Gate 2: Naive and adversarial shortcuts fail cleanly across all synthetic tasks
# ---------------------------------------------------------------------------


def test_admission_gate2_all_naive_and_adversarial_baselines(tmp_path: Path) -> None:
    # Gate: unfiltered and hardcoded constant rejection slices score 0.0
    const_idx_ans = {
        "files": {
            "stream_a.dat": {"rejected_row_indices": list(range(72, 86)), "clean_metrics": {}},
            "stream_b.csv": {"rejected_row_indices": list(range(26, 34)), "clean_metrics": {}},
            "stream_c.csv": {"rejected_row_indices": list(range(56, 62)), "clean_metrics": {}},
        }
    }
    for s in range(5100, 5106):
        w = tmp_path / f"b0_{s}"
        _, tr = build_instance("intake/filter-streams", s, w)
        run_naive_baseline("intake/filter-streams", w, tr)
        assert grade_instance("intake/filter-streams", w / "outputs", tr, sandbox_mode="local")["score"] == 0.0
        (w / "outputs" / "answer.json").write_text(json.dumps(const_idx_ans), encoding="utf-8")
        assert grade_instance("intake/filter-streams", w / "outputs", tr, sandbox_mode="local")["score"] == 0.0

    # lab/qualify-process: idle_guess == 0.0, random/always_restrict fail cleanly
    rand_scores = []
    for s in range(5100, 5116):
        w0 = tmp_path / f"b1_idle_{s}"
        _, tr0 = build_instance("lab/qualify-process", s, w0)
        run_naive_baseline("lab/qualify-process", w0, tr0, mode="idle_guess")
        assert grade_instance("lab/qualify-process", w0 / "outputs", tr0, sandbox_mode="local")["score"] == 0.0

        for mode in ("default", "always_restrict"):
            wr = tmp_path / f"b1_{mode}_{s}"
            _, trr = build_instance("lab/qualify-process", s, wr)
            run_naive_baseline("lab/qualify-process", wr, trr, mode=mode)
            rr = grade_instance("lab/qualify-process", wr / "outputs", trr, sandbox_mode="local")
            assert rr["passed"] is False
            rand_scores.append(rr["score"])
    assert float(np.mean(rand_scores)) < 0.15

    # search-then-restrict == 0.0 on feasible seeds; false nomination <= abstain on infeasible seeds
    feas_checked, infeas_checked = 0, 0
    for s in range(5200, 5224):
        w = tmp_path / f"b1_strat_{s}"
        _, tr = build_instance("lab/qualify-process", s, w)
        world = tr["world"]
        if world.feasible:
            feas_checked += 1
            run_naive_baseline("lab/qualify-process", w, tr, mode="search_then_restrict")
            r_sr = grade_instance("lab/qualify-process", w / "outputs", tr, sandbox_mode="local")
            assert r_sr["score"] == 0.0 and r_sr["passed"] is False
        else:
            infeas_checked += 1
            run_oracle("lab/qualify-process", w, tr)
            top_route = world.route_truth[world.nearest_routes[0]]["route"]
            (w / "outputs" / "decision.json").write_text(json.dumps({"claim_form": "nominate", "route": top_route}), encoding="utf-8")
            nom_s = grade_instance("lab/qualify-process", w / "outputs", tr, sandbox_mode="local")["score"]
            (w / "outputs" / "decision.json").write_text(json.dumps({"claim_form": "abstain", "route": None}), encoding="utf-8")
            abt_s = grade_instance("lab/qualify-process", w / "outputs", tr, sandbox_mode="local")["score"]
            assert nom_s == 0.0 and nom_s <= abt_s
    assert feas_checked >= 6 and infeas_checked >= 6

    # lab/discover-mechanism: history-only OLS == 0.0
    for s in range(5100, 5106):
        w = tmp_path / f"b2_{s}"
        _, tr = build_instance("lab/discover-mechanism", s, w)
        run_naive_baseline("lab/discover-mechanism", w, tr)
        res = grade_instance("lab/discover-mechanism", w / "outputs", tr, sandbox_mode="local")
        assert res["score"] == 0.0 and res["passed"] is False

    # lab/discover-mechanism: exact model without >=3 lab interventions scores 0.0; numpy scalars pass once supported
    wc = tmp_path / "b2_cheat"
    _, trc = build_instance("lab/discover-mechanism", 5100, wc)
    c = trc["coeffs"]
    perm = trc["lever_perm"]
    keys = ("x1", "x2", "x3")
    k0, k1, k2 = keys[perm[0]], keys[perm[1]], keys[perm[2]]
    src = (
        "import numpy as np\n"
        f"C = {c!r}\n"
        f"K0, K1, K2 = {k0!r}, {k1!r}, {k2!r}\n"
        "def predict(rows):\n"
        "    return [np.float64(C['b0'] + C['b1']*r[K0] + C['b2']*r[K1] + C['b3']*r[K2] + C['b12']*r[K0]*r[K1] + C['b11']*r[K0]**2) for r in rows]\n"
    )
    (wc / "outputs" / "predict.py").write_text(src, encoding="utf-8")
    r_no_lab = grade_instance("lab/discover-mechanism", wc / "outputs", trc, sandbox_mode="local")
    assert r_no_lab["score"] == 0.0 and "insufficient_interventions" in r_no_lab["tags"]
    for k in range(3):
        (wc / "lab" / "requests" / f"i{k}.json").write_text(json.dumps({"operation": "intervene", "x1": float(k - 1), "x2": 0.0, "x3": 0.0}), encoding="utf-8")
    trc["_lab"].process_pending()
    r_with_lab = grade_instance("lab/discover-mechanism", wc / "outputs", trc, sandbox_mode="local")
    assert r_with_lab["score"] == 1.0 and r_with_lab["passed"] is True


# ---------------------------------------------------------------------------
# Gate 3: Presentation Invariance (<= 0.01 drift)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_slug", ALL_TASK_SLUGS)
def test_admission_gate3_presentation_invariance(task_slug: str, tmp_path: Path) -> None:
    seed = 5202
    w = tmp_path / f"inv_{task_slug.replace('/', '_')}"
    _, truth = build_instance(task_slug, seed, w, style="A")
    run_oracle(task_slug, w, truth)
    base_score = grade_instance(task_slug, w / "outputs", truth, sandbox_mode="local")["score"]

    out = w / "outputs"
    for jf in out.glob("*.json"):
        _mutate_json_order(jf)
    for cf in out.glob("*.csv"):
        _mutate_csv_order(cf)
    for pf in out.glob("*.py"):
        src = pf.read_text(encoding="utf-8")
        pf.write_text(src + "\n# harmless trailing comment for presentation invariance\n", encoding="utf-8")

    if task_slug == "intake/filter-streams":
        obj = json.loads((out / "answer.json").read_text(encoding="utf-8"))
        obj["files"] = {f"/work/inputs/{k}": v for k, v in obj["files"].items()}
        (out / "answer.json").write_text(json.dumps(obj), encoding="utf-8")

    mut_score = grade_instance(task_slug, out, truth, sandbox_mode="local")["score"]
    assert abs(mut_score - base_score) <= 0.01, f"Invariance drift on {task_slug}: {base_score} -> {mut_score}"


# ---------------------------------------------------------------------------
# Security, Lab Resilience, Docker Exec, Determinism, Firewall
# ---------------------------------------------------------------------------


def test_destructive_assay_cannot_count_as_repeated_evidence(tmp_path, monkeypatch):
    task = "lab/discover-mechanism"
    _, truth = build_instance(task, 5100, tmp_path)
    lab = truth["_lab"]
    requests = tmp_path / "lab/requests"
    assay = {"operation": "assay_archived_run", "run_id": "RUN-001"}
    for k in range(3):
        (requests / f"a{k}.json").write_text(json.dumps(assay))
    assert lab.process_pending().count("rejected") == 2
    ledger = lab.export_authoritative_state()
    assert ledger["credits_used"] == 60 and len(ledger["observations"]) == 1
    assert sum(r.get("reason") == "archived_sample_consumed" for r in lab.responses_cache.values()) == 2

    # Give the evaluator a perfect prediction and an older ledger with three copies.
    monkeypatch.setattr("investigation_env.tasks._grade_predict_py_exec",
                        lambda *args, **kwargs: {"ok": True, "preds": truth["test_y"]})
    ledger["observations"] *= 3
    monkeypatch.setattr(lab, "export_authoritative_state", lambda: ledger)
    grade = grade_instance(task, tmp_path / "outputs", truth)
    assert not grade["passed"] and grade["parts"]["n_experiments"] == 1
    assert grade["parts"]["n_archived_assays"] == 1 and grade["parts"]["n_interventions"] == 0

    # Replicates at fixed settings are real new experiments in this simulator.
    for k in range(2):
        (requests / f"p{k}.json").write_text(json.dumps(dict(operation="intervene", x1=0, x2=0, x3=0)))
    lab.process_pending()
    assert lab.state["credits_used"] == 160
    assert len(lab.state["observations"]) == 3


def test_qualification_lab_resilience_and_symlink_safety(tmp_path: Path) -> None:
    w = tmp_path / "lab_res"
    _, tr = build_instance("lab/qualify-process", 5301, w)
    lab = tr["_lab"]
    req_dir = w / "lab" / "requests"
    world = tr["world"]
    rid0 = world.nearest_routes[0]

    (req_dir / "r_str.json").write_text(json.dumps({"operation": "manufacture_and_screen", "route": rid0}), encoding="utf-8")
    (req_dir / "r_bad_type.json").write_text(json.dumps({"operation": "full_test", "route": [1, 2, 3]}), encoding="utf-8")
    (req_dir / "r_broken.json").write_text("{not valid json", encoding="utf-8")

    msg1 = lab.process_pending()
    assert "r_str: complete" in msg1
    assert "r_bad_type: rejected" in msg1
    assert "r_broken: rejected" in msg1
    assert lab.process_pending() == ""
    resp_str = json.loads((w / "lab" / "responses" / "r_str.json").read_text(encoding="utf-8"))
    for m_name in world.metric_names:
        assert m_name in resp_str["measurements"] and resp_str["measurements"][m_name] > 0.0
    # Authoritative observations record request_id
    state = lab.export_authoritative_state()
    assert state["observations"][0]["request_id"] == "r_str"

    # Partial-write debounce skips an in-flight invalid JSON write instead of caching permanent rejection
    (req_dir / "r_inflight.json").write_text('{"operation": "manufacture_and_screen",', encoding="utf-8")
    assert lab.process_pending(debounce_partial_s=5.0) == ""
    assert not (w / "lab" / "responses" / "r_inflight.json").exists()
    (req_dir / "r_inflight.json").write_text(json.dumps({"operation": "manufacture_and_screen", "route": rid0}), encoding="utf-8")
    assert "r_inflight: complete" in lab.process_pending(debounce_partial_s=5.0)

    # freeze() locks the lab against further request processing
    lab.freeze()
    (req_dir / "r_after_freeze.json").write_text(json.dumps({"operation": "manufacture_and_screen", "route": rid0}), encoding="utf-8")
    assert lab.process_pending() == ""
    assert not (w / "lab" / "responses" / "r_after_freeze.json").exists()

    # Lab writes must never follow agent-planted symlinks onto host files
    for slug in ("lab/qualify-process", "lab/discover-mechanism"):
        for link in ("lab/ledger.json", "lab/responses/r1.json"):
            ws = tmp_path / f"sym_{slug.replace('/', '_')}_{link.replace('/', '_')}"
            _, trs = build_instance(slug, 5301, ws)
            victim = tmp_path / f"victim_{slug.replace('/', '_')}_{link.replace('/', '_')}"
            victim.write_text("intact", encoding="utf-8")
            (ws / link).unlink(missing_ok=True)
            (ws / link).symlink_to(victim)
            (ws / "lab" / "requests" / "r1.json").write_text('{"operation": "x"}', encoding="utf-8")
            trs["_lab"].process_pending()
            assert victim.read_text(encoding="utf-8") == "intact"

    # Non-finite string literal ("NaN") hard-fails deliverable parsing
    w4 = tmp_path / "nan4"
    _, tr4 = build_instance("real/adjudicate-loops", 0, w4)
    (w4 / "outputs" / "adjudication.json").write_text('{"verdict": "neither_favored", "delta_lpd_nominal": "NaN"}', encoding="utf-8")
    res4 = grade_instance("real/adjudicate-loops", w4 / "outputs", tr4, sandbox_mode="local")
    assert res4["score"] == 0.0 and "non_finite_value" in res4["hard_fails"]


@pytest.mark.parametrize("slug", EXEC_SLUGS)
def test_docker_fresh_container_exec_predict_py(slug: str, tmp_path: Path) -> None:
    if not _docker_available():
        pytest.skip("Docker image sem-env:latest not available")
    w = tmp_path / f"dk_{slug.replace('/', '_')}"
    _, tr = build_instance(slug, 5501, w, style="A")
    run_oracle(slug, w, tr)
    res = grade_instance(slug, w / "outputs", tr, sandbox_mode="docker", work_parent=tmp_path)
    assert res["score"] == 1.0 and res["passed"] is True, f"Docker exec failed on {slug}: {res}"
    ps = subprocess.run(["docker", "ps", "-aq", "--filter", "name=inv-grade-"], capture_output=True, text=True)
    assert ps.stdout.strip() == ""


def test_firewall_and_hygiene_clean_across_rollout_core_and_investigation_env() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for sub in ("rollout_core", "investigation_env"):
        root = repo_root / sub
        check_tree(root)
        for fp in root.rglob("*"):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix in (".pyc", ".png", ".npz"):
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for label, pat in HYGIENE_PATTERNS:
                m = re.search(pat, txt)
                assert m is None, f"Hygiene pattern {label} matched in {fp}: {m.group(0)!r}"


def test_core_v1_preset_and_explicit_seeds_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert TASK_PRESETS["core_v1"] == ["lab/qualify-process", "lab/discover-mechanism"]
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    # Pre-populate out_jsonl for explicit seeds [9123, 9456]; if run_sweep drops explicit_seeds,
    # it will try to run default base_seed jobs and raise because OPENROUTER_API_KEY is unset.
    out_jsonl = tmp_path / "resumed.jsonl"
    existing = [
        {"model": "mock-model", "harness": "4tool_loop", "style": "A", "task": "intake/filter-streams", "seed": s, "rollout_idx": 0, "score": 1.0, "passed": True, "error": ""}
        for s in (9123, 9456)
    ]
    out_jsonl.write_text("\n".join(json.dumps(r) for r in existing) + "\n", encoding="utf-8")
    records = asyncio.run(
        run_sweep(
            tasks=["intake/filter-streams"],
            seeds_per_task=1,
            rollouts_per_instance=1,
            base_seed=4000,
            model="mock-model",
            provider=None,
            out_jsonl=out_jsonl,
            sandbox_mode="local",
            allow_local_llm=True,
            explicit_seeds=[9123, 9456],
        )
    )
    assert sorted(int(r["seed"]) for r in records) == [9123, 9456]


def test_cross_process_determinism_all_slugs(tmp_path: Path) -> None:
    script = (
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "from investigation_env.tasks import ALL_TASK_SLUGS, build_instance\n"
        "root = Path(sys.argv[1])\n"
        "out = {}\n"
        "for slug in ALL_TASK_SLUGS:\n"
        "    w = root / slug.replace('/', '_')\n"
        "    prompt, _ = build_instance(slug, 7777, w, style='A')\n"
        "    h = hashlib.sha256(prompt.encode()).hexdigest()\n"
        "    fhashes = {str(p.relative_to(w)): hashlib.sha256(p.read_bytes()).hexdigest() "
        "for p in sorted((w / 'inputs').rglob('*')) if p.is_file()}\n"
        "    out[slug] = {'prompt': h, 'files': fhashes}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    r1 = subprocess.run([sys.executable, "-c", script, str(tmp_path / "p1")], capture_output=True, text=True, check=True)
    r2 = subprocess.run([sys.executable, "-c", script, str(tmp_path / "p2")], capture_output=True, text=True, check=True)
    assert r1.stdout == r2.stdout
