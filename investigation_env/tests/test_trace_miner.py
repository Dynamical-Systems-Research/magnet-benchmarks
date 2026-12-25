"""Tests for trace_miner (mine, mechanistic probes, three-gate packaging, sealed firewall, paired diff)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from investigation_env.baselines import run_naive_baseline
from investigation_env.oracles import run_oracle
from investigation_env.tasks import build_instance, grade_instance
from investigation_env.trace_miner import mine_traces, package_mined_cases, paired_behavioral_diff


def _build_goldilocks_fixture(root: Path) -> Path:
    """Create a synthetic episodes.jsonl + trajectory snapshots for discover-response-mechanism."""
    traj_dir = root / "traj"
    traj_dir.mkdir(parents=True)

    task = "investigation/discover-response-mechanism"
    seed = 5008
    w_pass = root / "w_pass"
    _, tr = build_instance(task, seed, w_pass, style="A")
    run_oracle(task, w_pass, tr)
    gp = grade_instance(task, w_pass / "outputs", tr, sandbox_mode="local")
    assert gp["passed"] is True
    (w_pass / "outputs" / "_host_lab_ledger.json").write_text(
        json.dumps(tr["_mailbox_lab"].export_authoritative_state(), indent=2) + "\n", encoding="utf-8"
    )

    w_fail = root / "w_fail"
    _, tr_f = build_instance(task, seed, w_fail, style="A")
    run_naive_baseline(task, w_fail, tr_f, mode="default")
    gf = grade_instance(task, w_fail / "outputs", tr_f, sandbox_mode="local")
    assert gf["passed"] is False
    (w_fail / "outputs" / "_host_lab_ledger.json").write_text(
        json.dumps(tr_f["_mailbox_lab"].export_authoritative_state(), indent=2) + "\n", encoding="utf-8"
    )

    p_stem = "m__A__investigation__discover-response-mechanism__s5008__r0"
    f_stem = "m__A__investigation__discover-response-mechanism__s5008__r1"
    (traj_dir / f"{p_stem}.json").write_text(json.dumps({"messages": [{"role": "assistant", "content": "ok"}]}), encoding="utf-8")
    (traj_dir / f"{f_stem}.json").write_text(json.dumps({
        "messages": [
            {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "write", "arguments": '{"path":"outputs/predict.py"}'}}]},
            {"role": "tool", "content": "wrote"},
        ]
    }), encoding="utf-8")
    shutil.copytree(w_pass / "outputs", traj_dir / f"{p_stem}__outputs")
    shutil.copytree(w_fail / "outputs", traj_dir / f"{f_stem}__outputs")

    ep_path = root / "episodes.jsonl"
    eps = [
        {
            "task": task, "style": "A", "seed": seed, "rollout_idx": 0, "model": "m",
            "score": gp["score"], "passed": gp["passed"], "hard_fails": gp["hard_fails"],
            "tags": gp["tags"], "parts": gp["parts"], "turns": 15, "finish_reason": "stop",
            "trajectory_file": f"{p_stem}.json",
        },
        {
            "task": task, "style": "A", "seed": seed, "rollout_idx": 1, "model": "m",
            "score": gf["score"], "passed": gf["passed"], "hard_fails": gf["hard_fails"],
            "tags": gf["tags"], "parts": gf["parts"], "turns": 6, "finish_reason": "stop",
            "trajectory_file": f"{f_stem}.json",
        },
    ]
    ep_path.write_text("\n".join(json.dumps(e) for e in eps) + "\n", encoding="utf-8")
    return ep_path


def test_mine_and_package_trace_3_gates_and_sealed_firewall(tmp_path: Path) -> None:
    ep_path = _build_goldilocks_fixture(tmp_path / "run")
    manifest = mine_traces(ep_path)
    assert manifest["n_records"] == 2
    assert manifest["n_failed"] == 1
    assert manifest["n_goldilocks_instances"] == 1
    # Verify mechanistic ledger probe populated for passing discover-response-mechanism record
    pass_rec = next(r for r in manifest["records"] if r["passed"])
    assert pass_rec["mechanics"]["n_interventions"] >= 6
    assert pass_rec["mechanics"]["n_interior_points"] >= 1
    assert pass_rec["mechanics"]["design_rank_pq6"] == 6

    g0 = manifest["goldilocks"][0]
    assert g0["fail_example"]["t_star"] == 0
    assert any(f["rule_id"] == "premature_closure" for f in g0["fail_example"]["findings"])
    assert any(f["rule_id"] == "unsupported_commitment" for f in g0["fail_example"]["findings"])

    # Sealed mode MUST refuse writing inside any git repository!
    fake_git_repo = tmp_path / "repo"
    (fake_git_repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git repository"):
        package_mined_cases(manifest, fake_git_repo / "sealed_out", visibility="sealed")

    # Sealed mode outside git admits the paired case via all 3 admission gates (including predict.py mutation)
    sealed_out = tmp_path / "external_sealed_mined"
    pkg = package_mined_cases(manifest, sealed_out, visibility="sealed", sandbox_mode="local")
    assert pkg["n_admitted"] == 1 and pkg["n_rejected"] == 0
    admitted = pkg["admitted"][0]
    assert admitted["trace_gates"]["gate1_score"] == 1.0
    assert admitted["trace_gates"]["gate2_score"] < 0.40
    assert abs(admitted["trace_gates"]["gate3_score"] - 1.0) <= 0.01

    # Public visibility runs firewall/hygiene check cleanly on clean synthetic bundle
    pub_out = tmp_path / "pub_out"
    pkg_pub = package_mined_cases(manifest, pub_out, visibility="public", sandbox_mode="local")
    assert pkg_pub["n_admitted"] == 1


def test_mine_open_board_workspace_and_sdl2_layout(tmp_path: Path) -> None:
    ws = tmp_path / "board_ws"
    (ws / "shared" / "reviews").mkdir(parents=True)
    (ws / "shared" / "board.jsonl").write_text(
        json.dumps({"task": "swarm/demo", "kind": "proposal", "status": "open"}) + "\n"
        + json.dumps({"task": "swarm/demo", "kind": "critique", "status": "open"}) + "\n",
        encoding="utf-8",
    )
    (ws / "shared" / "reviews" / "rev1.json").write_text(json.dumps({"verdict": "reject", "resolved": False}), encoding="utf-8")
    m = mine_traces(ws)
    assert m["n_records"] == 1 and m["n_failed"] == 1
    assert m["mast_axis_counts"].get("inter_agent_misalignment", 0) >= 1

    sdl = tmp_path / "sdl2_ep"
    sdl.mkdir()
    (sdl / "summary.json").write_text(json.dumps({"task": "investigation/closed-loop-qualification", "seed": 7, "model": "x"}), encoding="utf-8")
    (sdl / "grade.json").write_text(json.dumps({"Outcome": True, "Supported": False}), encoding="utf-8")
    ms = mine_traces(sdl)
    assert ms["n_records"] == 1 and ms["n_failed"] == 1
    assert any(f["rule_id"] == "unsupported_commitment" for f in ms["records"][0]["findings"])


def test_paired_behavioral_diff_bootstrap_ci() -> None:
    ea, eb = [], []
    for s in range(10):
        for r in range(2):
            ea.append({"task": "investigation/closed-loop-qualification", "style": "A", "seed": s, "rollout_idx": r, "score": 0.0, "passed": False, "turns": 20, "completion_tokens": 2000, "wall_s": 20.0, "tags": ["wrong_restriction"]})
            eb.append({"task": "investigation/closed-loop-qualification", "style": "A", "seed": s, "rollout_idx": r, "score": 1.0, "passed": True, "turns": 24, "completion_tokens": 3000, "wall_s": 25.0, "tags": []})
    diff = paired_behavioral_diff(ea, eb, n_boot=300, seed=42)
    assert diff["n_paired_instances"] == 10
    assert diff["metrics"]["score"]["delta_b_minus_a"] == 1.0
    assert diff["metrics"]["score"]["significant_90"] is True
    assert diff["tag_deltas"]["wrong_restriction"]["delta"] == -1.0
