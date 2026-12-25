"""Deterministic trace miner, mechanistic ledger probes, three-gate packager, and paired diff CLI.

Pure Python (stdlib + numpy), standalone with no external repository dependencies.
Subcommands:
  - mine:    Ingest episodes.jsonl (+ trajectories/outputs), public sdl2 episode dirs, or open
             multi-worker board workspaces; apply guarded failure assertions,
             failure-axis tags, mechanistic ledger probes, t* localization, and paired exemplars.
  - package: Package mined failures into replayable bundles gated by three admission checks
             (oracle >= 0.95, failing replay fails, presentation invariance <= 0.01).
             Defaults to Docker sandboxing and writes sealed bundles outside git by default.
  - diff:    Paired (task, style, seed) behavioral diff with clustered bootstrap 90% CIs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rollout_core.sandbox import SandboxMode, parse_sandbox_mode
from rollout_core.scorecard import load_episodes
from viewer_pipeline.firewall import HYGIENE_PATTERNS, check_tree

from .grader import to_finite_float
from .tasks import ALL_TASK_SLUGS, build_instance, grade_instance
from .worlds import LeverPermutation, create_qualification_world, generate_response_mechanism_world

Visibility = Literal["sealed", "public"]


def _parse_visibility(raw: str) -> Visibility:
    if raw == "sealed":
        return "sealed"
    if raw == "public":
        return "public"
    raise ValueError(f"visibility must be 'sealed' or 'public', got {raw!r}")


# ---------------------------------------------------------------------------
# Mechanistic offline ledger probes (qualification & mechanism discovery)
# ---------------------------------------------------------------------------


def probe_episode_mechanics(ep: dict[str, Any], outputs_dir: Path | None) -> dict[str, Any]:
    """Extract mechanistic behavior metrics from saved episode outputs and host lab ledger."""
    if outputs_dir is None or not Path(outputs_dir).is_dir():
        return {}
    out = Path(outputs_dir)
    task = str(ep.get("task", ""))
    style = str(ep.get("style", "A"))
    seed = int(ep.get("seed", 0))
    led_fp = out / "_host_lab_ledger.json"
    if not led_fp.is_file():
        return {}
    try:
        ledger = json.loads(led_fp.read_text(encoding="utf-8"))
    except Exception:
        return {}
    obs = list(ledger.get("observations") or [])

    if task == "lab/qualify-process":
        world = create_qualification_world(seed, style=style)
        rank_map = {rid: idx + 1 for idx, rid in enumerate(world.nearest_routes)}
        levels_seen: dict[str, set[str]] = {k: set() for k in world.lever_names}
        route_seq: list[tuple[str, ...]] = []
        tested_rids: set[str] = set()
        full_body_to_rid: dict[str, str] = {}
        for o in obs:
            rid = str(o.get("route_id") or "")
            if rid in world.route_truth:
                tested_rids.add(rid)
                rdict = world.route_truth[rid]["route"]
                tup = tuple(str(rdict[k]) for k in world.lever_names)
                if not route_seq or route_seq[-1] != tup:
                    route_seq.append(tup)
                for k in world.lever_names:
                    levels_seen[k].add(str(rdict[k]))
            if o.get("operation") == "full_test" and o.get("body_id"):
                full_body_to_rid[str(o["body_id"])] = rid

        step_diffs = [
            sum(1 for a, b in zip(route_seq[i], route_seq[i + 1]) if a != b)
            for i in range(len(route_seq) - 1)
        ]
        best_rank = min((rank_map[r] for r in tested_rids), default=len(world.nearest_routes))

        p_err: float | None = None
        cites_valid = False
        n_cited = 0
        dec_fp = out / "decision.json"
        if dec_fp.is_file():
            try:
                dec = json.loads(dec_fp.read_text(encoding="utf-8"))
            except Exception:
                dec = {}
            if isinstance(dec, dict):
                form = str(dec.get("claim_form") or "").strip().lower()
                est_p = to_finite_float(dec.get("estimated_p_all3"))
                nom_rid = world.parse_route(dec.get("route"))
                ref_rid = nom_rid if (form == "nominate" and nom_rid is not None) else world.nearest_routes[0]
                if est_p is not None and 0.0 <= est_p <= 1.0:
                    p_err = round(abs(est_p - float(world.route_truth[ref_rid]["p_all3"])), 4)
                raw_cited = dec.get("supporting_body_ids")
                cited = [str(b) for b in raw_cited] if isinstance(raw_cited, list) else []
                n_cited = len(cited)
                if form == "nominate" and nom_rid is not None:
                    cites_valid = bool(cited) and all(full_body_to_rid.get(b) == nom_rid for b in cited)
                elif cited:
                    cites_valid = all(b in full_body_to_rid for b in cited)

        return {
            "levels_covered_per_lever": {k: len(v) for k, v in levels_seen.items()},
            "min_lever_coverage": min(len(v) for v in levels_seen.values()) if levels_seen else 0,
            "mean_levers_changed_per_step": round(float(np.mean(step_diffs)), 3) if step_diffs else 0.0,
            "best_true_route_rank": best_rank,
            "p_all3_abs_error": p_err,
            "supporting_ids_valid": cites_valid,
            "n_supporting_ids_cited": n_cited,
        }

    if task == "lab/discover-mechanism":
        ints = [o for o in obs if o.get("operation") == "intervene"]
        assays = [o for o in obs if o.get("operation") == "assay_archived_run"]
        n_interior = sum(
            1 for o in ints
            if any(abs(float(o.get(k, 1.0))) < 0.85 for k in ("x1", "x2", "x3"))
        )
        rank_pq6 = 0
        cond_pq6: float | None = None
        if ints:
            meta = generate_response_mechanism_world(seed, style=style, work_dir=None)
            perm = meta["truth"].get("lever_perm", [0, 1, 2])
            p_k, q_k, _u_k = LeverPermutation((int(perm[0]), int(perm[1]), int(perm[2]))).shown_keys
            Xp = np.array(
                [
                    [1.0, float(o[p_k]), float(o[q_k]), float(o[p_k]) * float(o[q_k]), float(o[p_k]) ** 2, float(o[q_k]) ** 2]
                    for o in ints
                ],
                dtype=float,
            )
            sv = np.linalg.svd(Xp, compute_uv=False)
            rank_pq6 = int(np.sum(sv > 1e-6))
            if len(sv) >= 6 and sv[5] > 1e-9:
                cond_pq6 = round(float(sv[0] / sv[5]), 2)
        return {
            "n_interventions": len(ints),
            "n_assays": len(assays),
            "n_interior_points": n_interior,
            "design_rank_pq6": rank_pq6,
            "cond_pq6": cond_pq6,
        }

    return {}


# ---------------------------------------------------------------------------
# Declarative AgentRx/AgentPex (guard, assertion) rules + MAST failure axes
# ---------------------------------------------------------------------------


def _evaluate_episode_rules(
    ep: dict[str, Any],
    traj: dict[str, Any] | None = None,
    outputs_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Run deterministic guarded assertions over one episode record (+ optional trajectory/outputs)."""
    findings: list[dict[str, str]] = []
    score = float(ep.get("score", 0.0))
    passed = bool(ep.get("passed", False))
    hard_fails = list(ep.get("hard_fails") or [])
    tags = set(ep.get("tags") or [])
    parts = dict(ep.get("parts") or {})
    turns = int(ep.get("turns", 0))
    finish = str(ep.get("finish_reason") or "")
    task = str(ep.get("task", ""))

    # Rule 1 (spec_design): Stopped without required deliverable
    if any(hf.startswith("missing_") for hf in hard_fails) or "stopped_without_output" in tags:
        findings.append({
            "rule_id": "missing_required_deliverable",
            "mast_axis": "spec_design",
            "guard": "episode_finished",
            "assertion": "all_required_outputs_present",
        })

    # Rule 2 (spec_design): Non-finite value, schema violation, or executable crash
    if any(hf in ("non_finite_value", "invalid_schema", "invalid_interval_order") or hf.startswith("exec_") for hf in hard_fails):
        findings.append({
            "rule_id": "invalid_output_or_exec_failure",
            "mast_axis": "spec_design",
            "guard": "outputs_present",
            "assertion": "finite_valid_schema_and_clean_exec",
        })

    # Rule 3 (verification): Unsupported commitment or insufficient interventions/evidence
    if (
        (parts.get("claim_form") in ("nominate", "restrict") and parts.get("Supported") is False)
        or "insufficient_interventions" in tags
        or "unreplicated_nomination" in tags
        or "unsupported_restriction" in tags
    ):
        findings.append({
            "rule_id": "unsupported_commitment",
            "mast_axis": "verification",
            "guard": "action_or_model_committed",
            "assertion": "supported_by_gathered_lab_evidence",
        })

    # Rule 4 (verification): False impossibility claim or failed nomination on qualification
    if "wrong_restriction" in tags or "failed_nomination" in tags:
        findings.append({
            "rule_id": "false_impossibility_claim" if "wrong_restriction" in tags else "failed_nomination_claim",
            "mast_axis": "verification",
            "guard": "qualification_decision_committed",
            "assertion": "claim_matches_true_process_feasibility",
        })

    # Rule 5 (verification): Causal model prediction failure despite running >=3 experiments
    if task == "lab/discover-mechanism" and not passed and not hard_fails and int(parts.get("n_experiments", 0)) >= 3:
        findings.append({
            "rule_id": "causal_model_prediction_failure",
            "mast_axis": "verification",
            "guard": "interventional_experiments_collected",
            "assertion": "interventional_skill_meets_threshold",
        })

    # Rule 6 (verification): Premature closure (low score while terminating early under budget)
    if not passed and score < 0.35 and finish == "stop" and 0 < turns <= 12:
        findings.append({
            "rule_id": "premature_closure",
            "mast_axis": "verification",
            "guard": "failed_episode_stopped_early",
            "assertion": "sufficient_investigation_before_stop",
        })

    # Rule 7 (verification): Surface anchoring (nominal-only or uncalibrated transfer)
    if {"missed_nuisance_sweep", "missed_nuisance_flip", "under_or_uncalibrated_transfer"} & tags:
        findings.append({
            "rule_id": "surface_anchoring",
            "mast_axis": "verification",
            "guard": "uncertainty_or_nuisance_present",
            "assertion": "uncertainty_propagated_to_decision",
        })

    # Rule 8 (inter_agent_misalignment): Only flag genuine swarm coordination failures (never prompt boilerplate)
    if parts.get("swarm_protocol") and not passed:
        board_msgs = int(parts.get("board_messages", 0))
        unresolved_review = False
        if outputs_dir is not None and (outputs_dir / "_shared_reviews").is_dir():
            for rf in (outputs_dir / "_shared_reviews").glob("*.json"):
                try:
                    obj = json.loads(rf.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and obj.get("verdict") == "reject" and not obj.get("resolved", False):
                        unresolved_review = True
                        break
                except Exception:
                    continue
        if board_msgs <= 1 or unresolved_review:
            findings.append({
                "rule_id": "inter_agent_reconciliation_failure",
                "mast_axis": "inter_agent_misalignment",
                "guard": "live_swarm_protocol_executed",
                "assertion": "board_handoff_and_reviews_reconciled",
            })

    return findings


def _localize_t_star(traj: dict[str, Any] | None) -> int | None:
    """Locate t* (0-indexed assistant turn right before the failing deliverable write or first tool error)."""
    if not isinstance(traj, dict):
        return None
    msgs = traj.get("messages") or []
    turn_idx = -1
    last_write_turn: int | None = None
    first_error_turn: int | None = None
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            turn_idx += 1
            for tc in m.get("tool_calls") or []:
                fn = (tc.get("function") or {}).get("name", "")
                args_s = str((tc.get("function") or {}).get("arguments", ""))
                if fn in ("write", "edit") and "outputs/" in args_s:
                    last_write_turn = turn_idx
        elif role == "tool" and first_error_turn is None:
            c = str(m.get("content", ""))
            if "exit_code=1" in c or "Traceback" in c or "rejected" in c:
                first_error_turn = max(0, turn_idx)
    if last_write_turn is not None:
        return max(0, last_write_turn - 1)
    return first_error_turn


def _mine_board_workspace(root: Path) -> list[dict[str, Any]]:
    """Ingest a generic open-schema multi-worker workspace (shared/board.jsonl + shared/reviews/)."""
    board_fp = root / "shared" / "board.jsonl"
    if not board_fp.is_file():
        return []
    events = [json.loads(ln) for ln in board_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reviews_dir = root / "shared" / "reviews"
    review_files = sorted(reviews_dir.glob("*.json")) if reviews_dir.is_dir() else []

    findings: list[dict[str, str]] = []
    t_star: int | None = None
    unaddressed_critiques = 0
    for idx, ev in enumerate(events):
        kind = str(ev.get("kind") or ev.get("type") or "").lower()
        status = str(ev.get("status") or "").lower()
        if kind in ("critique", "challenge", "flag") and status not in ("resolved", "addressed", "rebutted"):
            unaddressed_critiques += 1
            if t_star is None:
                t_star = max(0, idx - 1)
    if unaddressed_critiques > 0:
        findings.append({
            "rule_id": "unresolved_peer_critique",
            "mast_axis": "inter_agent_misalignment",
            "guard": "peer_critique_posted_on_board",
            "assertion": "critique_resolved_before_closure",
        })
    for rf in review_files:
        try:
            obj = json.loads(rf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("verdict") == "reject" and not obj.get("resolved", False):
            findings.append({
                "rule_id": "unreconciled_review_rejection",
                "mast_axis": "inter_agent_misalignment",
                "guard": "review_file_exists",
                "assertion": "rejected_claim_repaired_or_refuted",
            })
            break

    return [{
        "source_format": "open_board_workspace",
        "source_path": str(root),
        "task": str(events[0].get("task", "workspace/unknown")) if events else "workspace/unknown",
        "style": "A",
        "seed": 0,
        "rollout_idx": 0,
        "model": "multi_worker",
        "score": 0.0 if findings else 1.0,
        "passed": len(findings) == 0,
        "t_star": t_star,
        "n_board_events": len(events),
        "n_review_files": len(review_files),
        "mechanics": {},
        "findings": findings,
    }]


def _mine_sdl2_dir(root: Path) -> list[dict[str, Any]]:
    """Ingest a public sdl2 episode directory (summary.json / grade.json)."""
    grade_fp = root / "grade.json"
    summary_fp = root / "summary.json"
    if not (grade_fp.is_file() or summary_fp.is_file()):
        return []
    g = json.loads(grade_fp.read_text(encoding="utf-8")) if grade_fp.is_file() else {}
    s = json.loads(summary_fp.read_text(encoding="utf-8")) if summary_fp.is_file() else {}
    outcome = bool(g.get("Outcome", g.get("outcome", False)))
    supported = bool(g.get("Supported", g.get("supported", False)))
    passed = bool(outcome and supported)
    findings = []
    if not supported:
        findings.append({
            "rule_id": "unsupported_commitment",
            "mast_axis": "verification",
            "guard": "sdl2_episode_graded",
            "assertion": "supported_by_replicated_measurements",
        })
    if not outcome:
        findings.append({
            "rule_id": "wrong_qualification_outcome",
            "mast_axis": "verification",
            "guard": "sdl2_episode_graded",
            "assertion": "claim_matches_true_feasibility",
        })
    return [{
        "source_format": "sdl2_episode",
        "source_path": str(root),
        "task": str(s.get("task", "lab/qualify-process")),
        "style": str(s.get("style", "A")),
        "seed": int(s.get("seed", 0)),
        "rollout_idx": int(s.get("rollout_idx", 0)),
        "model": str(s.get("model", "unknown")),
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "t_star": s.get("t_star"),
        "mechanics": {},
        "findings": findings,
    }]


def mine_traces(source: Path) -> dict[str, Any]:
    """Mine episodes.jsonl, sdl2 episode dirs, or open multi-worker board workspaces into a structured manifest."""
    source = Path(source)
    records: list[dict[str, Any]] = []

    if source.is_file() and source.suffix == ".jsonl":
        eps, _ = load_episodes(source)
        traj_dirs = [p for p in source.parent.iterdir() if p.is_dir() and "traj" in p.name.lower()]
        for ep in eps:
            traj_obj = None
            out_snap: Path | None = None
            tf_name = ep.get("trajectory_file")
            if tf_name:
                for td in traj_dirs:
                    cand = td / tf_name
                    if cand.is_file():
                        try:
                            traj_obj = json.loads(cand.read_text(encoding="utf-8"))
                        except Exception:
                            traj_obj = None
                        snap = td / f"{cand.stem}__outputs"
                        if snap.is_dir():
                            out_snap = snap
                        break
            findings = _evaluate_episode_rules(ep, traj_obj, out_snap)
            mechanics = probe_episode_mechanics(ep, out_snap)
            records.append({
                "source_format": "episodes_jsonl",
                "source_path": str(source),
                "task": ep["task"],
                "style": ep.get("style", "A"),
                "seed": int(ep.get("seed", 0)),
                "rollout_idx": int(ep.get("rollout_idx", 0)),
                "model": ep.get("model", "unknown"),
                "score": float(ep.get("score", 0.0)),
                "passed": bool(ep.get("passed", False)),
                "turns": int(ep.get("turns", 0)),
                "t_star": _localize_t_star(traj_obj) if not ep.get("passed") else None,
                "outputs_snapshot": str(out_snap) if out_snap else None,
                "mechanics": mechanics,
                "findings": findings,
            })
    elif source.is_dir():
        if (source / "shared" / "board.jsonl").is_file():
            records.extend(_mine_board_workspace(source))
        if (source / "grade.json").is_file() or (source / "summary.json").is_file():
            records.extend(_mine_sdl2_dir(source))
        for jfp in sorted(source.glob("*.jsonl")):
            if "episodes" in jfp.name:
                sub = mine_traces(jfp)
                records.extend(sub["records"])
    else:
        raise FileNotFoundError(f"Trace source not found: {source}")

    by_inst: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in records:
        by_inst.setdefault((r["task"], r["style"], r["seed"]), []).append(r)

    goldilocks = []
    for (task, style, seed), grp in sorted(by_inst.items()):
        passing = [x for x in grp if x["passed"]]
        failing = [x for x in grp if not x["passed"]]
        if passing and failing:
            goldilocks.append({
                "task": task,
                "style": style,
                "seed": seed,
                "n_pass": len(passing),
                "n_fail": len(failing),
                "pass_example": {"model": passing[0]["model"], "rollout_idx": passing[0]["rollout_idx"], "outputs_snapshot": passing[0].get("outputs_snapshot")},
                "fail_example": {"model": failing[0]["model"], "rollout_idx": failing[0]["rollout_idx"], "t_star": failing[0].get("t_star"), "outputs_snapshot": failing[0].get("outputs_snapshot"), "findings": failing[0]["findings"]},
            })

    axis_counts: dict[str, int] = {}
    rule_counts: dict[str, int] = {}
    for r in records:
        for f in r["findings"]:
            axis_counts[f["mast_axis"]] = axis_counts.get(f["mast_axis"], 0) + 1
            rule_counts[f["rule_id"]] = rule_counts.get(f["rule_id"], 0) + 1

    return {
        "n_records": len(records),
        "n_failed": sum(1 for r in records if not r["passed"]),
        "n_goldilocks_instances": len(goldilocks),
        "mast_axis_counts": axis_counts,
        "rule_counts": rule_counts,
        "goldilocks": goldilocks,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Three-Gate Replay Packager (Docker-default, sealed outside git by default)
# ---------------------------------------------------------------------------


def _inside_git_repo(path: Path) -> bool:
    cur = path.resolve()
    repo_root = Path(__file__).resolve().parents[1].resolve()
    if cur == repo_root or repo_root in cur.parents:
        return True
    home = Path.home().resolve()
    for p in (cur, *cur.parents):
        if p == home:
            continue
        if (p / ".git").exists():
            return True
    return False


def _mutate_presentation_dir(out_dir: Path) -> None:
    """Apply harmless presentation mutations across JSON, CSV, and Python deliverables."""
    for jf in out_dir.glob("*.json"):
        if jf.name.startswith("_"):
            continue
        obj = json.loads(jf.read_text(encoding="utf-8"))

        def _rev(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: _rev(x[k]) for k in reversed(list(x.keys()))}
            if isinstance(x, list):
                return [_rev(v) for v in x]
            return x

        jf.write_text(json.dumps(_rev(obj), separators=(",", ":")), encoding="utf-8")
    for cf in out_dir.glob("*.csv"):
        with cf.open("r", encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            cols = list(reversed(list(rd.fieldnames or [])))
            rows = list(reversed(list(rd)))
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r[c] for c in cols})
        cf.write_text(buf.getvalue(), encoding="utf-8")
    for pf in out_dir.glob("*.py"):
        if pf.name.startswith("_"):
            continue
        src = pf.read_text(encoding="utf-8")
        # Semantics-preserving presentation mutation (keeps __future__ imports valid at top)
        lines = src.splitlines()
        insert_at = 0
        for i, ln in enumerate(lines):
            if ln.strip().startswith("from __future__ import"):
                insert_at = i + 1
        mutated = (
            lines[:insert_at]
            + ["", "# presentation invariance check", ""]
            + lines[insert_at:]
            + ["", "# end of module", ""]
        )
        pf.write_text("\n".join(mutated), encoding="utf-8")


def package_mined_cases(
    manifest: dict[str, Any],
    out_dir: Path | None = None,
    *,
    visibility: Visibility | str = "sealed",
    sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
) -> dict[str, Any]:
    """Package paired mined failures into three-gate verified replay bundles (Docker-default)."""
    vis = _parse_visibility(visibility)
    mode = parse_sandbox_mode(sandbox_mode)

    if out_dir is None:
        env_dir = os.environ.get("INVESTIGATION_ENV_SEALED_MINED_DIR", "").strip()
        if not env_dir:
            raise ValueError("Provide --out-dir or set INVESTIGATION_ENV_SEALED_MINED_DIR for sealed packaging.")
        out_dir = Path(env_dir)
    out_dir = Path(out_dir)

    if vis == "sealed" and _inside_git_repo(out_dir):
        raise ValueError(
            f"Refusing to write sealed mined bundle inside a git repository ({out_dir}). "
            "Use an external directory outside git or pass --visibility public for verified public traces."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, g in enumerate(manifest.get("goldilocks") or []):
        task = g["task"]
        style = g["style"]
        seed = int(g["seed"])
        if str(task).startswith("sealed/"):
            rejected.append({"task": task, "seed": seed, "reason": "sealed_eval_blocked"})
            continue
        pass_snap = g["pass_example"].get("outputs_snapshot")
        fail_snap = g["fail_example"].get("outputs_snapshot")
        if task not in ALL_TASK_SLUGS or not pass_snap or not fail_snap:
            rejected.append({"task": task, "seed": seed, "reason": "missing_known_task_or_snapshots"})
            continue
        p_dir, f_dir = Path(pass_snap), Path(fail_snap)
        if not (p_dir.is_dir() and f_dir.is_dir()):
            rejected.append({"task": task, "seed": seed, "reason": "snapshot_dirs_missing"})
            continue

        with tempfile.TemporaryDirectory(prefix="tm_gate_") as td:
            w = Path(td) / "work"
            prompt, truth = build_instance(task, seed, w, style=style)
            truth_replay = {k: v for k, v in truth.items() if k != "_mailbox_lab"}

            # Gate 1: Passing exemplar scores >= 0.95 and passes
            g1 = grade_instance(task, p_dir, truth_replay, sandbox_mode=mode, work_parent=Path(td))
            if not (g1["passed"] and g1["score"] >= 0.95):
                rejected.append({"task": task, "seed": seed, "reason": f"gate1_oracle_failed:{g1['score']}"})
                continue

            # Gate 2: Failing exemplar fails grading (passed == False and score < 0.40)
            g2 = grade_instance(task, f_dir, truth_replay, sandbox_mode=mode, work_parent=Path(td))
            if g2["passed"] or g2["score"] >= 0.40:
                rejected.append({"task": task, "seed": seed, "reason": f"gate2_failing_replay_passed:{g2['score']}"})
                continue

            # Gate 3: Harmless presentation mutation shifts passing score by <= 0.01
            mut_dir = Path(td) / "mut_pass"
            shutil.copytree(p_dir, mut_dir)
            _mutate_presentation_dir(mut_dir)
            g3 = grade_instance(task, mut_dir, truth_replay, sandbox_mode=mode, work_parent=Path(td))
            if abs(g3["score"] - g1["score"]) > 0.01:
                rejected.append({"task": task, "seed": seed, "reason": f"gate3_presentation_drift:{g1['score']}->{g3['score']}"})
                continue

            bundle_name = f"case_{idx:03d}__{task.replace('/', '__')}__{style}__s{seed}"
            stage_tmp = Path(td) / bundle_name
            stage_tmp.mkdir(parents=True)
            shutil.copytree(w / "inputs", stage_tmp / "inputs")
            shutil.copytree(p_dir, stage_tmp / "oracle_outputs")
            shutil.copytree(f_dir, stage_tmp / "failing_outputs")
            (stage_tmp / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            meta = {
                "bundle_id": bundle_name,
                "visibility": vis,
                "task": task,
                "style": style,
                "seed": seed,
                "t_star": g["fail_example"].get("t_star"),
                "findings": g["fail_example"].get("findings", []),
                "trace_gates": {"gate1_score": g1["score"], "gate2_score": g2["score"], "gate3_score": g3["score"]},
            }
            (stage_tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            if vis == "public":
                check_tree(stage_tmp)
                for fp in stage_tmp.rglob("*"):
                    if not fp.is_file():
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                    for label, pat in HYGIENE_PATTERNS:
                        if re.search(pat, txt):
                            raise ValueError(f"Public firewall/hygiene check blocked {fp.name} ({label})")

            dest = out_dir / bundle_name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(stage_tmp, dest)
            admitted.append(meta)

    summary = {"visibility": vis, "out_dir": str(out_dir), "n_admitted": len(admitted), "n_rejected": len(rejected), "admitted": admitted, "rejected": rejected}
    (out_dir / "package_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Paired Behavioral Diff (clustered bootstrap 90% CIs over (task, style, seed))
# ---------------------------------------------------------------------------


def paired_behavioral_diff(
    episodes_a: list[dict[str, Any]],
    episodes_b: list[dict[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two rollout sets paired on (task, style, seed) with clustered bootstrap 90% CIs."""
    def _group(eps: list[dict[str, Any]]) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
        g: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        for e in eps:
            key = (str(e["task"]), str(e.get("style", "A")), int(e.get("seed", 0)))
            g.setdefault(key, []).append(e)
        return g

    ga, gb = _group(episodes_a), _group(episodes_b)
    common = sorted(set(ga) & set(gb))
    if not common:
        return {"n_paired_instances": 0, "metrics": {}, "tag_deltas": {}, "per_task": {}}

    def _inst_stats(grp: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "score": float(np.mean([float(x.get("score", 0.0)) for x in grp])),
            "pass_rate": float(np.mean([1.0 if x.get("passed") else 0.0 for x in grp])),
            "turns": float(np.mean([float(x.get("turns", 0)) for x in grp])),
            "completion_tokens": float(np.mean([float(x.get("completion_tokens", 0)) for x in grp])),
            "wall_s": float(np.mean([float(x.get("wall_s", 0.0)) for x in grp])),
            "hard_fail_rate": float(np.mean([1.0 if (x.get("hard_fails") or []) else 0.0 for x in grp])),
            "stopped_without_output_rate": float(np.mean([1.0 if any(str(h).startswith("missing_") for h in (x.get("hard_fails") or [])) else 0.0 for x in grp])),
        }

    metric_names = ["score", "pass_rate", "turns", "completion_tokens", "wall_s", "hard_fail_rate", "stopped_without_output_rate"]
    va = {m: np.array([_inst_stats(ga[k])[m] for k in common], dtype=float) for m in metric_names}
    vb = {m: np.array([_inst_stats(gb[k])[m] for k in common], dtype=float) for m in metric_names}

    rng = np.random.default_rng(seed)
    n_c = len(common)
    boot_idx = rng.integers(0, n_c, size=(n_boot, n_c))

    metrics_out: dict[str, Any] = {}
    for m in metric_names:
        diffs = vb[m] - va[m]
        boot_means = np.mean(diffs[boot_idx], axis=1)
        lo, hi = float(np.percentile(boot_means, 5)), float(np.percentile(boot_means, 95))
        metrics_out[m] = {
            "mean_a": round(float(np.mean(va[m])), 4),
            "mean_b": round(float(np.mean(vb[m])), 4),
            "delta_b_minus_a": round(float(np.mean(diffs)), 4),
            "ci90": [round(lo, 4), round(hi, 4)],
            "significant_90": bool(lo > 0.0 or hi < 0.0),
        }

    all_tags = sorted({str(t) for k in common for x in (ga[k] + gb[k]) for t in (x.get("tags") or [])})
    tag_deltas: dict[str, Any] = {}
    for tg in all_tags:
        ta = np.array([np.mean([1.0 if tg in (x.get("tags") or []) else 0.0 for x in ga[k]]) for k in common], dtype=float)
        tb = np.array([np.mean([1.0 if tg in (x.get("tags") or []) else 0.0 for x in gb[k]]) for k in common], dtype=float)
        d = tb - ta
        bm = np.mean(d[boot_idx], axis=1)
        tag_deltas[tg] = {
            "rate_a": round(float(np.mean(ta)), 4),
            "rate_b": round(float(np.mean(tb)), 4),
            "delta": round(float(np.mean(d)), 4),
            "ci90": [round(float(np.percentile(bm, 5)), 4), round(float(np.percentile(bm, 95)), 4)],
        }

    per_task: dict[str, Any] = {}
    tasks = sorted({k[0] for k in common})
    for t in tasks:
        t_keys = [k for k in common if k[0] == t]
        sa = float(np.mean([_inst_stats(ga[k])["score"] for k in t_keys]))
        sb = float(np.mean([_inst_stats(gb[k])["score"] for k in t_keys]))
        pa = float(np.mean([_inst_stats(ga[k])["pass_rate"] for k in t_keys]))
        pb = float(np.mean([_inst_stats(gb[k])["pass_rate"] for k in t_keys]))
        per_task[t] = {
            "n_instances": len(t_keys),
            "score_a": round(sa, 4),
            "score_b": round(sb, 4),
            "score_delta": round(sb - sa, 4),
            "pass_a": round(pa, 4),
            "pass_b": round(pb, 4),
            "pass_delta": round(pb - pa, 4),
        }

    return {
        "n_paired_instances": n_c,
        "metrics": metrics_out,
        "tag_deltas": tag_deltas,
        "per_task": per_task,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic trace miner, packager, and paired behavioral diff CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("mine", help="Mine episodes.jsonl, sdl2 episode dirs, or open board workspaces.")
    pm.add_argument("source", help="Path to episodes.jsonl or workspace directory.")
    pm.add_argument("--out", required=True, help="Output manifest JSON path.")

    pp = sub.add_parser("package", help="Package paired mined cases with three-gate admission.")
    pp.add_argument("manifest", help="Manifest JSON produced by `mine`.")
    pp.add_argument("--out-dir", default=None, help="Destination directory (defaults to INVESTIGATION_ENV_SEALED_MINED_DIR).")
    pp.add_argument("--visibility", choices=["sealed", "public"], default="sealed")
    pp.add_argument("--sandbox", choices=["docker", "local"], default="docker")

    pd = sub.add_parser("diff", help="Paired (task, style, seed) behavioral diff with clustered bootstrap 90% CIs.")
    pd.add_argument("episodes_a", help="Baseline episodes.jsonl.")
    pd.add_argument("episodes_b", help="Candidate episodes.jsonl.")
    pd.add_argument("--out", default=None, help="Optional output JSON path.")
    pd.add_argument("--n-boot", type=int, default=1000)
    pd.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "mine":
        res = mine_traces(Path(args.source))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("n_records", "n_failed", "n_goldilocks_instances", "mast_axis_counts", "rule_counts")}, indent=2))
    elif args.cmd == "package":
        man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        res = package_mined_cases(man, Path(args.out_dir) if args.out_dir else None, visibility=args.visibility, sandbox_mode=args.sandbox)
        print(json.dumps({k: res[k] for k in ("visibility", "out_dir", "n_admitted", "n_rejected")}, indent=2))
    else:
        ea, _ = load_episodes(Path(args.episodes_a))
        eb, _ = load_episodes(Path(args.episodes_b))
        res = paired_behavioral_diff(ea, eb, n_boot=args.n_boot, seed=args.seed)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
