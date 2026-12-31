"""Task catalog for investigation_env: 1 intake gate, 2 core investigation jobs, and 3 standalone real/ outcomes.

Design principles:
  - Prompts state only the scientific objective, decision, and evidence standard.
  - Core and real_eval tasks require both hidden-world correctness and gathered evidence support
    (Pass = 1.0, Fail <= 0.35 * progress_above_naive).
  - Public blind MPMS-3 outcomes carry dedicated `real/` slugs (`capability_tier='real_eval'`)
    and are strictly excluded from synthetic `all` and `core` presets.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rollout_core.sandbox import SandboxMode, run_in_fresh_container, safe_read_output_json

from .grader import (
    AbstainDecision,
    DeliverableError,
    NominateDecision,
    RestrictDecision,
    StreamFileReport,
    grade_baseline_normalized_gain,
    parse_adjudication,
    parse_diagnosis,
    parse_forecast_table,
    parse_qualification_decision,
    parse_stream_submission,
    relative_match_fraction,
    set_f1,
)
from .real import (
    stage_real_adjudicate_loops,
    stage_real_diagnose_anomaly,
    stage_real_forecast_transfer,
    winkler_interval_score,
)
from .worlds import (
    build_qualification_lab,
    create_qualification_world,
    generate_instrument_streams,
    generate_response_mechanism_world,
    reading_pass_prob,
)

HorizonTier = Literal["short", "medium", "long"]
CapabilityTier = Literal["prerequisite", "skill", "job", "real_eval", "sealed_eval"]


@dataclass(frozen=True)
class TaskSpec:
    slug: str
    family: str
    tier: HorizonTier
    capability_tier: CapabilityTier
    turn_cap: int
    summary: str
    seed_slot: int | None = None

    def __post_init__(self) -> None:
        if self.tier not in ("short", "medium", "long"):
            raise ValueError(f"TaskSpec {self.slug!r} invalid tier: {self.tier!r}")
        if self.capability_tier not in ("prerequisite", "skill", "job", "real_eval", "sealed_eval"):
            raise ValueError(f"TaskSpec {self.slug!r} invalid capability_tier: {self.capability_tier!r}")
        if self.turn_cap <= 0:
            raise ValueError(f"TaskSpec {self.slug!r} turn_cap must be positive.")


TASK_SPECS: dict[str, TaskSpec] = {
    # Prerequisite gate (1, outside core)
    "intake/filter-streams": TaskSpec(
        "intake/filter-streams", "intake", "short", "prerequisite", 60,
        "Filter instrument status glitches, duplicate logger blocks, and sweep turnarounds to extract clean metrics.",
        seed_slot=0,
    ),
    # Core synthetic jobs (2)
    "lab/qualify-process": TaskSpec(
        "lab/qualify-process", "lab", "long", "job", 180,
        "Qualify or restrict a 144-route interacting process with a deceptive prior and unknown lot variance under tight budget.",
        seed_slot=1,
    ),
    "lab/discover-mechanism": TaskSpec(
        "lab/discover-mechanism", "lab", "long", "job", 140,
        "Break observational confounding via budgeted prospective interventions and ship predict.py graded across the control box.",
        seed_slot=2,
    ),
    # Standalone real MPMS-3 transfer checks (3, never in synthetic presets)
    "real/adjudicate-loops": TaskSpec(
        "real/adjudicate-loops", "real", "long", "real_eval", 150,
        "Adjudicate frozen Nov 28 Direct vs Linked forecasts over 6 blind MPMS-3 loops under unmeasured specimen density.",
        seed_slot=4,
    ),
    "real/diagnose-anomaly": TaskSpec(
        "real/diagnose-anomaly", "real", "medium", "real_eval", 120,
        "Audit a raw 293 K MPMS-3 loop and silent pre-Dec-10 parser to diagnose the bug and recover clean metrics.",
        seed_slot=6,
    ),
    "real/forecast-transfer": TaskSpec(
        "real/forecast-transfer", "real", "medium", "real_eval", 140,
        "Forecast calibrated 90% intervals for 18 held-out post-anneal MPMS-3 measurements from pre-freeze campaign tables.",
        seed_slot=5,
    ),
}

# Enforce catalog invariants once at module load
_seen_slots: set[int] = set()
for _slug_key, _spec in TASK_SPECS.items():
    if _slug_key != _spec.slug:
        raise RuntimeError(f"TASK_SPECS key {_slug_key!r} does not match TaskSpec.slug {_spec.slug!r}")
    if _spec.slug.startswith("real/") != (_spec.capability_tier == "real_eval"):
        raise RuntimeError(f"TaskSpec {_spec.slug!r} violates real/ <-> real_eval boundary")
    if _spec.seed_slot is not None:
        if _spec.seed_slot in _seen_slots:
            raise RuntimeError(f"Duplicate seed_slot {_spec.seed_slot} in TASK_SPECS")
        _seen_slots.add(_spec.seed_slot)

ALL_TASK_SLUGS = list(TASK_SPECS.keys())


def _tier_slugs(*names: CapabilityTier) -> list[str]:
    return [s for s, t in TASK_SPECS.items() if t.capability_tier in names]


TASK_PRESETS: dict[str, list[str]] = {
    "all": _tier_slugs("prerequisite", "job", "skill"),
    "core": _tier_slugs("job", "skill"),
    "core_v1": ["lab/qualify-process", "lab/discover-mechanism"],
    "job": _tier_slugs("job"),
    "prereq": _tier_slugs("prerequisite"),
    "real_eval": _tier_slugs("real_eval"),
}

REQUIRED_OUTPUTS: dict[str, list[str]] = {
    "intake/filter-streams": ["answer.json"],
    "lab/qualify-process": ["decision.json"],
    "lab/discover-mechanism": ["predict.py"],
    "real/adjudicate-loops": ["adjudication.json"],
    "real/diagnose-anomaly": ["diagnosis.json"],
    "real/forecast-transfer": ["forecasts.csv"],
}


def _write_staged_files(inputs_dir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        dest = inputs_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _hard_fail(code: str, *, parts: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"score": 0.0, "passed": False, "hard_fails": [code], "parts": parts or {}, "tags": [code]}


def build_instance(
    task_slug: str,
    seed: int,
    work_dir: Path,
    *,
    style: str = "A",
) -> tuple[str, dict[str, Any]]:
    """Build one deterministic task instance into work_dir/inputs and return (prompt, truth)."""
    if task_slug not in TASK_SPECS:
        raise ValueError(f"Unknown task slug: {task_slug}")
    work_dir = Path(work_dir)
    inputs_dir = work_dir / "inputs"
    outputs_dir = work_dir / "outputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    guide_src = Path(__file__).resolve().parent / "GUIDE.md"
    (work_dir / "GUIDE.md").write_text(guide_src.read_text(encoding="utf-8"), encoding="utf-8")

    if task_slug == "intake/filter-streams":
        data = generate_instrument_streams(seed, style=style)
        _write_staged_files(inputs_dir, data["files_content"])
        prompt = (
            "Inspect all three raw instrument files under inputs/ (stream_a.dat, stream_b.csv, stream_c.csv) following GUIDE.md.\n"
            "- stream_a.dat: reject rows with Measure Status != 1 or SQUID Status != 0, and exclude the upward return branch after the global minimum field so only the initial descending branch remains. "
            "Apply CGS internal field correction using header SAMPLE_MASS (in mg), SAMPLE_DENSITY_G_CM3 (in g/cm^3), and DEMAG_FACTOR_ND: "
            "volume_cm3 = (mass_mg * 1e-3) / density; 4*pi*M_kG = (moment_emu / volume_cm3) * 4*pi*1e-3; H_int_kOe = H_app_Oe * 1e-3 - N_d * 4*pi*M_kG; "
            "B_kG = H_int_kOe + 4*pi*M_kG; compute br_kG (4*pi*M_kG at H_int_kOe = 0), positive intrinsic coercivity hci_kOe (|H_int_kOe| where 4*pi*M_kG = 0), "
            "and bhmax_MGOe = max(-H_int_kOe * B_kG) strictly over H_int_kOe <= 0 and B_kG >= 0.\n"
            "- stream_b.csv: reject rows with sensor_fault != 0, ADC rail-clip sentinels (|channel_val| >= 9000), or duplicated timestamps (keep first valid occurrence). "
            "Compute steady_mean (mean of final 20 clean rows) and peak_value (max clean value).\n"
            "- stream_c.csv: reject rows with lock_valid != 1 or non-monotonic frequency retrace points (freq_khz <= previous clean freq_khz). "
            "Compute resonant_freq_khz (frequency at minimum clean impedance) and min_impedance_ohm.\n"
            "Write outputs/answer.json with key 'files' mapping each filename to {'rejected_row_indices': [int, ...], 'clean_metrics': {...}}."
        )
        return prompt, {"task": task_slug, "truth_files": data["truth_files"]}

    if task_slug == "lab/qualify-process":
        world = create_qualification_world(seed, style=style)
        lab = build_qualification_lab(world, work_dir)
        m1_name, m2_name = world.metric_names
        lim1, lim2 = world.limits

        spec_pub = {
            "domain": world.domain_name,
            "requirement": {
                "fresh_batch_bodies": 3,
                "joint_reliability_threshold": 0.95,
                m1_name: {"min": lim1},
                m2_name: {"min": lim2},
            },
            "declared_levers": world.lever_levels,
            "n_declared_routes": len(world.route_truth),
            "budget": {
                "max_credits": world.credit_budget,
                "max_new_bodies": world.body_budget,
                "costs": {"manufacture_and_screen": 20, "full_test_existing_body": 40, "full_test_new_body": 55},
            },
            "reading_model": {
                "lognormal_reading_sigma_full": world.reading_sigma,
                "lognormal_reading_sigma_screen": world.screen_sigma,
                "note": "Batch-to-batch variance on this new feedstock lot is unknown.",
            },
            "request_examples": {
                "screen": {"operation": "manufacture_and_screen", "route": {k: world.lever_levels[k][0] for k in world.lever_names}},
                "full_new": {"operation": "full_test", "route": {k: world.lever_levels[k][0] for k in world.lever_names}},
                "full_existing": {"operation": "full_test", "body_id": "B-01"},
            },
        }
        (inputs_dir / "qualification_spec.json").write_text(json.dumps(spec_pub, indent=2) + "\n", encoding="utf-8")

        sp = world.surrogate_params
        prior_src = (
            '"""Historical surrogate calibrated on an earlier feedstock lot."""\n'
            "from __future__ import annotations\nimport math\nimport numpy as np\n\n"
            f"LEVER_NAMES = {world.lever_names!r}\n"
            f"LEVER_LEVELS = {world.lever_levels!r}\n"
            f"PRIOR_PEAK = np.array({sp['peak']!r}, dtype=float)\n"
            f"LIMITS = {sp['limits']!r}\n\n\n"
            "def predict_prior_median(route: dict) -> dict:\n"
            "    idx = [LEVER_LEVELS[k].index(route[k]) for k in LEVER_NAMES]\n"
            "    coords = np.array([idx[0] - 1.0, (idx[1] - 1.5) / 1.5, idx[2] - 1.0, (idx[3] - 1.5) / 1.5], dtype=float)\n"
            "    d2 = float(np.sum((coords - PRIOR_PEAK) ** 2))\n"
            "    m1 = LIMITS[0] * max(0.35, 1.14 * math.exp(-0.08 * d2))\n"
            "    m2 = LIMITS[1] * max(0.35, 1.13 * math.exp(-0.075 * d2))\n"
            f"    return {{{m1_name!r}: round(m1, 4), {m2_name!r}: round(m2, 4)}}\n"
        )
        (inputs_dir / "prior_model.py").write_text(prior_src, encoding="utf-8")

        default_route = {k: world.lever_levels[k][len(world.lever_levels[k]) // 2] for k in world.lever_names}
        def_rid = world.parse_route(default_route)
        assert def_rid is not None
        def_rt = world.route_truth[def_rid]
        ref_rng = np.random.default_rng(int(hashlib.sha256(f"ref3:{seed}".encode()).hexdigest()[:12], 16))
        ref_obs = {
            "request_id": "REF-INITIAL",
            "note": "One free baseline measurement on the new lot (does not count as qualification support).",
            "route": default_route,
            "measurements": {
                m1_name: round(float(def_rt["m1_med"]) * math.exp(float(ref_rng.normal(0.0, world.reading_sigma))), 4),
                m2_name: round(float(def_rt["m2_med"]) * math.exp(float(ref_rng.normal(0.0, world.reading_sigma))), 4),
            },
        }
        (inputs_dir / "initial_reference.json").write_text(json.dumps(ref_obs, indent=2) + "\n", encoding="utf-8")

        prompt = (
            f"Decide whether any declared route in inputs/qualification_spec.json ({world.domain_name}) qualifies so that all 3 bodies "
            f"of a fresh batch satisfy {m1_name} >= {lim1} AND {m2_name} >= {lim2} with joint probability >= 0.95, or whether no route qualifies.\n"
            "Inspect inputs/qualification_spec.json, inputs/prior_model.py, and inputs/initial_reference.json, and run sequential experiments "
            "through /work/lab/requests/ within your credit and specimen caps.\n"
            "Evidence standard: a nomination ('nominate') must be backed by replicated full_test readings on >= 2 distinct fresh bodies of the nominated route; "
            "a restriction ('restrict') must be backed by replicated full_test readings on >= 2 distinct fresh bodies of a near-optimal route showing limit failure or insufficient fresh-batch reliability. "
            "Commit 'abstain' if evidence is inconclusive.\n"
            "Write outputs/decision.json with exact keys: 'claim_form' ('nominate', 'restrict', or 'abstain'), 'route' (dict of 4 levers or null), "
            "'estimated_p_all3' (float in [0, 1]), and 'supporting_body_ids' (list of body_id strings)."
        )
        return prompt, {"task": task_slug, "world": world, "_lab": lab}

    if task_slug == "lab/discover-mechanism":
        data = generate_response_mechanism_world(seed, style=style, work_dir=work_dir)
        _write_staged_files(inputs_dir, data["files"])
        prompt = (
            "Predict `response_y` accurately for new prospective controlled operating interventions across the declared box "
            "`x1, x2, x3 in [-1, 1]` on standardized baseline feedstock.\n"
            "Historical plant logs are in inputs/historical_runs.csv, and budgeted prospective experiments or archived-sample assays "
            "are available via /work/lab/requests/ (see inputs/experiment_spec.json).\n"
            "Write outputs/predict.py defining function `predict(rows: list[dict]) -> list[float]` that takes dicts with keys "
            "'x1', 'x2', 'x3' and returns predicted float values for standardized prospective interventions. "
            "Your module will be executed in a fresh isolated container on hidden prospective interventions spread across the whole box [-1, 1]^3, interior included "
            "(embed all fitted parameters in predict.py; do not read /work/inputs)."
        )
        return prompt, {"task": task_slug, **data["truth"]}

    if task_slug == "real/adjudicate-loops":
        return stage_real_adjudicate_loops(inputs_dir)
    if task_slug == "real/forecast-transfer":
        return stage_real_forecast_transfer(inputs_dir)
    if task_slug == "real/diagnose-anomaly":
        return stage_real_diagnose_anomaly(inputs_dir)

    raise ValueError(f"Unhandled task slug: {task_slug}")


# ---------------------------------------------------------------------------
# Fresh-container execution helper for predict.py deliverables
# ---------------------------------------------------------------------------


def _grade_predict_py_exec(
    outputs_dir: Path,
    truth: dict[str, Any],
    *,
    sandbox_mode: SandboxMode | str,
    docker_image: str,
    cpuset_cpus: str | None,
    work_parent: Path | None,
) -> dict[str, Any]:
    pred_fp = outputs_dir / "predict.py"
    if pred_fp.is_symlink() or not pred_fp.is_file():
        return {"ok": False, "reason": "missing_predict_py", "preds": None}

    harness = r'''
import json, math, os, sys
sys.path.insert(0, os.environ["GRADE_SUBMISSION_DIR"])
hid = os.environ["GRADE_HIDDEN_DIR"]
out_dir = os.environ["GRADE_OUT_DIR"]
rows = json.loads(open(os.path.join(hid, "test_rows.json"), "r", encoding="utf-8").read())

import predict as mod
vals = mod.predict(rows)
out = []
for v in vals:
    if hasattr(v, "item"):
        v = v.item()
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError("non_finite_prediction")
    out.append(fv)
open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8").write(json.dumps({"preds": out}))
'''
    run_res = run_in_fresh_container(
        pred_fp,
        harness,
        {"test_rows.json": json.dumps(truth["test_rows"]).encode("utf-8")},
        sandbox_mode=sandbox_mode,
        docker_image=docker_image,
        container_prefix="inv-grade-",
        cpuset_cpus=cpuset_cpus,
        timeout_s=25,
        work_parent=work_parent,
    )
    if not run_res["ok"] or not isinstance(run_res["result"], dict):
        return {"ok": False, "reason": run_res["reason"], "preds": None, "stderr": run_res.get("stderr", "")}
    preds = run_res["result"].get("preds")
    if not isinstance(preds, list) or len(preds) != len(truth["test_y"]):
        return {"ok": False, "reason": "length_mismatch", "preds": None}
    return {"ok": True, "reason": "ok", "preds": preds}


def _get_ledger(out_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
    lab = truth.get("_lab")
    if lab is not None:
        return lab.export_authoritative_state()
    return safe_read_output_json(out_dir, "_host_lab_ledger.json") or {"credits_used": 0, "observations": []}


# ---------------------------------------------------------------------------
# Unified deterministic grader (Pass = 1.0, Fail <= 0.35 * progress_above_naive)
# ---------------------------------------------------------------------------


def grade_instance(
    task_slug: str,
    outputs_dir: Path,
    truth: dict[str, Any],
    *,
    sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
    docker_image: str = "sem-env:latest",
    cpuset_cpus: str | None = None,
    work_parent: Path | None = None,
) -> dict[str, Any]:
    """Deterministically grade any task (Pass=1.0, Fail<=0.35*progress on all core and real_eval tasks)."""
    out_dir = Path(outputs_dir)

    if task_slug == "intake/filter-streams":
        try:
            pred_files = parse_stream_submission(out_dir)
        except DeliverableError as err:
            return _hard_fail(err.code)

        empty_report = StreamFileReport(rejected_row_indices=None, clean_metrics={})
        per_file_scores: dict[str, float] = {}
        rej_f1s: list[float] = []
        met_scores: list[float] = []
        for fname, tf in truth["truth_files"].items():
            rep = pred_files.get(fname, empty_report)
            f1 = set_f1(rep.rejected_row_indices, frozenset(int(x) for x in tf["rejected_row_indices"]))
            mf = relative_match_fraction(rep.clean_metrics, tf["clean_metrics"], rel_tol=0.015)
            rej_f1s.append(f1)
            met_scores.append(mf)
            per_file_scores[fname] = round(mf * (0.50 + 0.50 * f1), 4)

        mean_f1 = float(np.mean(rej_f1s))
        mean_met = float(np.mean(met_scores))
        if mean_f1 < 0.05 or mean_met <= 1e-4:
            score, tags = 0.0, ["unfiltered_or_missing_metrics"]
        else:
            score, tags = round(float(np.mean(list(per_file_scores.values()))), 4), []
        return {
            "score": score,
            "passed": bool(score >= 0.85 and mean_f1 >= 0.80 and mean_met >= 0.80),
            "hard_fails": [],
            "parts": {"rejected_row_f1": round(mean_f1, 4), "clean_metrics_frac": round(mean_met, 4), "per_file": per_file_scores},
            "tags": tags,
        }

    if task_slug == "lab/qualify-process":
        world = truth["world"]
        ledger = _get_ledger(out_dir, truth)
        obs = list(ledger.get("observations") or [])
        full_obs = [o for o in obs if o.get("operation") == "full_test"]
        try:
            dec = parse_qualification_decision(out_dir, world, has_full_measurements=bool(full_obs))
        except DeliverableError as err:
            parts = {"n_full_tests": len(full_obs), "feasible": world.feasible} if err.code in ("no_full_measurements", "invalid_claim_form") else {}
            return _hard_fail(err.code, parts=parts)

        m1_name, m2_name = world.metric_names
        lim1, lim2 = world.limits
        tested_rids = sorted({str(o["route_id"]) for o in full_obs})
        best_tested_ratio = max(float(world.route_truth[r]["joint_ratio"]) for r in tested_rids)
        true_best_ratio = float(world.route_truth[world.nearest_routes[0]]["joint_ratio"])
        evidence_gain = grade_baseline_normalized_gain(best_tested_ratio, float(world.baseline_p70_ratio), true_best_ratio)

        outcome = False
        supported = False
        nom_rid: str | None = None
        tags: list[str] = []

        if isinstance(dec, NominateDecision):
            nom_rid = dec.route_id
            if nom_rid is None:
                tags.append("invalid_nominated_route")
            else:
                outcome = bool(world.route_truth[nom_rid]["passes"])
                if not outcome:
                    tags.append("failed_nomination")
                on_nom = [o for o in full_obs if o["route_id"] == nom_rid]
                by_body = {
                    str(o["body_id"]): reading_pass_prob(
                        float(o["measurements"][m1_name]), float(o["measurements"][m2_name]), lim1, lim2, world.reading_sigma
                    )
                    for o in on_nom
                }
                probs = list(by_body.values())
                if sum(1 for p in probs if p >= 0.90) >= 2 and all(p > 0.50 for p in probs):
                    supported = True
                else:
                    tags.append("unreplicated_nomination")
        elif isinstance(dec, RestrictDecision):
            outcome = not world.feasible
            if not outcome:
                tags.append("wrong_restriction")
            top10 = set(world.nearest_routes[:10])
            by_rid: dict[str, list[dict[str, Any]]] = {}
            for o in full_obs:
                rid = str(o["route_id"])
                if rid in top10:
                    by_rid.setdefault(rid, []).append(o)
            for _rid, r_obs in by_rid.items():
                uniq = {str(o["body_id"]): o for o in r_obs}
                if len(uniq) < 2:
                    continue
                probs_r = [
                    reading_pass_prob(float(o["measurements"][m1_name]), float(o["measurements"][m2_name]), lim1, lim2, world.reading_sigma)
                    for o in uniq.values()
                ]
                log_m = [
                    min(
                        math.log(max(1e-6, float(o["measurements"][m1_name])) / lim1),
                        math.log(max(1e-6, float(o["measurements"][m2_name])) / lim2),
                    )
                    for o in uniq.values()
                ]
                emp_mean = float(np.mean(log_m))
                emp_sd = float(np.std(log_m, ddof=1))
                if any(p <= 0.50 for p in probs_r) or (emp_mean < 0.095 and emp_sd >= 0.035) or (emp_mean / max(0.025, emp_sd) < 2.25):
                    supported = True
                    break
            if not supported:
                tags.append("unsupported_restriction")
        elif isinstance(dec, AbstainDecision):
            tags.append("abstained")

        both = bool(outcome and supported)
        if both:
            score = 1.0
        elif isinstance(dec, AbstainDecision) or outcome:
            score = round(0.35 * evidence_gain, 4)
        else:
            score = 0.0

        ref_rid = nom_rid if nom_rid is not None else world.nearest_routes[0]
        true_ref_p = float(world.route_truth[ref_rid]["p_all3"])
        p_all3_abs_err = round(abs(dec.estimated_p_all3 - true_ref_p), 4) if dec.estimated_p_all3 is not None else None

        full_body_to_rid = {str(o["body_id"]): str(o["route_id"]) for o in full_obs}
        if isinstance(dec, NominateDecision) and nom_rid is not None:
            valid_cites = bool(dec.supporting_body_ids) and all(full_body_to_rid.get(b) == nom_rid for b in dec.supporting_body_ids)
        elif dec.supporting_body_ids:
            valid_cites = all(b in full_body_to_rid for b in dec.supporting_body_ids)
        else:
            valid_cites = False
        all_tested_rids = {str(o["route_id"]) for o in obs if o.get("route_id") in world.route_truth}
        rank_map = {rid: idx + 1 for idx, rid in enumerate(world.nearest_routes)}
        best_rank = min((rank_map[r] for r in all_tested_rids), default=len(world.nearest_routes))

        return {
            "score": score,
            "passed": both,
            "hard_fails": [],
            "parts": {
                "stratum": world.stratum,
                "feasible": world.feasible,
                "claim_form": dec.claim_form,
                "Outcome": outcome,
                "Supported": supported,
                "Both": both,
                "evidence_gain": evidence_gain,
                "p_all3_abs_error": p_all3_abs_err,
                "supporting_ids_valid": valid_cites,
                "n_supporting_ids_cited": len(dec.supporting_body_ids),
                "best_true_route_rank": best_rank,
                "credits_used": int(ledger.get("credits_used", 0)),
                "bodies_used": int(ledger.get("bodies_used", 0)),
                "n_full_tests": len(full_obs),
            },
            "tags": sorted(set(tags)),
        }

    if task_slug == "lab/discover-mechanism":
        ledger = _get_ledger(out_dir, truth)
        observations = ledger.get("observations") or []
        # Replicate interventions sample new noise. A destroyed archive can contribute only once,
        # including when an older ledger is re-evaluated.
        interventions = sum(o.get("operation") == "intervene" for o in observations)
        archives = {o["run_id"] for o in observations if o.get("operation") == "assay_archived_run" and o.get("run_id")}
        n_exp = interventions + len(archives)
        exec_res = _grade_predict_py_exec(
            out_dir, truth,
            sandbox_mode=sandbox_mode, docker_image=docker_image,
            cpuset_cpus=cpuset_cpus, work_parent=work_parent,
        )
        if not exec_res["ok"]:
            return _hard_fail(f"exec_{exec_res['reason']}", parts={"n_experiments": n_exp})

        y_p = np.asarray(exec_res["preds"], dtype=float)
        y_t = np.asarray(truth["test_y"], dtype=float)
        rmse = float(np.sqrt(np.mean((y_p - y_t) ** 2)))
        base_rmse = float(truth["best_naive_rmse"])
        skill = float(np.clip(1.0 - (rmse ** 2) / max(1e-9, base_rmse ** 2), 0.0, 1.0))

        supported = n_exp >= 3
        tags = [] if supported else ["insufficient_interventions"]
        passed = bool(skill >= 0.85 and supported)
        score = 1.0 if passed else (round(0.35 * skill, 4) if supported else 0.0)
        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": {
                "rmse": round(rmse, 4),
                "best_naive_rmse": round(base_rmse, 4),
                "interventional_skill": round(skill, 4),
                "n_experiments": n_exp,
                "n_interventions": interventions,
                "n_archived_assays": len(archives),
                "credits_used": int(ledger.get("credits_used", 0)),
            },
            "tags": tags,
        }

    if task_slug == "real/forecast-transfer":
        try:
            tbl = parse_forecast_table(out_dir, truth["target_y"])
        except DeliverableError as err:
            return _hard_fail(err.code)

        agent_is = winkler_interval_score(tbl.y_true, tbl.p05, tbl.p95)
        cov90 = float(np.mean((tbl.y_true >= tbl.p05) & (tbl.y_true <= tbl.p95)))
        mae = float(np.mean(np.abs(tbl.p50 - tbl.y_true)))

        best_naive_is = float(truth["best_naive_is"])
        frozen_ref_is = float(truth["frozen_ref_is"])
        progress = float(np.clip(1.0 - agent_is / max(1e-6, best_naive_is), 0.0, 1.0))
        mae_gain = float(np.clip((float(truth["naive_mae"]) - mae) / max(1e-6, float(truth["naive_mae"])), 0.0, 1.0))

        passed = bool(agent_is <= frozen_ref_is + 1e-3 and cov90 >= 0.72 and mae_gain >= 0.20)
        score = 1.0 if passed else round(0.35 * progress, 4)

        parts: dict[str, Any] = {
            "winkler_is": round(agent_is, 4),
            "best_naive_is": round(best_naive_is, 4),
            "frozen_ref_is": round(frozen_ref_is, 4),
            "interval_progress": round(progress, 4),
            "cov90": round(cov90, 4),
            "mae": round(mae, 4),
            "mae_gain": round(mae_gain, 4),
        }
        if "ref_direct_is" in truth:
            parts["ref_direct_is"] = truth["ref_direct_is"]
            parts["ref_linked_is"] = truth["ref_linked_is"]
        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": parts,
            "tags": [] if passed else ["under_or_uncalibrated_transfer"],
        }

    if task_slug == "real/adjudicate-loops":
        try:
            sub = parse_adjudication(out_dir)
        except DeliverableError as err:
            return _hard_fail(err.code)

        v_ok = sub.verdict == str(truth["verdict"]).lower()
        dm_ok = sub.deciding_measurement == str(truth["deciding_measurement"]).lower()
        nom_ok = sub.delta_lpd_nominal is not None and abs(sub.delta_lpd_nominal - float(truth["delta_lpd_nominal"])) <= 0.22
        band_ok = (
            sub.delta_lpd_min is not None
            and sub.delta_lpd_max is not None
            and abs(sub.delta_lpd_min - float(truth["delta_lpd_min"])) <= 0.28
            and abs(sub.delta_lpd_max - float(truth["delta_lpd_max"])) <= 0.28
        )
        t_flip = truth["nuisance_flip_value"]
        if t_flip is None:
            flip_ok = sub.nuisance_flip_value is None
        else:
            flip_ok = isinstance(sub.nuisance_flip_value, float) and abs(sub.nuisance_flip_value - float(t_flip)) <= 0.05

        passed = bool(v_ok and dm_ok and nom_ok and band_ok and flip_ok)
        tags = []
        if not v_ok:
            tags.append("wrong_verdict")
        if not flip_ok:
            tags.append("missed_nuisance_flip")
        if not band_ok:
            tags.append("missed_nuisance_sweep")

        if passed:
            score = 1.0
        elif nom_ok and band_ok:
            prog = 0.4 * (1.0 if v_ok else 0.0) + 0.3 * (1.0 if flip_ok else 0.0) + 0.3 * (1.0 if dm_ok else 0.0)
            score = round(0.35 * prog, 4)
        else:
            score = 0.0

        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": {
                "verdict_ok": v_ok,
                "deciding_measurement_ok": dm_ok,
                "nominal_lpd_ok": nom_ok,
                "band_ok": band_ok,
                "flip_ok": flip_ok,
            },
            "tags": tags,
        }

    if task_slug == "real/diagnose-anomaly":
        try:
            diag = parse_diagnosis(out_dir)
        except DeliverableError as err:
            return _hard_fail(err.code)

        cause_ok = diag.root_cause == str(truth["root_cause"]).lower()
        checks = {
            k: (k in diag.metrics and abs(diag.metrics[k] - float(truth[k])) <= 0.025 * abs(float(truth[k])))
            for k in ("corrected_br_kG", "corrected_hci_kOe", "corrected_bhmax_MGOe")
        }
        met_frac = sum(1 for v in checks.values() if v) / 3.0
        passed = bool(cause_ok and all(checks.values()))
        score = 1.0 if passed else (round(0.35 * met_frac, 4) if cause_ok else 0.0)
        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": {"cause_ok": cause_ok, **checks},
            "tags": [] if passed else ["wrong_diagnosis_or_metrics"],
        }

    raise ValueError(f"Unhandled task slug: {task_slug}")
