"""Scorecard and RL reward-variance aggregator for sem_env rollout logs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .tasks import ALL_TASK_SLUGS, TASK_PRESETS, TASK_SPECS


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _rl_status(mean_score: float) -> str:
    if mean_score < 0.05:
        return "floor"
    if mean_score > 0.90:
        return "saturated"
    return "live"


def load_episodes(jsonl_path: Path) -> tuple[list[dict[str, Any]], float]:
    """Load latest record per (model, style, task, seed, rollout_idx) plus total gross spend across retries."""
    latest: dict[tuple[str, str, str, int, int], dict[str, Any]] = {}
    gross_cost = 0.0
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        gross_cost += float(rec.get("cost_usd", 0.0) or 0.0)
        key = (
            str(rec.get("model", "")),
            str(rec.get("style", "A")),
            str(rec["task"]),
            int(rec["seed"]),
            int(rec["rollout_idx"]),
        )
        if key not in latest or latest[key].get("error") or not rec.get("error"):
            latest[key] = rec
    return list(latest.values()), round(gross_cost, 4)


def build_scorecard(episodes: list[dict[str, Any]], *, gross_cost_usd: float | None = None) -> dict[str, Any]:
    """Compute per-task, per-family, and overall baseline metrics plus RL signal diagnostics."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_task[str(ep["task"])].append(ep)

    task_rows: list[dict[str, Any]] = []
    hard_fail_totals: Counter[str] = Counter()
    tag_totals: Counter[str] = Counter()

    for slug in ALL_TASK_SLUGS:
        eps = by_task.get(slug, [])
        if not eps:
            continue
        spec = TASK_SPECS[slug]
        scores = [float(e.get("score", 0.0)) for e in eps]
        passed = [bool(e.get("passed", False)) for e in eps]
        turns = [float(e.get("turns", 0)) for e in eps]
        out_toks = [float(e.get("completion_tokens", 0)) for e in eps]
        reas_toks = [float(e.get("reasoning_tokens", 0)) for e in eps]
        imgs = [float(e.get("images_seen", 0)) for e in eps]
        peak_ctx = [float(e.get("peak_context_tokens", 0)) for e in eps]
        walls = [float(e.get("wall_s", 0.0)) for e in eps]

        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            by_seed[int(e["seed"])].append(e)

        within_stds: list[float] = []
        flat_groups = 0
        pass_at_k_hits = 0
        for _seed, grp in by_seed.items():
            g_scores = [float(x.get("score", 0.0)) for x in grp]
            if any(bool(x.get("passed", False)) for x in grp):
                pass_at_k_hits += 1
            if len(g_scores) >= 2:
                sd = float(np.std(g_scores, ddof=0))
                within_stds.append(sd)
                if sd < 1e-6:
                    flat_groups += 1

        hf_cnt: Counter[str] = Counter()
        tg_cnt: Counter[str] = Counter()
        for e in eps:
            for h in e.get("hard_fails") or []:
                hf_cnt[str(h)] += 1
                hard_fail_totals[str(h)] += 1
            for t in e.get("tags") or []:
                tg_cnt[str(t)] += 1
                tag_totals[str(t)] += 1

        mean_score = round(float(np.mean(scores)), 4)
        n_inst = len(by_seed)
        row = {
            "task": slug,
            "family": spec.family,
            "tier": spec.tier,
            "capability_tier": spec.capability_tier,
            "turn_cap": spec.turn_cap,
            "n_episodes": len(eps),
            "n_instances": n_inst,
            "mean_score": mean_score,
            "pass_at_1": round(sum(passed) / len(eps), 4),
            "pass_at_k": round(pass_at_k_hits / max(1, n_inst), 4),
            "within_instance_std": round(float(np.mean(within_stds)), 4) if within_stds else 0.0,
            "flat_group_share": round(flat_groups / max(1, len(within_stds)), 4) if within_stds else 0.0,
            "rl_signal": _rl_status(mean_score),
            "turns_p50": _pct(turns, 50),
            "turns_p90": _pct(turns, 90),
            "turns_max": int(max(turns)) if turns else 0,
            "out_tokens_p50": _pct(out_toks, 50),
            "out_tokens_p90": _pct(out_toks, 90),
            "reasoning_tokens_p50": _pct(reas_toks, 50),
            "images_p50": _pct(imgs, 50),
            "images_p90": _pct(imgs, 90),
            "peak_ctx_p50": _pct(peak_ctx, 50),
            "peak_ctx_p90": _pct(peak_ctx, 90),
            "compaction_rate": round(sum(1 for e in eps if int(e.get("compactions", 0)) > 0) / len(eps), 4),
            "truncation_rate": round(sum(1 for e in eps if bool(e.get("truncated", False))) / len(eps), 4),
            "error_rate": round(sum(1 for e in eps if bool(e.get("error"))) / len(eps), 4),
            "wall_s_mean": round(float(np.mean(walls)), 2) if walls else 0.0,
            "wall_s_p50": _pct(walls, 50),
            "wall_s_p90": _pct(walls, 90),
            "wall_s_max": round(float(max(walls)), 2) if walls else 0.0,
            "cost_usd": round(sum(float(e.get("cost_usd", 0.0)) for e in eps), 4),
            "hard_fails": dict(hf_cnt),
            "tags": dict(tg_cnt),
        }
        task_rows.append(row)

    by_cap: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in task_rows:
        by_cap[r["capability_tier"]].append(r)

    # Lead with the Job tier, followed by Skill and Prerequisite tiers
    tier_summary = {
        ct: {
            "n_tasks": len(by_cap[ct]),
            "mean_score": round(float(np.mean([r["mean_score"] for r in by_cap[ct]])), 4),
            "pass_at_1": round(float(np.mean([r["pass_at_1"] for r in by_cap[ct]])), 4),
            "pass_at_k": round(float(np.mean([r["pass_at_k"] for r in by_cap[ct]])), 4),
            "within_instance_std": round(float(np.mean([r["within_instance_std"] for r in by_cap[ct]])), 4),
            "wall_s_mean": round(float(np.mean([r["wall_s_mean"] for r in by_cap[ct]])), 2),
        }
        for ct in ("job", "skill", "prerequisite")
        if by_cap.get(ct)
    }

    core_rows = [r for r in task_rows if r["capability_tier"] in ("job", "skill")]
    gate_rows = [r for r in task_rows if r["capability_tier"] == "prerequisite"]
    headline = {
        "job_mean_score": tier_summary.get("job", {}).get("mean_score"),
        "core_mean_score": round(float(np.mean([r["mean_score"] for r in core_rows])), 4) if core_rows else None,
        "core_tasks_scored": f"{len(core_rows)}/{len(TASK_PRESETS['core'])}",
        "gate_passed": f"{sum(r['mean_score'] >= 0.95 for r in gate_rows)}/{len(gate_rows)}",
        "gate_failing": [r["task"] for r in gate_rows if r["mean_score"] < 0.95],
    }

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in task_rows:
        by_family[r["family"]].append(r)

    family_summary = {
        fam: {
            "n_tasks": len(rows),
            "mean_score": round(float(np.mean([r["mean_score"] for r in rows])), 4),
            "pass_at_1": round(float(np.mean([r["pass_at_1"] for r in rows])), 4),
            "pass_at_k": round(float(np.mean([r["pass_at_k"] for r in rows])), 4),
            "within_instance_std": round(float(np.mean([r["within_instance_std"] for r in rows])), 4),
        }
        for fam, rows in sorted(by_family.items())
    }

    status_counts = Counter(r["rl_signal"] for r in task_rows)
    all_turns = [float(e.get("turns", 0)) for e in episodes]
    all_out = [float(e.get("completion_tokens", 0)) for e in episodes]
    all_reas = [float(e.get("reasoning_tokens", 0)) for e in episodes]
    all_imgs = [float(e.get("images_seen", 0)) for e in episodes]
    all_ctx = [float(e.get("peak_context_tokens", 0)) for e in episodes]
    all_walls = [float(e.get("wall_s", 0.0)) for e in episodes]

    models = sorted({str(e.get("model", "")) for e in episodes if e.get("model")})
    providers = sorted({str(e.get("provider", "")) for e in episodes if e.get("provider")})

    return {
        "models": models,
        "providers": providers,
        "n_tasks_scored": len(task_rows),
        "n_episodes": len(episodes),
        "headline": headline,
        "tiers": tier_summary,
        "overall": {
            "mean_score": round(float(np.mean([r["mean_score"] for r in task_rows])), 4) if task_rows else 0.0,
            "live_mean_score": round(float(np.mean([r["mean_score"] for r in task_rows if r["rl_signal"] == "live"])), 4) if any(r["rl_signal"] == "live" for r in task_rows) else 0.0,
            "pass_at_1": round(float(np.mean([r["pass_at_1"] for r in task_rows])), 4) if task_rows else 0.0,
            "pass_at_k": round(float(np.mean([r["pass_at_k"] for r in task_rows])), 4) if task_rows else 0.0,
            "within_instance_std": round(float(np.mean([r["within_instance_std"] for r in task_rows])), 4) if task_rows else 0.0,
            "rl_signal_counts": dict(status_counts),
            "turns_p50": _pct(all_turns, 50),
            "turns_p90": _pct(all_turns, 90),
            "turns_max": int(max(all_turns)) if all_turns else 0,
            "out_tokens_p50": _pct(all_out, 50),
            "out_tokens_p90": _pct(all_out, 90),
            "reasoning_tokens_p50": _pct(all_reas, 50),
            "images_p50": _pct(all_imgs, 50),
            "images_p90": _pct(all_imgs, 90),
            "peak_ctx_p50": _pct(all_ctx, 50),
            "peak_ctx_p90": _pct(all_ctx, 90),
            "compaction_rate": round(sum(1 for e in episodes if int(e.get("compactions", 0)) > 0) / max(1, len(episodes)), 4),
            "truncation_rate": round(sum(1 for e in episodes if bool(e.get("truncated", False))) / max(1, len(episodes)), 4),
            "error_rate": round(sum(1 for e in episodes if bool(e.get("error"))) / max(1, len(episodes)), 4),
            "total_cost_usd": round(sum(float(e.get("cost_usd", 0.0)) for e in episodes), 4),
            "gross_cost_usd": round(gross_cost_usd, 4) if gross_cost_usd is not None else round(sum(float(e.get("cost_usd", 0.0)) for e in episodes), 4),
            "wall_s_mean": round(float(np.mean(all_walls)), 2) if all_walls else 0.0,
            "wall_s_p50": _pct(all_walls, 50),
            "wall_s_p90": _pct(all_walls, 90),
            "wall_s_max": round(float(max(all_walls)), 2) if all_walls else 0.0,
            "total_wall_s": round(sum(all_walls), 2),
        },
        "families": family_summary,
        "hard_fail_totals": dict(hard_fail_totals),
        "tag_totals": dict(tag_totals),
        "tasks": task_rows,
    }


def write_scorecard(scorecard: dict[str, Any], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    cols = [
        "task", "capability_tier", "family", "tier", "turn_cap", "n_episodes", "n_instances",
        "mean_score", "pass_at_1", "pass_at_k", "within_instance_std", "flat_group_share",
        "rl_signal", "turns_p50", "turns_p90", "turns_max", "out_tokens_p50",
        "reasoning_tokens_p50", "images_p50", "peak_ctx_p50", "compaction_rate",
        "truncation_rate", "error_rate", "wall_s_mean", "wall_s_p50", "wall_s_p90", "cost_usd",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in scorecard["tasks"]:
            w.writerow({c: row[c] for c in cols})


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate sem_env episodes.jsonl into scorecard JSON and CSV.")
    p.add_argument("episodes_jsonl")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-csv", required=True)
    args = p.parse_args()
    eps, gross = load_episodes(Path(args.episodes_jsonl))
    sc = build_scorecard(eps, gross_cost_usd=gross)
    write_scorecard(sc, Path(args.out_json), Path(args.out_csv))
    print(json.dumps(sc["headline"], indent=2))


if __name__ == "__main__":
    main()
