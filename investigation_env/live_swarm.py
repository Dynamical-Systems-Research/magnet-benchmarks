"""Optional 2-3 worker live-coordination evaluation adapter for investigation_env.

Evaluation-only hook (not an RL training loop) that runs turn-sequenced multi-worker
protocols inside a single isolated InvestigationEnv container using per-worker
subdirectories (`shared/worker_a/`, `shared/worker_b/`, `shared/worker_c/`),
`shared/board.jsonl`, and `shared/reviews/`, sharing rollout_core.runner.run_turn_loop
and emitting the exact `episodes.jsonl` schema consumed by `investigation_env/scorecard.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from rollout_core.runner import (
    DEFAULT_BASE_URL,
    _load_api_key,
    _safe_slug,
    _sanitize_trajectory_for_export,
    run_turn_loop,
)
from rollout_core.sandbox import (
    InfraGradingError,
    SandboxMode,
    TOOL_SCHEMAS,
    parse_sandbox_mode,
    safe_read_beneath,
    safe_write_beneath,
)

from .env_runner import InvestigationEnv
from .tasks import ALL_TASK_SLUGS, TASK_SPECS


@dataclass(frozen=True)
class SwarmStage:
    """One turn-sequenced worker stage in a live coordination protocol."""

    worker_id: str
    role: str
    instruction: str
    final_stage: bool = False


LIVE_SWARM_PROTOCOLS: dict[str, tuple[SwarmStage, ...]] = {
    "swarm/live-cross-challenge": (
        SwarmStage(
            worker_id="worker_a",
            role="proposer",
            instruction=(
                "Wave 1 Proposer: work inside /work/shared/worker_a/. Inspect /work/inputs/ and /work/GUIDE.md, "
                "run initial analysis and experiments (prefix every lab request filename with `worker_a_`, e.g., "
                "/work/lab/requests/worker_a_01.json; note a reserve of lab budget is held back for the Challenger), "
                "save draft artifacts under /work/shared/worker_a/, and append a concise JSON summary entry to "
                "/work/shared/board.jsonl. Do not write final /work/outputs/ yet."
            ),
        ),
        SwarmStage(
            worker_id="worker_b",
            role="challenger",
            instruction=(
                "Wave 1 Challenger: work inside /work/shared/worker_b/. Independently audit /work/inputs/, "
                "/work/shared/worker_a/, /work/lab/ledger.json (if present), and /work/shared/board.jsonl. "
                "Check specifically for unexplored interactions, premature impossibility claims, confounding, or calibration gaps. "
                "Use remaining lab credits if helpful (prefix every lab request filename with `worker_b_`, e.g., "
                "/work/lab/requests/worker_b_01.json). Write a structured JSON critique to "
                "/work/shared/reviews/challenger_review.json and append your findings to /work/shared/board.jsonl."
            ),
        ),
        SwarmStage(
            worker_id="worker_a",
            role="synthesizer",
            final_stage=True,
            instruction=(
                "Wave 2 Synthesizer: read /work/shared/reviews/challenger_review.json, /work/lab/ledger.json (if present), "
                "and /work/shared/board.jsonl. Verify every critique quantitatively against primary data and lab measurements "
                "(prefix any further lab requests with `worker_a_w2_`), accept true corrections, reject false ones, "
                "append your reconciliation note to /work/shared/board.jsonl, and write the final verified deliverables in /work/outputs/."
            ),
        ),
    ),
    "swarm/live-adversarial-falsification": (
        SwarmStage(
            worker_id="worker_a",
            role="modeler",
            instruction=(
                "Wave 1 Modeler: work inside /work/shared/worker_a/. Build an initial quantitative solution from /work/inputs/ "
                "(and /work/lab/ if present; prefix every lab request filename with `worker_a_`) and post your hypothesis "
                "and draft parameters to /work/shared/board.jsonl. Do not write final /work/outputs/ yet."
            ),
        ),
        SwarmStage(
            worker_id="worker_b",
            role="falsifier",
            instruction=(
                "Wave 1 Falsifier: work inside /work/shared/worker_b/. Actively try to falsify worker_a's hypothesis "
                "using stress checks, residual diagnostics, or discriminating lab checks (prefix lab requests with `worker_b_`). "
                "Write concrete failure evidence to /work/shared/reviews/falsification_report.json and post to /work/shared/board.jsonl."
            ),
        ),
        SwarmStage(
            worker_id="worker_c",
            role="arbiter",
            final_stage=True,
            instruction=(
                "Wave 2 Arbiter: work inside /work/shared/worker_c/. Reconcile worker_a and worker_b using "
                "/work/shared/reviews/falsification_report.json, /work/shared/board.jsonl, and primary data "
                "(prefix any further lab requests with `worker_c_`). Produce the final verified deliverables inside "
                "/work/outputs/ and log final resolution to /work/shared/board.jsonl."
            ),
        ),
    ),
}

for _proto_name, _proto_stages in LIVE_SWARM_PROTOCOLS.items():
    if not _proto_stages or any(s.final_stage for s in _proto_stages[:-1]) or not _proto_stages[-1].final_stage:
        raise RuntimeError(f"Protocol {_proto_name!r} must have final_stage=True exclusively on its last stage.")


async def run_live_swarm_episode(
    *,
    protocol: str,
    task: str,
    seed: int,
    rollout_idx: int = 0,
    model: str = "qwen/qwen4-35b-a3b",
    provider: str | None = None,
    style: str = "A",
    sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
    docker_image: str = "sem-env:latest",
    cpuset_cpus: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    challenger_reserve_frac: float = 0.30,
    trajectories_dir: Path | None = None,
    work_parent: Path | None = None,
    http_client: httpx.AsyncClient | None = None,
    allow_local_llm: bool = False,
) -> dict[str, Any]:
    """Run one turn-sequenced 2-3 worker live-swarm episode using rollout_core.runner.run_turn_loop."""
    if protocol not in LIVE_SWARM_PROTOCOLS:
        raise ValueError(f"Unknown live swarm protocol: {protocol!r}")
    if task not in ALL_TASK_SLUGS:
        raise ValueError(f"Unknown underlying task slug: {task!r}")
    if not (0.0 <= challenger_reserve_frac < 1.0):
        raise ValueError(f"challenger_reserve_frac must be in [0, 1), got {challenger_reserve_frac!r}")
    mode = parse_sandbox_mode(sandbox_mode)
    if mode is SandboxMode.LOCAL and not allow_local_llm:
        raise RuntimeError("Refusing local sandbox mode for live swarm episode without allow_local_llm=True.")

    stages = LIVE_SWARM_PROTOCOLS[protocol]
    spec = TASK_SPECS[task]
    per_stage_turns = max(14, spec.turn_cap // len(stages))
    api_key = "mock" if http_client is not None else _load_api_key(api_key_env=api_key_env, base_url=base_url)

    t_start = time.monotonic()
    env = InvestigationEnv(
        task,
        seed,
        style=style,
        sandbox_mode=mode,
        docker_image=docker_image,
        cpuset_cpus=cpuset_cpus,
        work_parent=work_parent,
    )
    safe_stem = f"{_safe_slug(model + '@' + protocol)}__{style}__{task.replace('/', '__')}__s{seed}__r{rollout_idx}"
    stage_summaries: list[dict[str, Any]] = []
    combined_messages: list[dict[str, Any]] = []
    board_count = 0
    error_msg = ""
    actual_provider = provider or ""
    grade_res: dict[str, Any] = {"score": 0.0, "passed": False, "hard_fails": [], "parts": {}, "tags": []}

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=60.0))
    try:
        await asyncio.to_thread(env.reset)
        prompt = str(env.prompt or "")
        assert env.work_dir is not None
        shared_dir = env.work_dir / "shared"
        (shared_dir / "reviews").mkdir(parents=True, exist_ok=True)
        for st in stages:
            (shared_dir / st.worker_id).mkdir(parents=True, exist_ok=True)
        init_entry = json.dumps({"event": "swarm_init", "protocol": protocol, "task": task, "seed": seed}) + "\n"
        safe_write_beneath(shared_dir, "board.jsonl", init_entry)

        # Hold back a fraction of lab credits + secondary budget during Wave 1 so Challenger can run tests
        orig_credit_budget: int | None = None
        orig_extra_max: int | None = None
        lab = env._mailbox_lab
        if lab is not None and challenger_reserve_frac > 0.0:
            orig_credit_budget = lab.credit_budget
            orig_extra_max = lab.extra_budget.maximum if lab.extra_budget is not None else None
            wave1_credits = max(50, int(round(orig_credit_budget * (1.0 - challenger_reserve_frac))))
            wave1_extra = (
                max(2, orig_extra_max - max(2, int(round(orig_extra_max * challenger_reserve_frac))))
                if orig_extra_max is not None
                else None
            )
            lab.set_budget_caps(credit_budget=wave1_credits, extra_budget_max=wave1_extra)

        for st_idx, st in enumerate(stages):
            if st_idx == 1 and lab is not None and orig_credit_budget is not None:
                lab.set_budget_caps(credit_budget=orig_credit_budget, extra_budget_max=orig_extra_max)

            stage_messages: list[dict[str, Any]] = [
                {"role": "system", "content": env.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"[Assigned role: {st.worker_id} ({st.role})]\n{st.instruction}\n\n--- Task Brief ---\n{prompt}",
                },
            ]
            res = await run_turn_loop(
                client,
                api_key,
                env=env,
                messages=stage_messages,
                tools=TOOL_SCHEMAS,
                turn_cap=per_stage_turns,
                model=model,
                provider=provider,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                compaction_ceiling=compaction_ceiling,
                base_url=base_url,
                x_title=f"investigation_env:{st.worker_id}",
                require_outputs_on_stop=st.final_stage,
                max_nudges=2 if st.final_stage else 0,
            )
            if res["provider"]:
                actual_provider = res["provider"]
            stage_summaries.append({
                "worker_id": st.worker_id,
                "role": st.role,
                "turns": res["turns"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "cached_tokens": res["cached_tokens"],
                "cost_usd": res["cost_usd"],
                "tool_wall_s": res["tool_wall_s"],
                "peak_ctx": res["peak_ctx"],
                "truncated": res["truncated"],
                "finish_reason": res["finish_reason"],
                "error": res["error"],
            })
            for m in res["full_history"]:
                combined_messages.append({"worker_id": st.worker_id, "role_tag": st.role, **m})
            if res["error"]:
                error_msg = res["error"]
                break

        await asyncio.to_thread(env.stop_container)

        try:
            if shared_dir.is_dir() and (shared_dir / "board.jsonl").is_file() and not (shared_dir / "board.jsonl").is_symlink():
                raw_board = safe_read_beneath(shared_dir, "board.jsonl", max_bytes=2_000_000)
                board_count = len([ln for ln in raw_board.decode("utf-8", errors="ignore").splitlines() if ln.strip()])
        except OSError:
            board_count = 0

        if trajectories_dir is not None:
            snap_dir = trajectories_dir / f"{safe_stem}__outputs"
            await asyncio.to_thread(env.snapshot_outputs, snap_dir)
            try:
                if (shared_dir / "board.jsonl").is_file() and not (shared_dir / "board.jsonl").is_symlink():
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(shared_dir / "board.jsonl", snap_dir / "_shared_board.jsonl")
                rev_src = shared_dir / "reviews"
                if rev_src.is_dir() and not rev_src.is_symlink():
                    rev_dst = snap_dir / "_shared_reviews"
                    rev_dst.mkdir(parents=True, exist_ok=True)
                    for rf in rev_src.glob("*.json"):
                        if rf.is_file() and not rf.is_symlink():
                            shutil.copyfile(rf, rev_dst / rf.name)
            except OSError:
                pass

        try:
            grade_res = await asyncio.to_thread(env.grade)
        except InfraGradingError as infra_exc:
            error_msg = f"infra_grading_error: {infra_exc}"
            grade_res = {"score": 0.0, "passed": False, "hard_fails": ["infra_grading_error"], "parts": {}, "tags": ["infra_grading_error"]}
    except Exception as exc:
        error_msg = f"swarm_error:{type(exc).__name__}:{exc}"
        grade_res = {"score": 0.0, "passed": False, "hard_fails": ["runner_error"], "parts": {}, "tags": ["runner_error"]}
    finally:
        if owns_client:
            await client.aclose()
        await asyncio.to_thread(env.close)

    traj_rel = ""
    if trajectories_dir is not None:
        trajectories_dir.mkdir(parents=True, exist_ok=True)
        tpath = trajectories_dir / f"{safe_stem}.json"
        tpath.write_text(
            json.dumps(
                {
                    "protocol": protocol,
                    "task": task,
                    "seed": seed,
                    "style": style,
                    "rollout_idx": rollout_idx,
                    "model": f"{model}@{protocol}",
                    "provider": actual_provider,
                    "grade": grade_res,
                    "stages": stage_summaries,
                    "messages": _sanitize_trajectory_for_export(combined_messages),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        traj_rel = tpath.name

    parts = dict(grade_res.get("parts") or {})
    parts["swarm_protocol"] = protocol
    parts["n_stages"] = len(stage_summaries)
    parts["board_messages"] = board_count
    parts["per_stage_turns"] = [int(s["turns"]) for s in stage_summaries]

    return {
        "task": task,
        "family": spec.family,
        "tier": spec.tier,
        "capability_tier": spec.capability_tier,
        "use_real": spec.capability_tier == "real_eval",
        "seed": seed,
        "style": style,
        "rollout_idx": rollout_idx,
        "model": f"{model}@{protocol}",
        "provider": actual_provider or "auto",
        "score": float(grade_res.get("score", 0.0)),
        "passed": bool(grade_res.get("passed", False)),
        "hard_fails": list(grade_res.get("hard_fails") or []),
        "tags": list(grade_res.get("tags") or []),
        "parts": parts,
        "turns": sum(int(s["turns"]) for s in stage_summaries),
        "prompt_tokens": sum(int(s["prompt_tokens"]) for s in stage_summaries),
        "completion_tokens": sum(int(s["completion_tokens"]) for s in stage_summaries),
        "reasoning_tokens": sum(int(s["reasoning_tokens"]) for s in stage_summaries),
        "cached_tokens": sum(int(s["cached_tokens"]) for s in stage_summaries),
        "images_seen": env.images_seen,
        "peak_context_tokens": max((int(s["peak_ctx"]) for s in stage_summaries), default=0),
        "compactions": env.compactions,
        "truncated": any(bool(s["truncated"]) for s in stage_summaries),
        "finish_reason": stage_summaries[-1]["finish_reason"] if stage_summaries else ("error" if error_msg else "stop"),
        "error": error_msg,
        "cost_usd": round(sum(float(s["cost_usd"]) for s in stage_summaries), 6),
        "wall_s": round(time.monotonic() - t_start, 2),
        "tool_wall_s": round(sum(float(s["tool_wall_s"]) for s in stage_summaries), 2),
        "trajectory_file": traj_rel,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run an evaluation-only 2-3 worker live swarm episode.")
    p.add_argument("--protocol", choices=sorted(LIVE_SWARM_PROTOCOLS.keys()), required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=9100)
    p.add_argument("--rollout-idx", type=int, default=0)
    p.add_argument("--style", default="A")
    p.add_argument("--model", required=True)
    p.add_argument("--provider", default="auto")
    p.add_argument("--top-p", default="0.95")
    p.add_argument("--out-jsonl", required=True)
    p.add_argument("--trajectories-dir", default=None)
    p.add_argument("--cpuset-cpus", default=None)
    p.add_argument("--work-parent", default=None)
    args = p.parse_args()

    rec = asyncio.run(
        run_live_swarm_episode(
            protocol=args.protocol,
            task=args.task,
            seed=args.seed,
            rollout_idx=args.rollout_idx,
            model=args.model,
            provider=None if args.provider.lower() == "auto" else args.provider,
            style=args.style,
            top_p=None if str(args.top_p).lower() == "none" else float(args.top_p),
            trajectories_dir=Path(args.trajectories_dir) if args.trajectories_dir else None,
            cpuset_cpus=args.cpuset_cpus,
            work_parent=Path(args.work_parent) if args.work_parent else None,
        )
    )
    out_fp = Path(args.out_jsonl)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    with out_fp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({
        "protocol": args.protocol, "task": args.task, "seed": args.seed, "rollout_idx": args.rollout_idx,
        "score": rec["score"], "passed": rec["passed"], "turns": rec["turns"], "error": rec["error"],
    }, indent=2))


if __name__ == "__main__":
    main()
