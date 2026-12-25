"""Isolated four-tool environment and OpenAI-compatible rollout runner for investigation_env."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from rollout_core.runner import (
    DEFAULT_BASE_URL,
    run_openrouter_episode as _core_run_episode,
    run_sweep as _core_run_sweep,
)
from rollout_core.sandbox import BaseFourToolEnv, SandboxMode

from .mailbox import GenericMailboxLab
from .tasks import (
    ALL_TASK_SLUGS,
    REQUIRED_OUTPUTS,
    TASK_PRESETS,
    TASK_SPECS,
    build_instance,
    grade_instance,
)

SYSTEM_PROMPT = (
    "You are a scientific investigator working inside /work. "
    "Read /work/GUIDE.md first for workspace layout, lab mailbox protocol, and output requirements. "
    "You have four tools (bash, read, write, edit). "
    "Inspect primary inputs directly under /work/inputs/ and run quantitative checks in Python. "
    "Write all required deliverables inside /work/outputs/ and verify their schema and finite values before finishing. "
    "When all required outputs are written and verified, respond with a brief final summary and stop calling tools."
)


class InvestigationEnv(BaseFourToolEnv):
    """Single-episode isolated environment for investigation_env tasks."""

    CONTAINER_PREFIX = "inv-env-"
    DEFAULT_DOCKER_IMAGE = "sem-env:latest"
    WORK_PREFIX = "inv_work_"
    SYSTEM_PROMPT = SYSTEM_PROMPT

    def __init__(
        self,
        task: str,
        seed: int,
        *,
        style: str = "A",
        sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
        docker_image: str = "sem-env:latest",
        cpuset_cpus: str | None = None,
        memory_limit: str = "4g",
        max_turns_override: int | None = None,
        work_parent: Path | None = None,
    ) -> None:
        self._mailbox_lab: GenericMailboxLab | None = None
        super().__init__(
            task,
            seed,
            task_specs=TASK_SPECS,
            style=style,
            sandbox_mode=sandbox_mode,
            docker_image=docker_image,
            cpuset_cpus=cpuset_cpus,
            memory_limit=memory_limit,
            max_turns_override=max_turns_override,
            work_parent=work_parent,
        )

    def required_output_files(self) -> list[str]:
        return list(REQUIRED_OUTPUTS.get(self.task, ["answer.json"]))

    def _build_instance(self, work_dir: Path) -> tuple[str, dict[str, Any]]:
        self._mailbox_lab = None
        prompt, truth = build_instance(self.task, self.seed, work_dir, style=self.style)
        if "_mailbox_lab" in truth:
            self._mailbox_lab = truth["_mailbox_lab"]
        return prompt, truth

    def _after_step(self, tool_name: str, args: dict[str, Any]) -> str:
        if self._mailbox_lab is not None:
            return self._mailbox_lab.process_pending()
        return ""

    def stop_container(self) -> None:
        super().stop_container()
        if self._mailbox_lab is not None:
            self._mailbox_lab.freeze()

    def _grade_instance(self, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
        if self._mailbox_lab is not None:
            self._mailbox_lab.freeze()
        return grade_instance(
            self.task,
            outputs_dir,
            truth,
            sandbox_mode=self.sandbox_mode,
            docker_image=self.docker_image,
            cpuset_cpus=self.cpuset_cpus,
            work_parent=self.work_parent,
        )

    def snapshot_outputs(self, dest_dir: Path) -> None:
        super().snapshot_outputs(dest_dir)
        if self._mailbox_lab is not None:
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / "_host_lab_ledger.json").write_text(
                json.dumps(self._mailbox_lab.export_authoritative_state(), indent=2) + "\n",
                encoding="utf-8",
            )


async def run_openrouter_episode(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    task: str,
    seed: int,
    rollout_idx: int,
    model: str,
    provider: str | None = None,
    style: str = "A",
    sandbox_mode: str = "docker",
    docker_image: str = "sem-env:latest",
    cpuset_cpus: str | None = None,
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    max_turns_override: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    trajectories_dir: Path | None = None,
    work_parent: Path | None = None,
    allow_local_llm: bool = False,
) -> dict[str, Any]:
    env = InvestigationEnv(
        task,
        seed,
        style=style,
        sandbox_mode=sandbox_mode,
        docker_image=docker_image,
        cpuset_cpus=cpuset_cpus,
        max_turns_override=max_turns_override,
        work_parent=work_parent,
    )
    return await _core_run_episode(
        client,
        api_key,
        env=env,
        task=task,
        spec=TASK_SPECS[task],
        seed=seed,
        rollout_idx=rollout_idx,
        model=model,
        provider=provider,
        style=style,
        use_real=TASK_SPECS[task].capability_tier == "real_eval",
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        compaction_ceiling=compaction_ceiling,
        base_url=base_url,
        x_title="investigation_env",
        trajectories_dir=trajectories_dir,
        allow_local_llm=allow_local_llm,
    )


async def run_sweep(
    *,
    tasks: list[str],
    seeds_per_task: int,
    rollouts_per_instance: int,
    base_seed: int,
    model: str,
    provider: str | None,
    out_jsonl: Path,
    concurrency: int = 16,
    style: str = "A",
    sandbox_mode: str = "docker",
    docker_image: str = "sem-env:latest",
    cpuset_cpus: str | None = None,
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    max_turns_override: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    trajectories_dir: Path | None = None,
    work_parent: Path | None = None,
    allow_local_llm: bool = False,
    explicit_seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    def _make_env(slug: str, seed: int) -> InvestigationEnv:
        return InvestigationEnv(
            slug,
            seed,
            style=style,
            sandbox_mode=sandbox_mode,
            docker_image=docker_image,
            cpuset_cpus=cpuset_cpus,
            max_turns_override=max_turns_override,
            work_parent=work_parent,
        )

    is_real_sweep = all(TASK_SPECS[t].capability_tier == "real_eval" for t in tasks)
    return await _core_run_sweep(
        env_factory=_make_env,
        task_specs=TASK_SPECS,
        all_task_slugs=ALL_TASK_SLUGS,
        tasks=tasks,
        seeds_per_task=seeds_per_task,
        rollouts_per_instance=rollouts_per_instance,
        base_seed=base_seed,
        model=model,
        provider=provider,
        out_jsonl=out_jsonl,
        concurrency=concurrency,
        style=style,
        use_real=is_real_sweep,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        compaction_ceiling=compaction_ceiling,
        base_url=base_url,
        api_key_env=api_key_env,
        x_title="investigation_env",
        trajectories_dir=trajectories_dir,
        allow_local_llm=allow_local_llm,
        explicit_seeds=explicit_seeds,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run OpenAI-compatible rollouts over investigation_env tasks.")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p.add_argument("--provider", default="auto")
    p.add_argument("--tasks", default="all", help="Preset ('all', 'core', 'job', 'prereq', 'real_eval') or comma-separated slugs.")
    p.add_argument("--seeds-per-task", type=int, default=1)
    p.add_argument("--seeds", default=None, help="Optional comma-separated explicit seed integers (overrides --base-seed and --seeds-per-task).")
    p.add_argument("--rollouts", type=int, default=1)
    p.add_argument("--base-seed", type=int, default=4000)
    p.add_argument("--style", default="A")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    p.add_argument("--docker-image", default="sem-env:latest")
    p.add_argument("--cpuset-cpus", default=None)
    p.add_argument("--temperature", default="0.6")
    p.add_argument("--top-p", default="0.95")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--compaction-ceiling", type=int, default=230000)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--out-jsonl", required=True)
    p.add_argument("--trajectories-dir", default=None)
    p.add_argument("--work-parent", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    tasks = TASK_PRESETS.get(args.tasks) or [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = sorted(set(tasks) - set(ALL_TASK_SLUGS))
    if unknown:
        raise SystemExit(f"Unknown task slugs: {unknown}")
    provider = None if args.provider.lower() == "auto" else args.provider
    effort = None if args.reasoning_effort.lower() == "none" else args.reasoning_effort
    temp = None if str(args.temperature).lower() == "none" else float(args.temperature)
    top_p = None if str(args.top_p).lower() == "none" else float(args.top_p)
    explicit_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    asyncio.run(
        run_sweep(
            tasks=tasks,
            seeds_per_task=args.seeds_per_task,
            rollouts_per_instance=args.rollouts,
            base_seed=args.base_seed,
            model=args.model,
            provider=provider,
            out_jsonl=Path(args.out_jsonl),
            concurrency=args.concurrency,
            style=args.style,
            sandbox_mode=args.sandbox,
            docker_image=args.docker_image,
            cpuset_cpus=args.cpuset_cpus,
            temperature=temp,
            top_p=top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=effort,
            compaction_ceiling=args.compaction_ceiling,
            max_turns_override=args.max_turns,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            trajectories_dir=Path(args.trajectories_dir) if args.trajectories_dir else None,
            work_parent=Path(args.work_parent) if args.work_parent else None,
            explicit_seeds=explicit_seeds,
        )
    )


if __name__ == "__main__":
    main()
