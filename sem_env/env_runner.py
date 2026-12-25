"""Isolated tool-loop environment and high-concurrency OpenRouter rollout runner for sem_env.

Thin wrapper over rollout_core preserving the exact SemEnv API and CLI contract.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import httpx

from rollout_core.runner import (
    DEFAULT_BASE_URL,
    compact_messages,
    estimate_message_tokens,
    run_openrouter_episode as _core_run_episode,
    run_sweep as _core_run_sweep,
)
from rollout_core.sandbox import (
    BaseFourToolEnv,
    InfraGradingError,
    SandboxMode,
    TOOL_SCHEMAS,
)

from .tasks import ALL_TASK_SLUGS, TASK_PRESETS, TASK_SPECS, build_instance, grade_instance

SYSTEM_PROMPT = (
    "You are an electron microscopy characterization engineer working inside /work. "
    "Read /work/GUIDE.md first to follow the exact calibration, seam classification, exclusion, and canonical output rules. "
    "You have four tools (bash, read, write, edit). "
    "Always inspect raw micrographs, 1:1 native crops, contact sheets, and audit plates visually with the read tool rather than trusting blind scripts. "
    "Write all required deliverables inside /work/outputs/ and verify their schema, active-ROI dimensions, and parity before ending your run. "
    "When all required outputs are written and verified, respond with a brief final summary and stop calling tools."
)


class SemEnv(BaseFourToolEnv):
    """Single-episode isolated environment for any of the 28 sem_env tasks."""

    CONTAINER_PREFIX = "sem-env-"
    DEFAULT_DOCKER_IMAGE = "sem-env:latest"
    WORK_PREFIX = "sem_work_"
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
        use_real: bool = False,
        real_split: str = "real_eval",
        real_cache_dir: Path | None = None,
        work_parent: Path | None = None,
    ) -> None:
        self.use_real = bool(use_real)
        self.real_split = real_split
        self.real_cache_dir = real_cache_dir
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

    def _build_instance(self, work_dir: Path) -> tuple[str, dict[str, Any]]:
        return build_instance(
            self.task,
            self.seed,
            work_dir,
            style=self.style,
            use_real=self.use_real,
            real_split=self.real_split,
            real_cache_dir=self.real_cache_dir,
        )

    def _grade_instance(self, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
        return grade_instance(self.task, outputs_dir, truth)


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
    use_real: bool = False,
    real_split: str = "real_eval",
    base_url: str = DEFAULT_BASE_URL,
    trajectories_dir: Path | None = None,
    work_parent: Path | None = None,
    allow_local_llm: bool = False,
) -> dict[str, Any]:
    """Run one full multi-turn multimodal episode against an OpenAI-compatible endpoint."""
    env = SemEnv(
        task,
        seed,
        style=style,
        sandbox_mode=sandbox_mode,
        docker_image=docker_image,
        cpuset_cpus=cpuset_cpus,
        max_turns_override=max_turns_override,
        use_real=use_real,
        real_split=real_split,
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
        use_real=use_real,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        compaction_ceiling=compaction_ceiling,
        base_url=base_url,
        x_title="sem_env",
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
    concurrency: int = 20,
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
    use_real: bool = False,
    real_split: str = "real_eval",
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    trajectories_dir: Path | None = None,
    work_parent: Path | None = None,
    allow_local_llm: bool = False,
) -> list[dict[str, Any]]:
    """Run a resumable concurrent rollout sweep and stream each completed episode to out_jsonl."""
    def _make_env(slug: str, seed: int) -> SemEnv:
        return SemEnv(
            slug,
            seed,
            style=style,
            sandbox_mode=sandbox_mode,
            docker_image=docker_image,
            cpuset_cpus=cpuset_cpus,
            max_turns_override=max_turns_override,
            use_real=use_real,
            real_split=real_split,
            work_parent=work_parent,
        )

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
        use_real=use_real,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        compaction_ceiling=compaction_ceiling,
        base_url=base_url,
        api_key_env=api_key_env,
        x_title="sem_env",
        trajectories_dir=trajectories_dir,
        allow_local_llm=allow_local_llm,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run OpenAI-compatible rollouts over sem_env tasks.")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL (OpenRouter, SGLang, or vLLM).")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Environment variable holding the API key.")
    p.add_argument("--provider", default="auto", help="Pinned OpenRouter provider name, or 'auto' to unpin.")
    p.add_argument("--tasks", default="all", help="Preset ('all', 'core', 'job', 'skill', 'prereq') or comma-separated task slugs.")
    p.add_argument("--seeds-per-task", type=int, default=1)
    p.add_argument("--rollouts", type=int, default=1)
    p.add_argument("--base-seed", type=int, default=1000)
    p.add_argument("--style", default="A")
    p.add_argument("--use-real", action="store_true")
    p.add_argument("--real-split", choices=["real_eval", "real_plumbing"], default="real_eval")
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    p.add_argument("--docker-image", default="sem-env:latest")
    p.add_argument("--cpuset-cpus", default=None)
    p.add_argument("--temperature", default="0.6", help="Sampling temperature or 'none' to omit.")
    p.add_argument("--top-p", default="0.95", help="Nucleus top_p or 'none' to omit.")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--reasoning-effort", default="high", help="Reasoning effort ('high', 'medium', 'low', or 'none').")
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
            use_real=args.use_real,
            real_split=args.real_split,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            trajectories_dir=Path(args.trajectories_dir) if args.trajectories_dir else None,
            work_parent=Path(args.work_parent) if args.work_parent else None,
        )
    )


if __name__ == "__main__":
    main()
