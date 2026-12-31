"""Isolated four-tool environment and OpenAI-compatible rollout runner for investigation_env."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import httpx

from rollout_core.runner import (
    DEFAULT_BASE_URL,
    run_openrouter_episode as _core_run_episode,
    run_sweep as _core_run_sweep,
)
from rollout_core.sandbox import BaseFourToolEnv, SandboxMode

from .lab import InteractiveLab
from .sealed import (
    assert_sealed_output_safe,
    grade_sealed_campaign,
    load_sealed_campaigns,
    stage_sealed_campaign,
)
from .tasks import (
    ALL_TASK_SLUGS,
    REQUIRED_OUTPUTS,
    TASK_PRESETS,
    TASK_SPECS,
    TaskSpec,
    build_instance,
    grade_instance,
)

SYSTEM_PROMPT = (
    "You are a scientific investigator working inside /work. "
    "Read /work/GUIDE.md first for workspace layout, lab request protocol, and output requirements. "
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
    TASK_SPECS = TASK_SPECS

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
        self._lab: InteractiveLab | None = None
        self._sealed = None
        self._stopped = self._graded = False
        specs = self.TASK_SPECS
        if task.startswith("sealed/"):
            # Resolve only on explicit request. Never add external tasks to the public catalog.
            loaded = load_sealed_campaigns()
            if loaded["status"] == "UNAVAILABLE":
                raise ValueError("Sealed campaigns unavailable. Set INVESTIGATION_ENV_SEALED_REAL_DIR.")
            if task not in loaded["campaigns"]:
                raise ValueError(f"Unknown sealed campaign: {task}")
            self._sealed = loaded["campaigns"][task]
            work_parent = assert_sealed_output_safe(work_parent or Path(tempfile.gettempdir()))
            specs = {task: TaskSpec(task, "sealed", "short", "sealed_eval", 60, "Evaluate a sealed campaign.")}
        super().__init__(
            task,
            seed,
            task_specs=specs,
            style=style,
            sandbox_mode=sandbox_mode,
            docker_image=docker_image,
            cpuset_cpus=cpuset_cpus,
            memory_limit=memory_limit,
            max_turns_override=max_turns_override,
            work_parent=work_parent,
        )

    def required_output_files(self) -> list[str]:
        if self._sealed is not None:
            return ["predictions.json" if self._sealed[1].grader_kind == "scalar_prediction" else "forecasts.csv"]
        return list(REQUIRED_OUTPUTS.get(self.task, ["answer.json"]))

    def _build_instance(self, work_dir: Path) -> tuple[str, dict[str, Any]]:
        self._lab = None
        if self._sealed is not None:
            path, manifest = self._sealed
            self._truth = None
            instance = stage_sealed_campaign(path, work_dir, expected_manifest=manifest)
            self._stopped = self._graded = False
            return instance
        prompt, truth = build_instance(self.task, self.seed, work_dir, style=self.style)
        if "_lab" in truth:
            self._lab = truth["_lab"]
        return prompt, truth

    def reset(self) -> dict[str, Any]:
        initial = super().reset()
        if self._sealed is not None and self.sandbox_mode is SandboxMode.LOCAL:
            # Local bash would run on the host, with access to the campaign directory.
            initial["tools"] = [t for t in initial["tools"] if t["function"]["name"] != "bash"]
            initial["messages"][0]["content"] = (
                "Read /work/GUIDE.md first. Only read, write and edit are available. "
                "Inspect /work/inputs and submit your prediction under /work/outputs."
            )
        return initial

    def step(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        if self._sealed is not None and self._stopped:
            return {"text": "Episode closed.", "images": [], "done": True}
        return super().step(tool_call)

    def _tool_bash(self, command: str, timeout_s: int) -> str:
        if self._sealed is not None and self.sandbox_mode is SandboxMode.LOCAL:
            return "Shell unavailable for local sealed campaigns."
        return super()._tool_bash(command, timeout_s)

    def _check_write_path(self, raw_path: str) -> None:
        # File tools run on the host, outside Docker's read-only inputs mount.
        if self._sealed is not None and self._parse_work_rel(raw_path).split("/", 1)[0] == "inputs":
            raise ValueError("Campaign inputs are read-only.")

    def _tool_write(self, raw_path: str, content: str) -> str:
        self._check_write_path(raw_path)
        return super()._tool_write(raw_path, content)

    def _tool_edit(self, raw_path: str, old_text: str, new_text: str) -> str:
        self._check_write_path(raw_path)
        return super()._tool_edit(raw_path, old_text, new_text)

    def _after_step(self, tool_name: str, args: dict[str, Any]) -> str:
        if self._lab is not None:
            return self._lab.process_pending()
        return ""

    def stop_container(self) -> None:
        super().stop_container()
        self._stopped = True
        if self._lab is not None:
            self._lab.freeze()

    def grade(self) -> dict[str, Any]:
        if self._sealed is not None:
            if self._graded:
                raise RuntimeError("Sealed episode already graded.")
            # End shell processes and file-tool access before the grader reads the submission once.
            self.stop_container()
            self._graded = True
        return super().grade()

    def _grade_instance(self, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
        if self._sealed is not None:
            return grade_sealed_campaign(outputs_dir, truth)
        if self._lab is not None:
            self._lab.freeze()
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
        if self._sealed is not None:
            dest_dir = assert_sealed_output_safe(dest_dir)
            if dest_dir.exists() and any(dest_dir.iterdir()):
                raise ValueError("Sealed snapshots require an empty destination.")
            self.stop_container()
        super().snapshot_outputs(dest_dir)
        if self._lab is not None:
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / "_host_lab_ledger.json").write_text(
                json.dumps(self._lab.export_authoritative_state(), indent=2) + "\n",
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
