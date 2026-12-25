"""Tests for rollout_core sandbox security, symlink guards, InfraGradingError, fresh-container exec, and scorecard."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from rollout_core.runner import run_openrouter_episode
from rollout_core.sandbox import (
    BaseFourToolEnv,
    InfraGradingError,
    run_in_fresh_container,
    safe_copy_regular_tree,
    safe_read_output_json,
    safe_read_output_text,
)
from rollout_core.scorecard import build_scorecard, load_episodes


def _docker_available() -> bool:
    chk = subprocess.run(["docker", "image", "inspect", "sem-env:latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return chk.returncode == 0


@dataclass(frozen=True)
class _DummySpec:
    slug: str
    family: str = "dummy"
    tier: str = "short"
    capability_tier: str = "skill"
    turn_cap: int = 10


class _DummyEnv(BaseFourToolEnv):
    CONTAINER_PREFIX = "inv-test-"
    WORK_PREFIX = "inv_test_"

    def __init__(self, *, raise_infra: bool = False, sandbox_mode: str = "local", work_parent: Path | None = None):
        self._raise_infra = raise_infra
        super().__init__(
            "dummy/task",
            1,
            task_specs={"dummy/task": _DummySpec("dummy/task")},
            sandbox_mode=sandbox_mode,
            work_parent=work_parent,
        )

    def required_output_files(self) -> list[str]:
        return ["answer.json"]

    def _build_instance(self, work_dir: Path) -> tuple[str, dict[str, Any]]:
        (work_dir / "inputs").mkdir(parents=True, exist_ok=True)
        (work_dir / "outputs").mkdir(parents=True, exist_ok=True)
        (work_dir / "inputs" / "hello.txt").write_text("hi\n", encoding="utf-8")
        return "Write outputs/answer.json.", {"ok": True}

    def _grade_instance(self, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
        if self._raise_infra:
            raise InfraGradingError("simulated docker daemon hiccup")
        ans = safe_read_output_json(outputs_dir, "answer.json")
        return {"score": 1.0 if ans == {"ok": True} else 0.0, "passed": ans == {"ok": True}, "hard_fails": [], "parts": {}, "tags": []}


def test_invalid_sandbox_mode_rejected_at_boundary(tmp_path: Path) -> None:
    """Typo in sandbox_mode must raise immediately instead of falling back to host execution."""
    with pytest.raises(ValueError, match="Unsupported sandbox_mode"):
        _DummyEnv(sandbox_mode="dockr", work_parent=tmp_path)


def test_symlink_and_unreadable_output_guards(tmp_path: Path) -> None:
    secret_dir = tmp_path / "host_secret"
    secret_dir.mkdir()
    (secret_dir / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    (out_dir / "good.json").write_text('{"x": 1}\n', encoding="utf-8")
    os.symlink(secret_dir / "secret.txt", out_dir / "leak.txt")
    os.symlink(secret_dir, out_dir / "leak_dir")

    assert safe_read_output_json(out_dir, "good.json") == {"x": 1}
    assert safe_read_output_text(out_dir, "leak.txt") is None
    assert safe_read_output_text(out_dir, "leak_dir/secret.txt") is None

    snap = tmp_path / "snapshot"
    stats = safe_copy_regular_tree(out_dir, snap)
    assert stats["copied_files"] == 1
    assert stats["skipped_symlinks"] == 2
    assert (snap / "good.json").is_file()
    assert not (snap / "leak.txt").exists()
    assert not (snap / "leak_dir").exists()

    # Entire outputs/ replaced with symlink is rejected by grade()
    env = _DummyEnv(work_parent=tmp_path)
    try:
        env.reset()
        assert env.work_dir is not None
        (env.work_dir / "outputs").rmdir()
        os.symlink(secret_dir, env.work_dir / "outputs")
        res = env.grade()
        assert res["score"] == 0.0
        assert "symlink_outputs" in res["hard_fails"]
    finally:
        env.close()

    # Unreadable outputs directory fails closed via public helpers without crashing
    locked_env = _DummyEnv(work_parent=tmp_path)
    try:
        locked_env.reset()
        assert locked_env.work_dir is not None
        locked_out = locked_env.work_dir / "outputs"
        (locked_out / "answer.json").write_text('{"ok": true}\n', encoding="utf-8")
        locked_out.chmod(0)
        try:
            assert safe_read_output_json(locked_out, "answer.json") is None
            assert locked_env.has_required_outputs() is False
        finally:
            locked_out.chmod(0o755)
    finally:
        locked_env.close()


def test_local_sandbox_refused_for_llm_rollout(tmp_path: Path) -> None:
    env = _DummyEnv(sandbox_mode="local", work_parent=tmp_path)

    async def _run() -> None:
        async with httpx.AsyncClient() as client:
            await run_openrouter_episode(
                client,
                "fake-key",
                env=env,
                task="dummy/task",
                spec=_DummySpec("dummy/task"),
                seed=1,
                rollout_idx=0,
                model="test-model",
                allow_local_llm=False,
            )

    with pytest.raises(RuntimeError, match="Refusing local sandbox mode"):
        asyncio.run(_run())
    env.close()


def test_infra_grading_error_sets_episode_error_via_http_transport(tmp_path: Path) -> None:
    """Exercise the real HTTP completion path via httpx.MockTransport (no private monkeypatch)."""
    env = _DummyEnv(raise_infra=True, sandbox_mode="local", work_parent=tmp_path)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "provider": "mock",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "choices": [{"finish_reason": "stop", "message": {"content": "done", "tool_calls": []}}],
            },
        )

    async def _run() -> dict[str, Any]:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await run_openrouter_episode(
                client,
                "fake-key",
                env=env,
                task="dummy/task",
                spec=_DummySpec("dummy/task"),
                seed=1,
                rollout_idx=0,
                model="test-model",
                allow_local_llm=True,
            )

    rec = asyncio.run(_run())
    assert "infra_grading_error" in rec["error"]
    assert "infra_grading_error" in rec["hard_fails"]


@pytest.mark.skipif(not _docker_available(), reason="sem-env:latest image not available")
def test_fresh_container_execution_grader_and_forged_exit_code_guard(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "user_mod.py").write_text("def compute(x):\n    return x * 2 + 1\n", encoding="utf-8")
    harness = (
        "import json, os, sys\n"
        "sys.path.insert(0, os.environ['GRADE_SUBMISSION_DIR'])\n"
        "import user_mod\n"
        "data = json.loads(open(os.path.join(os.environ['GRADE_HIDDEN_DIR'], 'x.json')).read())\n"
        "out = {'vals': [user_mod.compute(v) for v in data['xs']]}\n"
        "open(os.path.join(os.environ['GRADE_OUT_DIR'], 'result.json'), 'w').write(json.dumps(out))\n"
    )
    res = run_in_fresh_container(
        sub,
        harness,
        {"x.json": json.dumps({"xs": [2, 5, 10]}).encode("utf-8")},
        sandbox_mode="docker",
        container_prefix="inv-grade-",
        cpuset_cpus="0-4,10-14",
        work_parent=tmp_path,
    )
    assert res["ok"] is True
    assert res["result"] == {"vals": [5, 11, 21]}

    # Forged docker stderr + exit code 125 from untrusted code must NOT trigger InfraGradingError
    bad_sub = tmp_path / "predict.py"
    bad_sub.write_text("import os, sys\nsys.stderr.write('docker: forged'); sys.stderr.flush(); os._exit(125)\n", encoding="utf-8")
    bad_harness = "import os, sys\nsys.path.insert(0, os.environ['GRADE_SUBMISSION_DIR'])\nimport predict\n"
    bad_res = run_in_fresh_container(bad_sub, bad_harness, {}, sandbox_mode="docker", container_prefix="inv-grade-", work_parent=tmp_path)
    assert bad_res["ok"] is False

    # tmpfs_exec=True supports executable files inside /tmp (needed by compiled solver caches)
    exec_sub = tmp_path / "exec_mod.py"
    exec_sub.write_text(
        "import os, subprocess\n"
        "def run_check():\n"
        "    p = '/tmp/ok.sh'\n"
        "    open(p, 'w').write('#!/bin/sh\\necho EXEC_OK\\n')\n"
        "    os.chmod(p, 0o755)\n"
        "    return subprocess.check_output([p], text=True).strip()\n",
        encoding="utf-8",
    )
    exec_harness = (
        "import json, os, sys\n"
        "sys.path.insert(0, os.environ['GRADE_SUBMISSION_DIR'])\n"
        "import exec_mod\n"
        "open(os.path.join(os.environ['GRADE_OUT_DIR'], 'result.json'), 'w').write(json.dumps({'out': exec_mod.run_check()}))\n"
    )
    exec_res = run_in_fresh_container(
        exec_sub,
        exec_harness,
        {},
        sandbox_mode="docker",
        container_prefix="inv-grade-",
        tmpfs_exec=True,
        cpuset_cpus="0-4,10-14",
        work_parent=tmp_path,
    )
    assert exec_res["ok"] is True and exec_res["result"] == {"out": "EXEC_OK"}

    # BaseFourToolEnv mounts /work/inputs read-only inside Docker
    ro_env = _DummyEnv(sandbox_mode="docker", work_parent=tmp_path)
    try:
        ro_env.reset()
        step_ro = ro_env.step({"name": "bash", "arguments": {"command": "touch /work/inputs/tamper.txt"}})
        assert "exit_code=0" not in step_ro["text"]
    finally:
        ro_env.close()

    leaked = subprocess.check_output(["docker", "ps", "-aq", "--filter", "name=inv-grade-"], text=True).strip()
    assert leaked == ""
    leaked_env = subprocess.check_output(["docker", "ps", "-aq", "--filter", "name=inv-test-"], text=True).strip()
    assert leaked_env == ""


def test_snapshot_skips_underscore_entries_and_load_episodes_separates_harnesses(tmp_path: Path) -> None:
    env = _DummyEnv(work_parent=tmp_path)
    try:
        env.reset()
        assert env.work_dir is not None
        out = env.work_dir / "outputs"
        (out / "answer.json").write_text('{"ok": true}\n', encoding="utf-8")
        (out / "_host_lab_ledger.json").mkdir()
        (out / "_internal_note.txt").write_text("ignore\n", encoding="utf-8")
        snap = tmp_path / "snap_out"
        env.snapshot_outputs(snap)
        assert (snap / "answer.json").is_file()
        assert not (snap / "_host_lab_ledger.json").exists()
        assert not (snap / "_internal_note.txt").exists()
    finally:
        env.close()

    ep_path = tmp_path / "mixed_harness.jsonl"
    rows = [
        {"task": "a/live", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 0, "score": 0.4, "passed": False, "cost_usd": 0.1},
        {"task": "a/live", "model": "m1", "harness": "native_cli", "style": "A", "seed": 1, "rollout_idx": 0, "score": 0.9, "passed": True, "cost_usd": 0.0},
    ]
    ep_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded, gross = load_episodes(ep_path)
    assert len(loaded) == 2
    assert gross == 0.1
    by_h = {r.get("harness", "4tool_loop"): r["score"] for r in loaded}
    assert by_h == {"4tool_loop": 0.4, "native_cli": 0.9}


def test_scorecard_unknown_task_grouping_variance_and_pass_pow_k() -> None:
    specs = {
        "a/live": _DummySpec("a/live", capability_tier="job"),
        "a/sat": _DummySpec("a/sat", capability_tier="prerequisite"),
    }
    with pytest.raises(ValueError, match="Unknown task"):
        build_scorecard(
            [{"task": "bogus/x", "seed": 1, "rollout_idx": 0, "score": 0.5}],
            task_specs=specs,
            all_task_slugs=list(specs),
            task_presets={"core": ["a/live"]},
        )

    # Grouping by (model, style, seed) keeps m1 vs m2 differences from inflating within_instance_std
    flat_eps = [
        {"task": "a/live", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 0, "score": 0.2, "passed": False},
        {"task": "a/live", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 1, "score": 0.2, "passed": False},
        {"task": "a/live", "model": "m2", "style": "A", "seed": 1, "rollout_idx": 0, "score": 0.9, "passed": True},
        {"task": "a/live", "model": "m2", "style": "A", "seed": 1, "rollout_idx": 1, "score": 0.9, "passed": True},
    ]
    sc_flat = build_scorecard(
        flat_eps,
        task_specs=specs,
        all_task_slugs=list(specs),
        task_presets={"core": ["a/live"]},
        include_variance_diagnostics=True,
    )
    assert sc_flat["tasks"][0]["within_instance_std"] == 0.0
    assert sc_flat["tasks"][0]["flat_group_share"] == 1.0
    assert sc_flat["tasks"][0]["rl_variance_ok"] is False

    # Genuine within-instance variance + pass^k diagnostics
    mixed_eps = [
        {"task": "a/sat", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 0, "score": 1.0, "passed": True},
        {"task": "a/sat", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 1, "score": 1.0, "passed": True},
        {"task": "a/live", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 0, "score": 0.25, "passed": False},
        {"task": "a/live", "model": "m1", "style": "A", "seed": 1, "rollout_idx": 1, "score": 1.0, "passed": True},
    ]
    sc_mix = build_scorecard(
        mixed_eps,
        task_specs=specs,
        all_task_slugs=list(specs),
        task_presets={"core": ["a/live"]},
        include_variance_diagnostics=True,
    )
    by_t = {r["task"]: r for r in sc_mix["tasks"]}
    assert by_t["a/live"]["rl_signal"] == "live"
    assert by_t["a/live"]["rl_variance_ok"] is True
    assert by_t["a/live"]["pass_pow_k"] == 0.0
    assert by_t["a/sat"]["rl_signal"] == "saturated"
    assert by_t["a/sat"]["pass_pow_k"] == 1.0
