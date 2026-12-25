"""Tests for optional 2-3 worker live_swarm adapter via real httpx.MockTransport + scorecard compat."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from investigation_env.live_swarm import run_live_swarm_episode
from investigation_env.scorecard import build_scorecard


def test_live_swarm_cross_challenge_via_real_http_transport_and_scorecard_compat(tmp_path: Path) -> None:
    """Exercise the real _chat_completion_with_retry + run_turn_loop HTTP path."""
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        messages = payload["messages"]
        user_msg = str(messages[1]["content"])

        if len(messages) > 2:
            body = {
                "provider": "mock-http",
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "cost": 0.0001},
                "choices": [{"finish_reason": "stop", "message": {"content": "stage done"}}],
            }
            return httpx.Response(200, json=body)

        if "(proposer)" in user_msg:
            tc = {
                "id": "tc_prop",
                "type": "function",
                "function": {
                    "name": "write",
                    "arguments": json.dumps({"path": "shared/worker_a/draft.txt", "content": "draft proposal\n"}),
                },
            }
        elif "(challenger)" in user_msg:
            tc = {
                "id": "tc_chal",
                "type": "function",
                "function": {
                    "name": "write",
                    "arguments": json.dumps({"path": "shared/reviews/challenger_review.json", "content": json.dumps({"verdict": "accept", "resolved": True})}),
                },
            }
        else:
            tc = {
                "id": "tc_syn",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({
                        "command": (
                            "python3 -c 'import json; open(\"shared/board.jsonl\", \"a\").write(json.dumps({\"event\":\"final\"})+\"\\n\"); "
                            "open(\"outputs/answer.json\", \"w\").write(json.dumps({\"files\": {}}))'"
                        )
                    }),
                },
            }
        body = {
            "provider": "mock-http",
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "cost": 0.0002},
            "choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [tc]}}],
        }
        return httpx.Response(200, json=body)

    async def _run() -> dict[str, Any]:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await run_live_swarm_episode(
                protocol="swarm/live-cross-challenge",
                task="intake/filter-instrument-stream",
                seed=5000,
                rollout_idx=2,
                model="mock-model",
                sandbox_mode="local",
                allow_local_llm=True,
                trajectories_dir=tmp_path / "traj",
                work_parent=tmp_path,
                http_client=client,
            )

    rec = asyncio.run(_run())
    assert len(seen_payloads) >= 6
    assert rec["task"] == "intake/filter-instrument-stream"
    assert rec["rollout_idx"] == 2
    assert rec["parts"]["swarm_protocol"] == "swarm/live-cross-challenge"
    assert rec["parts"]["n_stages"] == 3
    assert rec["parts"]["board_messages"] >= 2
    assert rec["error"] == ""
    assert rec["trajectory_file"] and (tmp_path / "traj" / rec["trajectory_file"]).is_file()

    sc = build_scorecard([rec])
    assert len(sc["tasks"]) == 1
    assert sc["tasks"][0]["task"] == "intake/filter-instrument-stream"


def test_live_swarm_wave1_budget_reserve_enforced_and_released(tmp_path: Path) -> None:
    """Wave 1 Proposer cannot spend reserved Challenger credits; Wave 2 Challenger can."""
    stage_tool_texts: dict[str, list[str]] = {"proposer": [], "challenger": [], "synthesizer": []}

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        messages = payload["messages"]
        user_msg = str(messages[1]["content"])
        role = "proposer" if "(proposer)" in user_msg else ("challenger" if "(challenger)" in user_msg else "synthesizer")
        tool_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
        stage_tool_texts[role] = tool_msgs

        if role == "proposer" and len(tool_msgs) == 0:
            # Style A discover_budget=350; reserve=0.30 -> Wave 1 cap=245 -> 5*50=250 must reject 5th call
            tcs = [
                {
                    "id": f"p_{i}",
                    "type": "function",
                    "function": {
                        "name": "write",
                        "arguments": json.dumps({
                            "path": f"lab/requests/worker_a_{i:02d}.json",
                            "content": json.dumps({"operation": "intervene", "x1": 0.0, "x2": 0.0, "x3": 0.0}),
                        }),
                    },
                }
                for i in range(5)
            ]
            return httpx.Response(200, json={"usage": {"prompt_tokens": 50, "completion_tokens": 20}, "choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": tcs}}]})

        if role == "challenger" and len(tool_msgs) == 0:
            # Reserve is released (full 350 credits restored) -> 2 more interventions succeed (total 300 <= 350)
            tcs = [
                {
                    "id": f"c_{i}",
                    "type": "function",
                    "function": {
                        "name": "write",
                        "arguments": json.dumps({
                            "path": f"lab/requests/worker_b_{i:02d}.json",
                            "content": json.dumps({"operation": "intervene", "x1": 0.5, "x2": -0.5, "x3": 0.0}),
                        }),
                    },
                }
                for i in range(2)
            ]
            return httpx.Response(200, json={"usage": {"prompt_tokens": 50, "completion_tokens": 20}, "choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": tcs}}]})

        if role == "synthesizer" and len(tool_msgs) == 0:
            tc = {
                "id": "s_0",
                "type": "function",
                "function": {
                    "name": "write",
                    "arguments": json.dumps({"path": "outputs/predict.py", "content": "def predict(rows):\n    return [0.0 for _ in rows]\n"}),
                },
            }
            return httpx.Response(200, json={"usage": {"prompt_tokens": 50, "completion_tokens": 20}, "choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [tc]}}]})

        return httpx.Response(200, json={"usage": {"prompt_tokens": 50, "completion_tokens": 10}, "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]})

    async def _run() -> dict[str, Any]:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await run_live_swarm_episode(
                protocol="swarm/live-cross-challenge",
                task="investigation/discover-response-mechanism",
                seed=5000,
                model="mock-model",
                sandbox_mode="local",
                allow_local_llm=True,
                challenger_reserve_frac=0.30,
                work_parent=tmp_path,
                http_client=client,
            )

    rec = asyncio.run(_run())
    assert any("worker_a_04: rejected" in t for t in stage_tool_texts["proposer"])
    assert all("complete" in t for t in stage_tool_texts["challenger"])
    assert rec["parts"]["n_experiments"] == 6
    assert rec["parts"]["credits_used"] == 300


def test_live_swarm_refuses_local_and_invalid_reserve(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Refusing local sandbox mode"):
        asyncio.run(
            run_live_swarm_episode(
                protocol="swarm/live-adversarial-falsification",
                task="investigation/closed-loop-qualification",
                seed=5000,
                sandbox_mode="local",
                allow_local_llm=False,
                work_parent=tmp_path,
            )
        )
    with pytest.raises(ValueError, match="challenger_reserve_frac"):
        asyncio.run(
            run_live_swarm_episode(
                protocol="swarm/live-cross-challenge",
                task="investigation/closed-loop-qualification",
                seed=5000,
                sandbox_mode="local",
                allow_local_llm=True,
                challenger_reserve_frac=1.0,
                work_parent=tmp_path,
            )
        )
