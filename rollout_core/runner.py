"""High-concurrency OpenAI-compatible multi-turn rollout loop and sweep runner."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import ssl
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .sandbox import BaseFourToolEnv, InfraGradingError, SandboxMode

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class _NonRetryableAPIError(RuntimeError):
    """Permanent HTTP 4xx error that should not be retried."""


def estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content) // 3 + 8
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += len(str(part.get("text", ""))) // 3 + 4
                elif part.get("type") == "image_url":
                    total += 1400
        if msg.get("tool_calls"):
            total += len(json.dumps(msg["tool_calls"])) // 3 + 12
        if msg.get("reasoning"):
            total += len(str(msg["reasoning"])) // 3
    return total


def compact_messages(
    messages: list[dict[str, Any]],
    ceiling: int,
    *,
    last_prompt_tokens: int = 0,
) -> tuple[list[dict[str, Any]], bool]:
    """Deterministically compact middle turns if observed or estimated tokens exceed ceiling."""
    current = max(int(last_prompt_tokens), estimate_message_tokens(messages))
    if current <= ceiling or len(messages) <= 12:
        return messages, False

    head = messages[:2]
    tail_len = 8
    split_idx = max(2, len(messages) - tail_len)
    while split_idx > 2 and (
        messages[split_idx].get("role") == "tool"
        or (
            messages[split_idx].get("role") == "user"
            and messages[split_idx - 1].get("role") == "tool"
        )
    ):
        split_idx -= 1
    middle = messages[2:split_idx]
    tail = messages[split_idx:]
    if not middle:
        return messages, False

    notes: list[str] = []
    for m in middle:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = (tc.get("function") or {}).get("name", "?")
                raw_args = str((tc.get("function") or {}).get("arguments", ""))[:120]
                notes.append(f"- called {fn}({raw_args})")
        elif m.get("role") == "tool":
            txt = str(m.get("content", "")).splitlines()[0][:120] if m.get("content") else ""
            if txt:
                notes.append(f"  -> {txt}")

    summary_text = (
        "[Deterministic context compaction summary of earlier tool turns]\n"
        + "\n".join(notes[-40:])
        + "\nInspect /work/outputs/ or re-read files as needed."
    )
    compacted = head + [{"role": "user", "content": summary_text}] + tail
    return compacted, True


def _strip_old_images_batched(messages: list[dict[str, Any]], max_images: int = 12, keep_after_prune: int = 6) -> list[dict[str, Any]]:
    """Prune older image payloads in batches to preserve KV prompt caching."""
    img_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
    ]
    if len(img_indices) <= max_images:
        return messages
    drop = set(img_indices[:-keep_after_prune])
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if i in drop:
            texts = [str(p.get("text", "")) for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
            out.append({"role": m["role"], "content": " ".join(texts) + " [earlier image omitted; call read again to inspect]"})
        else:
            out.append(m)
    return out


def _load_api_key(api_key_env: str = "OPENROUTER_API_KEY", base_url: str = DEFAULT_BASE_URL) -> str:
    val = os.environ.get(api_key_env, "").strip()
    if val:
        return val
    if "openrouter.ai" not in base_url.lower():
        return "EMPTY"
    raise RuntimeError(f"{api_key_env} not set in environment.")


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def _normalize_tool_calls(raw_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee every stored tool_call has a stable ID and valid JSON arguments string."""
    norm: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}_{idx}")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args)
        elif isinstance(raw_args, str):
            try:
                json.loads(raw_args)
                args_str = raw_args
            except Exception:
                args_str = json.dumps({"_raw_invalid_args": raw_args[:500]})
        else:
            args_str = "{}"
        norm.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": fn_name, "arguments": args_str},
        })
    return norm


def _sanitize_trajectory_for_export(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace raw base64 JPEGs with sha256 digests so exported sample trajectories stay light."""
    clean: list[dict[str, Any]] = []
    for m in messages:
        item = {k: v for k, v in m.items() if k != "content"}
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url", ""))
                    dig = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
                    parts.append({"type": "image_ref", "sha256_prefix": dig, "bytes": len(url)})
                else:
                    parts.append(p)
            item["content"] = parts
        else:
            item["content"] = c
        clean.append(item)
    return clean


async def _chat_completion_with_retry(
    client: httpx.AsyncClient,
    api_key: str,
    payload: dict[str, Any],
    *,
    base_url: str = DEFAULT_BASE_URL,
    x_title: str = "magnet-benchmarks",
    max_retries: int = 8,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": x_title,
    }
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await client.post(endpoint, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                if "error" in data:
                    code = (data["error"] or {}).get("code") if isinstance(data["error"], dict) else None
                    if code in (400, 401, 403, 404, 422):
                        raise _NonRetryableAPIError(f"API error: {data['error']}")
                    raise RuntimeError(f"API error: {data['error']}")
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict) and choices[0].get("error"):
                    raise RuntimeError(f"Choice error: {choices[0]['error']}")
                return data
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                retry_after = resp.headers.get("retry-after")
                try:
                    wait_s = float(retry_after) if retry_after else min(45.0, (1.8 ** attempt) + random.uniform(0.3, 1.5))
                except ValueError:
                    wait_s = min(45.0, (1.8 ** attempt) + random.uniform(0.3, 1.5))
                await asyncio.sleep(min(60.0, max(0.5, wait_s)))
                continue
            raise _NonRetryableAPIError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        except _NonRetryableAPIError:
            raise
        except (httpx.HTTPError, ssl.SSLError, OSError, RuntimeError) as exc:
            last_err = exc
            if attempt + 1 >= max_retries:
                break
            await asyncio.sleep(min(45.0, (1.8 ** attempt) + random.uniform(0.3, 1.5)))
    raise RuntimeError(f"Request failed after {max_retries} attempts: {last_err}")


async def run_turn_loop(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    env: BaseFourToolEnv,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    turn_cap: int,
    model: str,
    provider: str | None = None,
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    base_url: str = DEFAULT_BASE_URL,
    x_title: str = "magnet-benchmarks",
    require_outputs_on_stop: bool = True,
    max_nudges: int = 2,
) -> dict[str, Any]:
    """Shared multi-turn OpenAI-compatible tool loop used by single-agent and live-swarm runners."""
    full_history: list[dict[str, Any]] = list(messages)
    tool_wall_s = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    cached_tokens = 0
    cost_usd = 0.0
    peak_ctx = 0
    last_prompt_tokens = 0
    truncated = False
    finish_reason = ""
    error_msg = ""
    actual_provider = provider or ""
    warned_five = False
    nudges_used = 0
    start_turns = env.turns

    max_llm_steps = turn_cap + 4
    for _step_idx in range(max_llm_steps):
        messages = _strip_old_images_batched(messages, max_images=12, keep_after_prune=6)
        messages, did_compact = compact_messages(messages, compaction_ceiling, last_prompt_tokens=last_prompt_tokens)
        if did_compact:
            env.compactions += 1
            last_prompt_tokens = estimate_message_tokens(messages)
        est_ctx = estimate_message_tokens(messages)
        peak_ctx = max(peak_ctx, est_ctx)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        is_openrouter = "openrouter.ai" in base_url.lower()
        if provider:
            payload["provider"] = {
                "only": [provider],
                "allow_fallbacks": False,
                "data_collection": "deny",
                "sort": "throughput",
            }
        elif is_openrouter:
            payload["provider"] = {"data_collection": "deny", "sort": "throughput"}

        resp = await _chat_completion_with_retry(client, api_key, payload, base_url=base_url, x_title=x_title)
        if resp.get("provider"):
            actual_provider = str(resp["provider"])
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        prompt_tokens += pt
        completion_tokens += ct
        last_prompt_tokens = pt
        peak_ctx = max(peak_ctx, pt)
        comp_det = usage.get("completion_tokens_details") or {}
        prompt_det = usage.get("prompt_tokens_details") or {}
        reasoning_tokens += int(comp_det.get("reasoning_tokens") or 0)
        cached_tokens += int(prompt_det.get("cached_tokens") or 0)
        if usage.get("cost") is not None:
            try:
                cost_usd += float(usage["cost"])
            except (TypeError, ValueError):
                pass

        choices = resp.get("choices") or []
        if not choices:
            error_msg = "empty_choices"
            break
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice.get("message") or {}
        raw_tool_calls = msg.get("tool_calls") or []
        norm_calls = _normalize_tool_calls(raw_tool_calls) if raw_tool_calls else []

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if norm_calls:
            assistant_msg["tool_calls"] = norm_calls
        if msg.get("reasoning"):
            assistant_msg["reasoning"] = msg["reasoning"]
        messages.append(assistant_msg)
        full_history.append(assistant_msg)

        stage_turns = env.turns - start_turns
        if not norm_calls:
            has_req = (await asyncio.to_thread(env.has_required_outputs)) if require_outputs_on_stop else True
            if (finish_reason == "length" or not has_req) and nudges_used < max_nudges and stage_turns < turn_cap:
                nudges_used += 1
                missing = (await asyncio.to_thread(env.missing_required_outputs)) if require_outputs_on_stop else []
                if missing and env.required_output_files():
                    miss_note = f" Missing required deliverables under /work/outputs/: {', '.join(missing)}."
                else:
                    miss_note = ""
                nudge = {
                    "role": "user",
                    "content": (
                        "Continue using the tools to finish the task. "
                        "Write and verify all required deliverables under /work/outputs/ before stopping."
                        + miss_note
                    ),
                }
                messages.append(nudge)
                full_history.append(nudge)
                continue
            if finish_reason == "length":
                truncated = True
            break

        attached_images: list[tuple[str, bytes]] = []
        hit_done = False
        for tc in norm_calls:
            tc_id = tc["id"]
            fn = tc["function"]
            t_step = time.monotonic()
            step_res = await asyncio.to_thread(
                env.step,
                {"name": fn["name"], "arguments": fn["arguments"]},
            )
            tool_wall_s += time.monotonic() - t_step
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": step_res["text"],
            }
            messages.append(tool_msg)
            full_history.append(tool_msg)
            if step_res["images"]:
                p_label = "image"
                try:
                    p_label = str(json.loads(fn["arguments"]).get("path", "image"))
                except Exception:
                    pass
                for img_b in step_res["images"]:
                    attached_images.append((p_label, img_b))
            if step_res["done"] or (env.turns - start_turns) >= turn_cap:
                hit_done = True
                break

        extra_parts: list[dict[str, Any]] = []
        for p_label, img_b in attached_images:
            b64 = base64.b64encode(img_b).decode("ascii")
            extra_parts.append({"type": "text", "text": f"[Image from read({p_label})]"})
            extra_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        rem = turn_cap - (env.turns - start_turns)
        if not warned_five and 0 < rem <= 5:
            warned_five = True
            notice = (
                f"[Budget notice: {rem} tool calls remaining. Finalize and verify /work/outputs/ now.]"
                if require_outputs_on_stop
                else f"[Budget notice: {rem} tool calls remaining for this stage. Write your shared handoff and finish.]"
            )
            extra_parts.append({"type": "text", "text": notice})

        if extra_parts:
            follow = {"role": "user", "content": extra_parts if attached_images else extra_parts[0]["text"]}
            messages.append(follow)
            full_history.append(follow)

        if hit_done:
            truncated = True
            break
    else:
        truncated = True

    return {
        "full_history": full_history,
        "turns": env.turns - start_turns,
        "tool_wall_s": tool_wall_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": cached_tokens,
        "cost_usd": cost_usd,
        "peak_ctx": peak_ctx,
        "truncated": truncated,
        "finish_reason": finish_reason,
        "error": error_msg,
        "provider": actual_provider,
    }


async def run_openrouter_episode(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    env: BaseFourToolEnv,
    task: str,
    spec: Any,
    seed: int,
    rollout_idx: int,
    model: str,
    provider: str | None = None,
    style: str = "A",
    use_real: bool = False,
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    base_url: str = DEFAULT_BASE_URL,
    x_title: str = "magnet-benchmarks",
    trajectories_dir: Path | None = None,
    allow_local_llm: bool = False,
) -> dict[str, Any]:
    """Run one full multi-turn episode against an OpenAI-compatible endpoint."""
    if env.sandbox_mode is SandboxMode.LOCAL and not allow_local_llm:
        raise RuntimeError(
            "Refusing local sandbox mode for LLM rollouts (use sandbox_mode='docker', "
            "or pass allow_local_llm=True only in controlled local unit tests)."
        )
    t0 = time.monotonic()
    tool_wall_s = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    cached_tokens = 0
    cost_usd = 0.0
    peak_ctx = 0
    truncated = False
    finish_reason = ""
    error_msg = ""
    actual_provider = provider or ""
    full_history: list[dict[str, Any]] = []
    safe_stem = f"{_safe_slug(model)}__{style}__{task.replace('/', '__')}__s{seed}__r{rollout_idx}"

    try:
        init = await asyncio.to_thread(env.reset)
        loop_res = await run_turn_loop(
            client,
            api_key,
            env=env,
            messages=init["messages"],
            tools=init["tools"],
            turn_cap=int(init["turn_cap"]),
            model=model,
            provider=provider,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            compaction_ceiling=compaction_ceiling,
            base_url=base_url,
            x_title=x_title,
            require_outputs_on_stop=True,
        )
        full_history = loop_res["full_history"]
        tool_wall_s = loop_res["tool_wall_s"]
        prompt_tokens = loop_res["prompt_tokens"]
        completion_tokens = loop_res["completion_tokens"]
        reasoning_tokens = loop_res["reasoning_tokens"]
        cached_tokens = loop_res["cached_tokens"]
        cost_usd = loop_res["cost_usd"]
        peak_ctx = loop_res["peak_ctx"]
        truncated = loop_res["truncated"]
        finish_reason = loop_res["finish_reason"]
        error_msg = loop_res["error"]
        actual_provider = loop_res["provider"]

        # Stop the agent container BEFORE snapshotting and grading so background processes cannot mutate /work/outputs
        await asyncio.to_thread(env.stop_container)

        # Preserve agent outputs safely (never following symlinks) before closing
        if trajectories_dir is not None:
            await asyncio.to_thread(env.snapshot_outputs, trajectories_dir / f"{safe_stem}__outputs")

        # InfraGradingError propagates to error_msg so --resume retries instead of poisoning reward with 0.0
        try:
            grade_res = await asyncio.to_thread(env.grade)
        except InfraGradingError as infra_exc:
            error_msg = f"infra_grading_error: {infra_exc}"
            grade_res = {
                "score": 0.0,
                "passed": False,
                "hard_fails": ["infra_grading_error"],
                "parts": {"grader_error": str(infra_exc)[:300]},
                "tags": ["infra_grading_error"],
            }
        except Exception as g_exc:
            grade_res = {
                "score": 0.0,
                "passed": False,
                "hard_fails": ["grader_exception"],
                "parts": {"grader_error": str(g_exc)[:300]},
                "tags": ["grader_exception"],
            }
    except Exception as exc:
        error_msg = str(exc)
        grade_res = {"score": 0.0, "passed": False, "hard_fails": ["runner_error"], "parts": {}, "tags": ["runner_error"]}
        try:
            await asyncio.to_thread(env.stop_container)
        except Exception:
            pass
        if trajectories_dir is not None and env.work_dir is not None:
            try:
                await asyncio.to_thread(env.snapshot_outputs, trajectories_dir / f"{safe_stem}__outputs")
            except Exception:
                pass
        if env.work_dir is not None and (env.work_dir / "outputs").is_dir() and not (env.work_dir / "outputs").is_symlink() and any((env.work_dir / "outputs").iterdir()):
            try:
                partial_grade = await asyncio.to_thread(env.grade)
                grade_res["parts"]["partial_grade_on_error"] = partial_grade
            except Exception:
                pass
    finally:
        await asyncio.to_thread(env.close)

    traj_rel = ""
    if trajectories_dir is not None:
        trajectories_dir.mkdir(parents=True, exist_ok=True)
        tpath = trajectories_dir / f"{safe_stem}.json"
        tpath.write_text(
            json.dumps(
                {
                    "task": task,
                    "seed": seed,
                    "style": style,
                    "rollout_idx": rollout_idx,
                    "model": model,
                    "provider": actual_provider,
                    "finish_reason": finish_reason,
                    "grade": grade_res,
                    "messages": _sanitize_trajectory_for_export(full_history),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        traj_rel = tpath.name

    wall_s = round(time.monotonic() - t0, 2)
    return {
        "task": task,
        "family": spec.family,
        "tier": spec.tier,
        "capability_tier": spec.capability_tier,
        "use_real": bool(use_real),
        "seed": seed,
        "style": style,
        "rollout_idx": rollout_idx,
        "model": model,
        "provider": actual_provider,
        "harness": "4tool_loop",
        "score": float(grade_res.get("score", 0.0)),
        "passed": bool(grade_res.get("passed", False)),
        "hard_fails": list(grade_res.get("hard_fails") or []),
        "tags": list(grade_res.get("tags") or []),
        "parts": dict(grade_res.get("parts") or {}),
        "turns": env.turns,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": cached_tokens,
        "images_seen": env.images_seen,
        "peak_context_tokens": peak_ctx,
        "compactions": env.compactions,
        "truncated": truncated,
        "finish_reason": finish_reason,
        "error": error_msg,
        "cost_usd": round(cost_usd, 6),
        "wall_s": wall_s,
        "tool_wall_s": round(tool_wall_s, 2),
        "trajectory_file": traj_rel,
    }


async def run_sweep(
    *,
    env_factory: Callable[[str, int], BaseFourToolEnv],
    task_specs: dict[str, Any],
    all_task_slugs: list[str],
    tasks: list[str],
    seeds_per_task: int,
    rollouts_per_instance: int,
    base_seed: int,
    model: str,
    provider: str | None,
    out_jsonl: Path,
    concurrency: int = 20,
    style: str = "A",
    use_real: bool = False,
    temperature: float | None = 0.6,
    top_p: float | None = 0.95,
    max_tokens: int = 16384,
    reasoning_effort: str | None = "high",
    compaction_ceiling: int = 230000,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    x_title: str = "magnet-benchmarks",
    trajectories_dir: Path | None = None,
    allow_local_llm: bool = False,
    explicit_seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Run a resumable concurrent rollout sweep and stream each completed episode to out_jsonl."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, str, str, str, int, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    k = (
                        str(rec.get("model", "")),
                        str(rec.get("harness", "4tool_loop")),
                        str(rec.get("style", "A")),
                        str(rec["task"]),
                        int(rec["seed"]),
                        int(rec["rollout_idx"]),
                    )
                    done_keys.add(k)
                    existing_records.append(rec)
            except Exception:
                pass

    jobs: list[tuple[str, int, int]] = []
    for slug in tasks:
        if explicit_seeds is not None:
            seed_list = [int(s) for s in explicit_seeds]
        else:
            slot = getattr(task_specs[slug], "seed_slot", None)
            t_idx = all_task_slugs.index(slug) if slot is None else int(slot)
            seed_list = [base_seed + t_idx * 100 + s_idx for s_idx in range(seeds_per_task)]
        for seed in seed_list:
            for r_idx in range(rollouts_per_instance):
                key = (model, "4tool_loop", style, slug, seed, r_idx)
                if key not in done_keys:
                    jobs.append((slug, seed, r_idx))

    if not jobs:
        print(f"All {len(done_keys)} matching episodes already completed in {out_jsonl}.")
        return existing_records

    api_key = _load_api_key(api_key_env=api_key_env, base_url=base_url)

    print(f"Running {len(jobs)} episodes ({len(done_keys)} resumed) on {model} [{provider or 'auto'}] at concurrency={concurrency}.")
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()
    new_records: list[dict[str, Any]] = []
    completed = 0
    t_start = time.monotonic()

    limits = httpx.Limits(max_connections=max(32, concurrency * 2), max_keepalive_connections=max(16, concurrency))
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=60.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        async def _worker(slug: str, seed: int, r_idx: int) -> None:
            nonlocal completed
            async with sem:
                env = env_factory(slug, seed)
                rec = await run_openrouter_episode(
                    client,
                    api_key,
                    env=env,
                    task=slug,
                    spec=task_specs[slug],
                    seed=seed,
                    rollout_idx=r_idx,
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
                    x_title=x_title,
                    trajectories_dir=trajectories_dir,
                    allow_local_llm=allow_local_llm,
                )
            async with lock:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                new_records.append(rec)
                completed += 1
                elapsed = time.monotonic() - t_start
                print(
                    f"[{completed}/{len(jobs)} | {elapsed:.0f}s] {slug} s={seed} r={r_idx} "
                    f"score={rec['score']:.3f} turns={rec['turns']} imgs={rec['images_seen']} "
                    f"cost_usd={rec['cost_usd']:.4f} err={rec['error'] or 'none'}",
                    flush=True,
                )

        results = await asyncio.gather(*(_worker(s, sd, r) for s, sd, r in jobs), return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                raise r

    return existing_records + new_records
