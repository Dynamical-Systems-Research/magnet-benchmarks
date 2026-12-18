"""Isolated tool-loop environment and high-concurrency OpenRouter rollout runner for sem_env.

Exposes four minimal agent tools (bash, read, write, edit) over a /work mount root.
Supports Docker isolation (--network none) and local subprocess mode for CPU unit tests.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
import hashlib
import io
import json
import os
import random
import re
import shutil
import ssl
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from .tasks import ALL_TASK_SLUGS, TASK_PRESETS, TASK_SPECS, build_instance, grade_instance

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
BINARY_EXTS = frozenset({".npz", ".npy", ".gz", ".zip", ".tar", ".bin", ".pdf"})
MAX_IMG_W = 1024
MAX_IMG_H = 684
MAX_BASH_CHARS = 24000
MAX_READ_CHARS = 32000

_ACTIVE_CONTAINERS: set[str] = set()


class _NonRetryableAPIError(RuntimeError):
    """Permanent HTTP 4xx error that should not be retried."""


def _cleanup_containers() -> None:
    for cid in list(_ACTIVE_CONTAINERS):
        subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        _ACTIVE_CONTAINERS.discard(cid)


atexit.register(_cleanup_containers)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside /work with Python scientific imaging libraries available.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run inside /work."},
                    "timeout_s": {"type": "integer", "description": "Optional timeout in seconds (default 60, max 180)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a text file or inspect an image file inside /work. "
                "When reading an image (.png, .jpg, .tif), returns image dimensions and attaches a visual JPEG preview."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to /work (or starting with /work/)."},
                    "offset": {"type": "integer", "description": "1-based start line for text files (default 1)."},
                    "limit": {"type": "integer", "description": "Max lines to read for text files (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write or overwrite a UTF-8 text file inside /work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path inside /work."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace one exact text span in an existing UTF-8 file inside /work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside /work."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace (must be unique)."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]


SYSTEM_PROMPT = (
    "You are an electron microscopy characterization engineer working inside /work. "
    "Read /work/GUIDE.md first to follow the exact calibration, seam classification, exclusion, and canonical output rules. "
    "You have four tools (bash, read, write, edit). "
    "Always inspect raw micrographs, 1:1 native crops, contact sheets, and audit plates visually with the read tool rather than trusting blind scripts. "
    "Write all required deliverables inside /work/outputs/ and verify their schema, active-ROI dimensions, and parity before ending your run. "
    "When all required outputs are written and verified, respond with a brief final summary and stop calling tools."
)


def _encode_image_for_vision(path: Path) -> tuple[str, list[bytes]]:
    with Image.open(path) as im:
        orig_w, orig_h = im.size
        mode = im.mode
        aspect = max(orig_w, orig_h) / max(1.0, float(min(orig_w, orig_h)))
        rgb = im.convert("RGB")
        if orig_w > MAX_IMG_W or orig_h > MAX_IMG_H:
            rgb.thumbnail((MAX_IMG_W, MAX_IMG_H), Image.Resampling.LANCZOS)
        shown_w, shown_h = rgb.size
        if aspect > 16.0 or min(shown_w, shown_h) < 24:
            msg = (
                f"Image {path.name} ({orig_w}x{orig_h}, mode={mode}) has an extreme aspect ratio "
                f"(preview would shrink to {shown_w}x{shown_h}). Save tiled or cropped plates near <= 1024x684 before calling read."
            )
            return msg, []
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        jpeg_bytes = buf.getvalue()
    info = f"Image {path.name} ({orig_w}x{orig_h}, mode={mode}, preview={shown_w}x{shown_h} JPEG)."
    return info, [jpeg_bytes]


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 40
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _safe_int(val: Any, default: int) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


class SemEnv:
    """Single-episode isolated environment for any of the 28 sem_env tasks."""

    def __init__(
        self,
        task: str,
        seed: int,
        *,
        style: str = "A",
        sandbox_mode: str = "docker",
        docker_image: str = "sem-env:latest",
        cpuset_cpus: str | None = None,
        memory_limit: str = "4g",
        max_turns_override: int | None = None,
        use_real: bool = False,
        real_split: str = "real_eval",
        real_cache_dir: Path | None = None,
        work_parent: Path | None = None,
    ) -> None:
        if task not in TASK_SPECS:
            raise ValueError(f"Unknown task slug: {task}")
        self.task = task
        self.spec = TASK_SPECS[task]
        self.turn_cap = int(max_turns_override) if max_turns_override else int(self.spec.turn_cap)
        self.seed = int(seed)
        self.style = style
        self.sandbox_mode = sandbox_mode
        self.docker_image = docker_image
        self.cpuset_cpus = cpuset_cpus
        self.memory_limit = memory_limit
        self.use_real = bool(use_real)
        self.real_split = real_split
        self.real_cache_dir = real_cache_dir
        self.work_parent = Path(work_parent) if work_parent else None

        self.work_dir: Path | None = None
        self._truth: dict[str, Any] | None = None
        self._container_name: str | None = None
        self.prompt: str = ""
        self.turns: int = 0
        self.images_seen: int = 0
        self.compactions: int = 0

    def reset(self) -> dict[str, Any]:
        self.close()
        if self.work_parent is not None:
            self.work_parent.mkdir(parents=True, exist_ok=True)
            self.work_dir = Path(tempfile.mkdtemp(prefix="sem_work_", dir=str(self.work_parent)))
        else:
            self.work_dir = Path(tempfile.mkdtemp(prefix="sem_work_"))

        self.prompt, self._truth = build_instance(
            self.task,
            self.seed,
            self.work_dir,
            style=self.style,
            use_real=self.use_real,
            real_split=self.real_split,
            real_cache_dir=self.real_cache_dir,
        )
        self.turns = 0
        self.images_seen = 0
        self.compactions = 0

        if self.sandbox_mode == "docker":
            self._start_container()

        inputs_list = sorted(
            str(p.relative_to(self.work_dir))
            for p in (self.work_dir / "inputs").rglob("*")
            if p.is_file()
        )
        # Never reveal internal task slug (keeps flat-control abstention blind to task identity)
        user_msg = (
            f"Working directory: /work\n"
            f"Tool-call budget: {self.turn_cap} calls\n"
            f"Available files under /work/inputs/: {', '.join(inputs_list)}\n\n"
            f"{self.prompt}"
        )
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "tools": TOOL_SCHEMAS,
            "turn_cap": self.turn_cap,
        }

    def _start_container(self) -> None:
        assert self.work_dir is not None
        cname = f"sem-env-{uuid.uuid4().hex[:12]}"
        uid = os.getuid()
        gid = os.getgid()
        cmd = [
            "docker", "run", "-d", "--rm", "--init",
            "--name", cname,
            "--network", "none",
            "--memory", self.memory_limit,
            "--pids-limit", "128",
            "--user", f"{uid}:{gid}",
            "-e", "MPLCONFIGDIR=/tmp/mpl",
            "-e", "HOME=/tmp",
            "-v", f"{self.work_dir.resolve()}:/work",
            "-w", "/work",
        ]
        if self.cpuset_cpus:
            cmd.extend(["--cpuset-cpus", self.cpuset_cpus])
        cmd.extend([self.docker_image, "sleep", "infinity"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start Docker container {cname}: {res.stderr.strip()}")
        self._container_name = cname
        _ACTIVE_CONTAINERS.add(cname)

    def _resolve_work_path(self, raw_path: str) -> Path:
        assert self.work_dir is not None
        p = raw_path.strip()
        if p == "/work":
            p = "."
        elif p.startswith("/work/"):
            p = p[len("/work/"):]
        elif p.startswith("/"):
            raise ValueError(f"Access outside /work is not allowed: {raw_path}")
        root = self.work_dir.resolve()
        target = (root / p).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes /work sandbox: {raw_path}") from exc
        return target

    def step(self, tool_call: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool call inside /work and return {text, images, done}."""
        assert self.work_dir is not None
        self.turns += 1
        name = str(tool_call.get("name", "")).strip()
        args = tool_call.get("arguments")
        if args is None:
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except Exception as exc:
                return {"text": f"Invalid JSON tool arguments: {exc}", "images": [], "done": self.turns >= self.turn_cap}
        if not isinstance(args, dict):
            return {"text": "Tool arguments must be a JSON object.", "images": [], "done": self.turns >= self.turn_cap}

        try:
            if name == "bash":
                text = self._tool_bash(str(args.get("command") or ""), _safe_int(args.get("timeout_s"), 60))
                return {"text": text, "images": [], "done": self.turns >= self.turn_cap}
            if name == "read":
                text, imgs = self._tool_read(
                    str(args.get("path") or ""),
                    _safe_int(args.get("offset"), 1),
                    _safe_int(args.get("limit"), 200),
                )
                self.images_seen += len(imgs)
                return {"text": text, "images": imgs, "done": self.turns >= self.turn_cap}
            if name == "write":
                text = self._tool_write(str(args.get("path") or ""), str(args.get("content") or ""))
                return {"text": text, "images": [], "done": self.turns >= self.turn_cap}
            if name == "edit":
                text = self._tool_edit(
                    str(args.get("path") or ""),
                    str(args.get("old_text") or ""),
                    str(args.get("new_text") or ""),
                )
                return {"text": text, "images": [], "done": self.turns >= self.turn_cap}
            return {"text": f"Unknown tool: {name}", "images": [], "done": self.turns >= self.turn_cap}
        except Exception as exc:
            return {"text": f"Tool error ({name}): {exc}", "images": [], "done": self.turns >= self.turn_cap}

    def _tool_bash(self, command: str, timeout_s: int) -> str:
        assert self.work_dir is not None
        timeout = max(5, min(180, int(timeout_s)))
        if self.sandbox_mode == "docker":
            if not self._container_name:
                raise RuntimeError("Docker container is not running.")
            # Run timeout inside the container so hung processes are killed cleanly
            cmd = [
                "docker", "exec", "-w", "/work", self._container_name,
                "timeout", "-k", "5", str(timeout), "bash", "-lc", command,
            ]
            env = None
            cwd = None
        else:
            cmd = ["timeout", "-k", "5", str(timeout), "bash", "-lc", command]
            env = {**os.environ, "MPLCONFIGDIR": str(self.work_dir / ".mpl")}
            cwd = str(self.work_dir)
        try:
            proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout + 12, check=False)
            if proc.returncode == 124:
                return f"Command timed out after {timeout}s."
            out = f"exit_code={proc.returncode}\n"
            if proc.stdout:
                out += proc.stdout
            if proc.stderr:
                out += ("\n" if out and not out.endswith("\n") else "") + "[stderr]\n" + proc.stderr
            return _truncate_text(out.strip() or "exit_code=0", MAX_BASH_CHARS)
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s."

    def _tool_read(self, raw_path: str, offset: int, limit: int) -> tuple[str, list[bytes]]:
        target = self._resolve_work_path(raw_path)
        if not target.exists():
            return f"File not found: {raw_path}", []
        if target.is_dir():
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return f"Directory {raw_path}:\n" + "\n".join(entries), []
        suf = target.suffix.lower()
        if suf in IMAGE_EXTS:
            info, imgs = _encode_image_for_vision(target)
            return info, imgs
        if suf in BINARY_EXTS:
            return f"Binary file {raw_path} ({target.stat().st_size} bytes). Inspect it via Python in bash (e.g. numpy.load).", []
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, offset) - 1
        end = start + max(1, min(800, limit))
        chunk = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines[start:end], start=start))
        header = f"File {raw_path} (lines {start + 1}-{min(len(lines), end)} of {len(lines)}):\n"
        return _truncate_text(header + chunk, MAX_READ_CHARS), []

    def _tool_write(self, raw_path: str, content: str) -> str:
        target = self._resolve_work_path(raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {raw_path}."

    def _tool_edit(self, raw_path: str, old_text: str, new_text: str) -> str:
        target = self._resolve_work_path(raw_path)
        if not target.is_file():
            return f"File not found: {raw_path}"
        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return f"old_text not found in {raw_path}."
        if count > 1:
            return f"old_text matched {count} times in {raw_path}; supply a unique snippet."
        target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Updated {raw_path}."

    def grade(self) -> dict[str, Any]:
        """Grade /work/outputs against host-side truth (never exposed inside /work)."""
        assert self.work_dir is not None and self._truth is not None
        return grade_instance(self.task, self.work_dir / "outputs", self._truth)

    def snapshot_outputs(self, dest_dir: Path) -> None:
        """Copy /work/outputs to dest_dir before closing so episodes can be re-graded offline."""
        if self.work_dir is None:
            return
        src = self.work_dir / "outputs"
        if not src.is_dir() or not any(src.iterdir()):
            return
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        shutil.copytree(src, dest_dir)

    def close(self, *, remove_work_dir: bool = True) -> None:
        if self._container_name:
            subprocess.run(
                ["docker", "rm", "-f", self._container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            _ACTIVE_CONTAINERS.discard(self._container_name)
            self._container_name = None
        if remove_work_dir and self.work_dir is not None and self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
            self.work_dir = None

    def __enter__(self) -> "SemEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Deterministic context estimation & compaction
# ---------------------------------------------------------------------------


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

    head = messages[:2]  # system + initial task prompt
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
    """Prune older image payloads in batches (not every turn) to preserve KV prompt caching."""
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


# ---------------------------------------------------------------------------
# High-concurrency OpenAI-compatible rollout runner
# ---------------------------------------------------------------------------


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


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
    """Replace raw base64 JPEGs with sha256 digests so exported sample trajectories stay light and clean."""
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
    max_retries: int = 8,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "sem_env",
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
                        raise _NonRetryableAPIError(f"OpenRouter API error: {data['error']}")
                    raise RuntimeError(f"OpenRouter API error: {data['error']}")
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict) and choices[0].get("error"):
                    raise RuntimeError(f"OpenRouter choice error: {choices[0]['error']}")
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
    raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts: {last_err}")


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
) -> dict[str, Any]:
    """Run one full multi-turn multimodal episode against an OpenAI-compatible endpoint."""
    t0 = time.monotonic()
    tool_wall_s = 0.0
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
    messages: list[dict[str, Any]] = []
    full_history: list[dict[str, Any]] = []
    warned_five = False
    nudges_used = 0
    safe_stem = f"{_safe_slug(model)}__{style}__{task.replace('/', '__')}__s{seed}__r{rollout_idx}"

    try:
        init = await asyncio.to_thread(env.reset)
        messages = init["messages"]
        full_history = list(messages)
        tools = init["tools"]
        turn_cap = int(init["turn_cap"])

        # Allow extra LLM calls only for nudges; tool calls remain bounded by turn_cap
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

            resp = await _chat_completion_with_retry(client, api_key, payload, base_url=base_url)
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

            if not norm_calls:
                has_outputs = bool(env.work_dir and (env.work_dir / "outputs").is_dir() and any((env.work_dir / "outputs").iterdir()))
                if (finish_reason == "length" or not has_outputs) and nudges_used < 2 and env.turns < turn_cap:
                    nudges_used += 1
                    nudge = {
                        "role": "user",
                        "content": (
                            "Continue using the tools to finish the task. "
                            "Write and verify all required deliverables under /work/outputs/ before stopping."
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
                if step_res["done"]:
                    hit_done = True
                    break

            extra_parts: list[dict[str, Any]] = []
            for p_label, img_b in attached_images:
                b64 = base64.b64encode(img_b).decode("ascii")
                extra_parts.append({"type": "text", "text": f"[Image from read({p_label})]"})
                extra_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

            rem = turn_cap - env.turns
            if not warned_five and 0 < rem <= 5:
                warned_five = True
                extra_parts.append({
                    "type": "text",
                    "text": f"[Budget notice: {rem} tool calls remaining. Finalize and verify /work/outputs/ now.]",
                })

            if extra_parts:
                follow = {"role": "user", "content": extra_parts if attached_images else extra_parts[0]["text"]}
                messages.append(follow)
                full_history.append(follow)

            if hit_done:
                truncated = True
                break
        else:
            truncated = True

        # Preserve agent outputs before closing so offline re-grading never requires paid re-runs
        if trajectories_dir is not None:
            await asyncio.to_thread(env.snapshot_outputs, trajectories_dir / f"{safe_stem}__outputs")

        # Separate grading try/except so malformed agent answers score 0.0 instead of triggering runner retries
        try:
            grade_res = await asyncio.to_thread(env.grade)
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
        if trajectories_dir is not None and env.work_dir is not None:
            try:
                await asyncio.to_thread(env.snapshot_outputs, trajectories_dir / f"{safe_stem}__outputs")
            except Exception:
                pass
        if env.work_dir is not None and (env.work_dir / "outputs").is_dir() and any((env.work_dir / "outputs").iterdir()):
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
        "family": TASK_SPECS[task].family,
        "tier": TASK_SPECS[task].tier,
        "capability_tier": TASK_SPECS[task].capability_tier,
        "use_real": bool(use_real),
        "seed": seed,
        "style": style,
        "rollout_idx": rollout_idx,
        "model": model,
        "provider": actual_provider,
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
) -> list[dict[str, Any]]:
    """Run a resumable concurrent rollout sweep and stream each completed episode to out_jsonl."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, str, str, int, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    k = (str(rec.get("model", "")), str(rec.get("style", "A")), str(rec["task"]), int(rec["seed"]), int(rec["rollout_idx"]))
                    done_keys.add(k)
                    existing_records.append(rec)
            except Exception:
                pass

    jobs: list[tuple[str, int, int]] = []
    for slug in tasks:
        t_idx = ALL_TASK_SLUGS.index(slug)
        for s_idx in range(seeds_per_task):
            seed = base_seed + t_idx * 100 + s_idx
            for r_idx in range(rollouts_per_instance):
                key = (model, style, slug, seed, r_idx)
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
                rec = await run_openrouter_episode(
                    client,
                    api_key,
                    task=slug,
                    seed=seed,
                    rollout_idx=r_idx,
                    model=model,
                    provider=provider,
                    style=style,
                    sandbox_mode=sandbox_mode,
                    docker_image=docker_image,
                    cpuset_cpus=cpuset_cpus,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    compaction_ceiling=compaction_ceiling,
                    max_turns_override=max_turns_override,
                    use_real=use_real,
                    real_split=real_split,
                    base_url=base_url,
                    trajectories_dir=trajectories_dir,
                    work_parent=work_parent,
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

        await asyncio.gather(*(_worker(s, sd, r) for s, sd, r in jobs), return_exceptions=True)

    return existing_records + new_records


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
