"""Isolated four-tool sandbox (bash, read, write, edit) and hardened fresh-container execution grader.

Supports Docker isolation (--network none) and local subprocess mode for CPU unit tests.
Never follows agent-created symlinks when reading outputs or snapshotting trajectories.
"""

from __future__ import annotations

import atexit
import io
import json
import os
import shutil
import site
import stat
import subprocess
import sys
import tempfile
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

from PIL import Image


class SandboxMode(str, Enum):
    """Explicit execution isolation mode; prevents typos from silently falling back to host execution."""

    DOCKER = "docker"
    LOCAL = "local"


def parse_sandbox_mode(raw: SandboxMode | str) -> SandboxMode:
    """Parse a sandbox mode string once at the boundary, rejecting any unknown value."""
    if isinstance(raw, SandboxMode):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == SandboxMode.DOCKER.value:
            return SandboxMode.DOCKER
        if norm == SandboxMode.LOCAL.value:
            return SandboxMode.LOCAL
    raise ValueError(f"Unsupported sandbox_mode: {raw!r} (expected 'docker' or 'local').")

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
BINARY_EXTS = frozenset({".npz", ".npy", ".gz", ".zip", ".tar", ".bin", ".pdf"})
MAX_IMG_W = 1024
MAX_IMG_H = 684
MAX_BASH_CHARS = 24000
MAX_READ_CHARS = 32000

_SENSITIVE_ENV_PREFIXES = ("OPENROUTER_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "GOOGLE_", "HF_", "GH_", "GITHUB_", "AWS_")
_SENSITIVE_ENV_EXACT = frozenset({"API_KEY", "TOKEN", "SECRET"})

_ACTIVE_CONTAINERS: set[str] = set()


class InfraGradingError(RuntimeError):
    """Infrastructure or Docker failure during grading (triggers retry, never records 0.0 reward)."""


def _cleanup_containers() -> None:
    for cid in list(_ACTIVE_CONTAINERS):
        subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        _ACTIVE_CONTAINERS.discard(cid)


atexit.register(_cleanup_containers)


def _sanitized_local_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if ku.startswith(_SENSITIVE_ENV_PREFIXES) or ku in _SENSITIVE_ENV_EXACT or ku.endswith(("_API_KEY", "_SECRET", "_TOKEN")):
            continue
        clean[k] = v
    if extra:
        clean.update(extra)
    if "PYTHONUSERBASE" not in clean:
        try:
            ub = site.getuserbase()
            if ub:
                clean["PYTHONUSERBASE"] = ub
        except Exception:
            pass
    return clean


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside /work with Python scientific libraries available.",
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


def _encode_image_bytes(raw_img: bytes, name: str) -> tuple[str, list[bytes]]:
    """Decode raw image bytes into a bounded JPEG preview or return aspect-ratio guidance."""
    with Image.open(io.BytesIO(raw_img)) as im:
        orig_w, orig_h = im.size
        mode = im.mode
        aspect = max(orig_w, orig_h) / max(1.0, float(min(orig_w, orig_h)))
        rgb = im.convert("RGB")
        if orig_w > MAX_IMG_W or orig_h > MAX_IMG_H:
            rgb.thumbnail((MAX_IMG_W, MAX_IMG_H), Image.Resampling.LANCZOS)
        shown_w, shown_h = rgb.size
        if aspect > 16.0 or min(shown_w, shown_h) < 24:
            msg = (
                f"Image {name} ({orig_w}x{orig_h}, mode={mode}) has an extreme aspect ratio "
                f"(preview would shrink to {shown_w}x{shown_h}). Save tiled or cropped plates near <= 1024x684 before calling read."
            )
            return msg, []
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        jpeg_bytes = buf.getvalue()
    info = f"Image {name} ({orig_w}x{orig_h}, mode={mode}, preview={shown_w}x{shown_h} JPEG)."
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


# ---------------------------------------------------------------------------
# Symlink-safe host-side output inspection & snapshot helpers
# ---------------------------------------------------------------------------


def open_beneath(root: Path, rel: str, flags: int, *, create_dirs: bool = False) -> int:
    """Open a regular file strictly beneath root using dir_fd + O_NOFOLLOW (race-free, FIFO-safe)."""
    rel_p = Path(rel)
    if rel_p.is_absolute() or not rel_p.parts:
        raise OSError(f"Invalid relative path: {rel!r}")
    parts = [p for p in rel_p.parts if p != "."]
    if not parts or any(p in ("", "..") for p in parts):
        raise OSError(f"Path escape refused: {rel!r}")
    *dirs, name = parts

    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    dfd = os.open(str(root), dir_flags)
    try:
        for d in dirs:
            try:
                nxt = os.open(d, dir_flags, dir_fd=dfd)
            except FileNotFoundError:
                if not create_dirs:
                    raise
                os.mkdir(d, 0o755, dir_fd=dfd)
                nxt = os.open(d, dir_flags, dir_fd=dfd)
            os.close(dfd)
            dfd = nxt
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=dfd)
    finally:
        os.close(dfd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("Target is not a regular file")
    except Exception:
        os.close(fd)
        raise
    return fd


def safe_read_beneath(root: Path, rel: str, *, max_bytes: int = 16_000_000) -> bytes:
    """Read a regular file strictly beneath root without following symlinks or blocking on FIFOs."""
    fd = open_beneath(root, rel, os.O_RDONLY, create_dirs=False)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise OSError(f"File exceeds max_bytes ({st.st_size} > {max_bytes})")
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fd = -1
            while True:
                buf = fh.read(min(65536, max_bytes - total + 1))
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    raise OSError(f"File exceeds max_bytes ({max_bytes})")
                chunks.append(buf)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def safe_write_beneath(root: Path, rel: str, data: bytes | str, *, create_dirs: bool = True) -> None:
    """Write a regular file strictly beneath root without ever following symlinks."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    fd = open_beneath(root, rel, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, create_dirs=create_dirs)
    try:
        with os.fdopen(fd, "wb", closefd=True) as fh:
            fd = -1
            fh.write(raw)
    finally:
        if fd >= 0:
            os.close(fd)


def is_regular_beneath(root: Path, rel: str) -> bool:
    """Return True iff rel names an existing readable regular file strictly beneath root (O_NOFOLLOW)."""
    try:
        fd = open_beneath(Path(root), rel, os.O_RDONLY, create_dirs=False)
    except OSError:
        return False
    os.close(fd)
    return True


def safe_read_output_bytes(outputs_dir: Path, rel_path: str, *, max_bytes: int = 16_000_000) -> bytes | None:
    try:
        return safe_read_beneath(Path(outputs_dir), rel_path, max_bytes=max_bytes)
    except (OSError, ValueError):
        return None


def safe_read_output_text(outputs_dir: Path, rel_path: str, *, max_bytes: int = 8_000_000) -> str | None:
    raw = safe_read_output_bytes(outputs_dir, rel_path, max_bytes=max_bytes)
    if raw is None:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def safe_read_output_json(outputs_dir: Path, rel_path: str = "answer.json", *, max_bytes: int = 8_000_000) -> Any:
    txt = safe_read_output_text(outputs_dir, rel_path, max_bytes=max_bytes)
    if txt is None:
        return None
    try:
        return json.loads(txt)
    except (ValueError, TypeError):
        return None


def safe_copy_regular_tree(
    src_dir: Path,
    dst_dir: Path,
    *,
    max_file_bytes: int = 32_000_000,
    max_total_bytes: int = 128_000_000,
    max_files: int = 512,
    skip_underscore_top: bool = False,
) -> dict[str, Any]:
    """Copy regular files from src_dir to dst_dir without ever dereferencing symlinks."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    stats = {"copied_files": 0, "skipped_symlinks": 0, "skipped_oversize": 0, "total_bytes": 0}
    try:
        if src.is_symlink() or not src.is_dir():
            if src.is_symlink():
                stats["skipped_symlinks"] += 1
            return stats
        src_root = src.resolve()
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)
    except OSError:
        return stats

    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        dp = Path(dirpath)
        at_top = dp.resolve() == src_root
        # Prune symlinked directories in-place so walk never enters them
        kept_dirs: list[str] = []
        for dn in sorted(dirnames):
            if skip_underscore_top and at_top and dn.startswith("_"):
                continue
            cand = dp / dn
            if cand.is_symlink():
                stats["skipped_symlinks"] += 1
            else:
                kept_dirs.append(dn)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if skip_underscore_top and at_top and fn.startswith("_"):
                continue
            fp = dp / fn
            if fp.is_symlink():
                stats["skipped_symlinks"] += 1
                continue
            try:
                st = fp.lstat()
            except OSError:
                continue
            if not os.path.isfile(fp):
                continue
            try:
                rel = fp.resolve().relative_to(src_root)
            except (OSError, ValueError):
                stats["skipped_symlinks"] += 1
                continue
            if st.st_size > max_file_bytes or stats["total_bytes"] + st.st_size > max_total_bytes or stats["copied_files"] >= max_files:
                stats["skipped_oversize"] += 1
                continue
            try:
                out_fp = dst / rel
                out_fp.parent.mkdir(parents=True, exist_ok=True)
                raw = safe_read_beneath(src_root, str(rel), max_bytes=max_file_bytes)
                out_fp.write_bytes(raw)
                stats["copied_files"] += 1
                stats["total_bytes"] += len(raw)
            except OSError:
                continue
    return stats


# ---------------------------------------------------------------------------
# Hardened fresh-container execution grader for agent-submitted Python code
# ---------------------------------------------------------------------------


def run_in_fresh_container(
    submission_dir: Path,
    harness_script: str,
    hidden_inputs: dict[str, bytes],
    *,
    sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
    docker_image: str = "sem-env:latest",
    container_prefix: str = "grade-exec-",
    cpuset_cpus: str | None = None,
    memory_limit: str = "2g",
    pids_limit: int = 64,
    tmpfs_exec: bool = False,
    timeout_s: int = 30,
    work_parent: Path | None = None,
) -> dict[str, Any]:
    """Execute untrusted agent submission files inside a fresh hardened container.

    Copies only size-capped regular files from submission_dir (never symlinks), mounts
    submission and hidden inputs read-only, keeps ground-truth labels on the host, and
    returns parsed /grade_out/result.json. Raises InfraGradingError on Docker/infra errors.
    """
    mode = parse_sandbox_mode(sandbox_mode)
    parent_arg = str(work_parent) if work_parent else None
    if work_parent:
        work_parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="grade_exec_", dir=parent_arg))
    cname: str | None = None
    try:
        sub_copy = tmp_root / "submission"
        hid_dir = tmp_root / "hidden_in"
        out_dir = tmp_root / "grade_out"
        hid_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        sub_copy.mkdir(parents=True, exist_ok=True)
        if submission_dir.is_symlink():
            return {"ok": False, "reason": "symlink_submission", "result": None, "stderr": ""}
        if submission_dir.is_file():
            st = submission_dir.lstat()
            if st.st_size > 4_000_000:
                return {"ok": False, "reason": "oversize_submission", "result": None, "stderr": ""}
            shutil.copyfile(submission_dir, sub_copy / submission_dir.name)
            copy_stats = {"copied_files": 1}
        else:
            copy_stats = safe_copy_regular_tree(
                submission_dir,
                sub_copy,
                max_file_bytes=4_000_000,
                max_total_bytes=16_000_000,
                max_files=128,
            )
        if copy_stats["copied_files"] == 0:
            return {"ok": False, "reason": "empty_submission", "result": None, "stderr": ""}

        start_marker = f"__GRADE_START_{uuid.uuid4().hex}__"
        wrapped_harness = f"print({start_marker!r}, flush=True)\n" + harness_script
        (hid_dir / "_harness.py").write_text(wrapped_harness, encoding="utf-8")
        for rel_name, payload in hidden_inputs.items():
            dest = hid_dir / rel_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)

        if mode is SandboxMode.DOCKER:
            cname = f"{container_prefix}{uuid.uuid4().hex[:12]}"
            uid, gid = os.getuid(), os.getgid()
            tmpfs_spec = "/tmp:rw,exec,nosuid,size=512m" if tmpfs_exec else "/tmp:rw,nosuid,size=256m"
            cmd = [
                "docker", "run", "--rm", "--init",
                "--name", cname,
                "--network", "none",
                "--read-only",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--memory", memory_limit,
                "--pids-limit", str(int(pids_limit)),
                "--user", f"{uid}:{gid}",
                "-e", "MPLCONFIGDIR=/tmp/mpl",
                "-e", "XDG_CACHE_HOME=/tmp/.cache",
                "-e", "OMP_NUM_THREADS=1",
                "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "HOME=/tmp",
                "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "GRADE_SUBMISSION_DIR=/submission",
                "-e", "GRADE_HIDDEN_DIR=/hidden_in",
                "-e", "GRADE_OUT_DIR=/grade_out",
                "--tmpfs", tmpfs_spec,
                "-v", f"{sub_copy.resolve()}:/submission:ro",
                "-v", f"{hid_dir.resolve()}:/hidden_in:ro",
                "-v", f"{out_dir.resolve()}:/grade_out:rw",
            ]
            if cpuset_cpus:
                cmd.extend(["--cpuset-cpus", cpuset_cpus])
            cmd.extend([docker_image, "timeout", "-k", "5", str(int(timeout_s)), "python3", "/hidden_in/_harness.py"])
            _ACTIVE_CONTAINERS.add(cname)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=int(timeout_s) + 20, check=False)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                return {"ok": False, "reason": "timeout", "result": None, "stderr": "outer timeout"}
            except OSError as exc:
                raise InfraGradingError(f"Docker invocation failed: {exc}") from exc
            finally:
                _ACTIVE_CONTAINERS.discard(cname)

            # Only treat rc in (125,126,127) as Docker infra error if our pre-import start_marker NEVER ran.
            started = start_marker in (proc.stdout or "")
            stderr_low = (proc.stderr or "").lower()
            if (
                not started
                and proc.returncode in (125, 126, 127)
                and ("docker:" in stderr_low or "unable to find image" in stderr_low or "cannot connect to the docker daemon" in stderr_low)
            ):
                raise InfraGradingError(f"Docker grading infrastructure error (rc={proc.returncode}): {proc.stderr[:400]}")
        else:
            env = _sanitized_local_env({
                "MPLCONFIGDIR": str(tmp_root / "mpl"),
                "HOME": str(tmp_root),
                "PYTHONDONTWRITEBYTECODE": "1",
                "GRADE_SUBMISSION_DIR": str(sub_copy.resolve()),
                "GRADE_HIDDEN_DIR": str(hid_dir.resolve()),
                "GRADE_OUT_DIR": str(out_dir.resolve()),
            })
            cmd = ["timeout", "-k", "5", str(int(timeout_s)), sys.executable, str((hid_dir / "_harness.py").resolve())]
            try:
                proc = subprocess.run(cmd, cwd=str(out_dir), env=env, capture_output=True, text=True, timeout=int(timeout_s) + 12, check=False)
            except subprocess.TimeoutExpired:
                return {"ok": False, "reason": "timeout", "result": None, "stderr": "local timeout"}

        if proc.returncode == 124:
            return {"ok": False, "reason": "timeout", "result": None, "stderr": (proc.stderr or "")[:600]}

        parsed = safe_read_output_json(out_dir, "result.json", max_bytes=8_000_000)
        if proc.returncode != 0 or not isinstance(parsed, dict):
            return {
                "ok": False,
                "reason": "script_error" if proc.returncode != 0 else "invalid_harness_output",
                "result": parsed if isinstance(parsed, dict) else None,
                "stderr": (proc.stderr or proc.stdout or "")[:800],
            }
        return {"ok": True, "reason": "ok", "result": parsed, "stderr": (proc.stderr or "")[:400]}
    finally:
        if cname:
            subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            _ACTIVE_CONTAINERS.discard(cname)
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Generic isolated four-tool environment base class
# ---------------------------------------------------------------------------


class BaseFourToolEnv:
    """Reusable single-episode isolated environment over /work with 4 tools."""

    CONTAINER_PREFIX: str = "rollout-env-"
    DEFAULT_DOCKER_IMAGE: str = "sem-env:latest"
    WORK_PREFIX: str = "env_work_"
    SYSTEM_PROMPT: str = (
        "You are a scientific investigator working inside /work. "
        "Read /work/GUIDE.md first to follow the exact rules and output contracts. "
        "You have four tools (bash, read, write, edit). "
        "Write all required deliverables inside /work/outputs/ and verify them before ending your run. "
        "When all required outputs are written and verified, respond with a brief final summary and stop calling tools."
    )

    def __init__(
        self,
        task: str,
        seed: int,
        *,
        task_specs: dict[str, Any],
        style: str = "A",
        sandbox_mode: SandboxMode | str = SandboxMode.DOCKER,
        docker_image: str | None = None,
        cpuset_cpus: str | None = None,
        memory_limit: str = "4g",
        max_turns_override: int | None = None,
        work_parent: Path | None = None,
    ) -> None:
        if task not in task_specs:
            raise ValueError(f"Unknown task slug: {task}")
        self.task = task
        self.spec = task_specs[task]
        self.turn_cap = int(max_turns_override) if max_turns_override else int(self.spec.turn_cap)
        self.seed = int(seed)
        self.style = style
        self.sandbox_mode: SandboxMode = parse_sandbox_mode(sandbox_mode)
        self.docker_image = docker_image or self.DEFAULT_DOCKER_IMAGE
        self.cpuset_cpus = cpuset_cpus
        self.memory_limit = memory_limit
        self.work_parent = Path(work_parent) if work_parent else None

        self.work_dir: Path | None = None
        self._truth: dict[str, Any] | None = None
        self._container_name: str | None = None
        self.prompt: str = ""
        self.turns: int = 0
        self.images_seen: int = 0
        self.compactions: int = 0

    def _build_instance(self, work_dir: Path) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def _grade_instance(self, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _after_step(self, tool_name: str, args: dict[str, Any]) -> str:
        """Optional host-side hook executed after each tool call (e.g., host-side lab interface)."""
        return ""

    def required_output_files(self) -> list[str]:
        """Optional primary deliverable filenames under /work/outputs/ checked before stopping."""
        return []

    def has_required_outputs(self) -> bool:
        if self.work_dir is None:
            return False
        out_dir = self.work_dir / "outputs"
        try:
            if out_dir.is_symlink() or not out_dir.is_dir():
                return False
            req = self.required_output_files()
            if not req:
                return any(out_dir.iterdir())
            return all(is_regular_beneath(out_dir, rel) for rel in req)
        except OSError:
            return False

    def missing_required_outputs(self) -> list[str]:
        if self.work_dir is None:
            return list(self.required_output_files())
        out_dir = self.work_dir / "outputs"
        req = self.required_output_files()
        try:
            if not req:
                return [] if (out_dir.is_dir() and any(out_dir.iterdir())) else ["required outputs under /work/outputs/"]
            return [rel for rel in req if not is_regular_beneath(out_dir, rel)]
        except OSError:
            return list(req) if req else ["required outputs under /work/outputs/"]

    def reset(self) -> dict[str, Any]:
        self.close()
        if self.work_parent is not None:
            self.work_parent.mkdir(parents=True, exist_ok=True)
            self.work_dir = Path(tempfile.mkdtemp(prefix=self.WORK_PREFIX, dir=str(self.work_parent)))
        else:
            self.work_dir = Path(tempfile.mkdtemp(prefix=self.WORK_PREFIX))

        self.prompt, self._truth = self._build_instance(self.work_dir)
        self.turns = 0
        self.images_seen = 0
        self.compactions = 0

        if self.sandbox_mode is SandboxMode.DOCKER:
            self._start_container()

        inputs_list = sorted(
            str(p.relative_to(self.work_dir))
            for p in (self.work_dir / "inputs").rglob("*")
            if p.is_file()
        )
        # Never reveal internal task slug
        user_msg = (
            f"Working directory: /work\n"
            f"Tool-call budget: {self.turn_cap} calls\n"
            f"Available files under /work/inputs/: {', '.join(inputs_list)}\n\n"
            f"{self.prompt}"
        )
        return {
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "tools": TOOL_SCHEMAS,
            "turn_cap": self.turn_cap,
        }

    def _readonly_mounts(self, work: Path):
        """Additional public inputs or protected response directories for a task."""
        return ()

    def _start_container(self) -> None:
        assert self.work_dir is not None
        cname = f"{self.CONTAINER_PREFIX}{uuid.uuid4().hex[:12]}"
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
            "-e", "XDG_CACHE_HOME=/tmp/.cache",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "HOME=/tmp",
            "-v", f"{self.work_dir.resolve()}:/work",
            "-w", "/work",
        ]
        inputs_dir = self.work_dir / "inputs"
        if inputs_dir.is_dir() and not inputs_dir.is_symlink():
            cmd.extend(["-v", f"{inputs_dir.resolve()}:/work/inputs:ro"])
        for source, target in self._readonly_mounts(self.work_dir):
            cmd.extend(["-v", f"{source.resolve()}:{target}:ro"])
        if self.cpuset_cpus:
            cmd.extend(["--cpuset-cpus", self.cpuset_cpus])
        cmd.extend([self.docker_image, "sleep", "infinity"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start Docker container {cname}: {res.stderr.strip()}")
        self._container_name = cname
        _ACTIVE_CONTAINERS.add(cname)

    def _parse_work_rel(self, raw_path: str) -> str:
        """Parse a tool path once into a validated relative path strictly contained within /work."""
        assert self.work_dir is not None
        p = raw_path.strip()
        if p in ("/work", "."):
            return "."
        if p.startswith("/work/"):
            p = p[len("/work/"):]
        elif p.startswith("/"):
            raise ValueError(f"Access outside /work is not allowed: {raw_path}")
        parts = [seg for seg in Path(p).parts if seg != "."]
        if any(seg == ".." for seg in parts):
            raise ValueError(f"Path escapes /work sandbox: {raw_path}")
        root = self.work_dir.resolve()
        target = (root / p).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes /work sandbox: {raw_path}") from exc
        return "/".join(parts) if parts else "."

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
            imgs: list[bytes] = []
            if name == "bash":
                text = self._tool_bash(str(args.get("command") or ""), _safe_int(args.get("timeout_s"), 60))
            elif name == "read":
                text, imgs = self._tool_read(
                    str(args.get("path") or ""),
                    _safe_int(args.get("offset"), 1),
                    _safe_int(args.get("limit"), 200),
                )
                self.images_seen += len(imgs)
            elif name == "write":
                text = self._tool_write(str(args.get("path") or ""), str(args.get("content") or ""))
            elif name == "edit":
                text = self._tool_edit(
                    str(args.get("path") or ""),
                    str(args.get("old_text") or ""),
                    str(args.get("new_text") or ""),
                )
            else:
                return {"text": f"Unknown tool: {name}", "images": [], "done": self.turns >= self.turn_cap}

            hook_note = self._after_step(name, args)
            if hook_note:
                text = f"{text}\n{hook_note}" if text else hook_note
            return {"text": text, "images": imgs, "done": self.turns >= self.turn_cap}
        except Exception as exc:
            return {"text": f"Tool error ({name}): {exc}", "images": [], "done": self.turns >= self.turn_cap}

    def _tool_bash(self, command: str, timeout_s: int) -> str:
        assert self.work_dir is not None
        timeout = max(5, min(180, int(timeout_s)))
        if self.sandbox_mode is SandboxMode.DOCKER:
            if not self._container_name:
                raise RuntimeError("Docker container is not running.")
            cmd = [
                "docker", "exec", "-w", "/work", self._container_name,
                "timeout", "-k", "5", str(timeout), "bash", "-lc", command,
            ]
            env = None
            cwd = None
        else:
            cmd = ["timeout", "-k", "5", str(timeout), "bash", "-lc", command]
            env = _sanitized_local_env({"MPLCONFIGDIR": str(self.work_dir / ".mpl")})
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
        assert self.work_dir is not None
        rel = self._parse_work_rel(raw_path)
        target = self.work_dir if rel == "." else self.work_dir / rel
        if not target.exists():
            return f"File not found: {raw_path}", []
        if target.is_dir():
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return f"Directory {raw_path}:\n" + "\n".join(entries), []
        suf = target.suffix.lower()
        if suf in IMAGE_EXTS:
            raw_img = safe_read_beneath(self.work_dir, rel, max_bytes=32_000_000)
            return _encode_image_bytes(raw_img, target.name)
        if suf in BINARY_EXTS:
            st = target.lstat()
            return f"Binary file {raw_path} ({st.st_size} bytes). Inspect it via Python in bash (e.g. numpy.load).", []
        raw_bytes = safe_read_beneath(self.work_dir, rel, max_bytes=8_000_000)
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, offset) - 1
        end = start + max(1, min(800, limit))
        chunk = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines[start:end], start=start))
        header = f"File {raw_path} (lines {start + 1}-{min(len(lines), end)} of {len(lines)}):\n"
        return _truncate_text(header + chunk, MAX_READ_CHARS), []

    def _tool_write(self, raw_path: str, content: str) -> str:
        assert self.work_dir is not None
        rel = self._parse_work_rel(raw_path)
        safe_write_beneath(self.work_dir, rel, content, create_dirs=True)
        return f"Wrote {len(content)} chars to {raw_path}."

    def _tool_edit(self, raw_path: str, old_text: str, new_text: str) -> str:
        assert self.work_dir is not None
        rel = self._parse_work_rel(raw_path)
        try:
            content = safe_read_beneath(self.work_dir, rel, max_bytes=8_000_000).decode("utf-8")
        except FileNotFoundError:
            return f"File not found: {raw_path}"
        count = content.count(old_text)
        if count == 0:
            return f"old_text not found in {raw_path}."
        if count > 1:
            return f"old_text matched {count} times in {raw_path}; supply a unique snippet."
        safe_write_beneath(self.work_dir, rel, content.replace(old_text, new_text, 1), create_dirs=False)
        return f"Updated {raw_path}."

    def stop_container(self) -> None:
        """Stop and remove the agent container before snapshotting/grading (freezes /work/outputs)."""
        if self._container_name:
            cname = self._container_name
            res = subprocess.run(
                ["docker", "rm", "-f", cname],
                capture_output=True,
                text=True,
                check=False,
            )
            _ACTIVE_CONTAINERS.discard(cname)
            self._container_name = None
            if res.returncode != 0 and "No such container" not in (res.stderr or ""):
                chk = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Running}}", cname],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if chk.returncode == 0 and chk.stdout.strip().lower() == "true":
                    raise InfraGradingError(f"Failed to stop agent container {cname}: {res.stderr.strip()[:200]}")

    def grade(self) -> dict[str, Any]:
        """Grade /work/outputs against host-side truth (never exposed inside /work)."""
        assert self.work_dir is not None and self._truth is not None
        out_dir = self.work_dir / "outputs"
        try:
            if out_dir.is_symlink():
                return {"score": 0.0, "passed": False, "hard_fails": ["symlink_outputs"], "parts": {}, "tags": ["symlink_outputs"]}
        except OSError:
            return {"score": 0.0, "passed": False, "hard_fails": ["unreadable_outputs"], "parts": {}, "tags": ["unreadable_outputs"]}
        return self._grade_instance(out_dir, self._truth)

    def snapshot_outputs(self, dest_dir: Path) -> None:
        """Copy regular files from /work/outputs to dest_dir safely without following symlinks."""
        if self.work_dir is None:
            return
        src = self.work_dir / "outputs"
        try:
            if src.is_symlink() or not src.is_dir() or not any(src.iterdir()):
                return
            safe_copy_regular_tree(src, dest_dir, skip_underscore_top=True)
        except OSError:
            return

    def close(self, *, remove_work_dir: bool = True) -> None:
        self.stop_container()
        if remove_work_dir and self.work_dir is not None and self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
            self.work_dir = None

    def __enter__(self) -> "BaseFourToolEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
