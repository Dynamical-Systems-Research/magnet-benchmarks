"""Read and write regular files strictly beneath a folder, never through a symlink."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def open_beneath(root: Path, rel: str, flags: int, *, create_dirs: bool = False) -> int:
    """Open a regular file strictly beneath root using dir_fd + O_NOFOLLOW."""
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


def safe_read_beneath(root: Path, rel: str, *, max_bytes: int = 2_000_000) -> bytes:
    """Read a regular file strictly beneath root without following symlinks."""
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


def safe_write_beneath(
    root: Path, rel: str, data: bytes | str, *, create_dirs: bool = True
) -> None:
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
