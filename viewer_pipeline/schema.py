"""Schema 1.0.0. Counts are scalar elements, offsets and lengths are bytes."""

import gzip
import json
import math
from pathlib import Path
import re

import numpy as np

from .firewall import HYGIENE_PATTERNS

VERSION = "1.0.0"
TYPES = {"float32": "<f4", "uint32": "<u4", "int16": "<i2"}
FIELD_NAMES = ("temp_C", "H_rev_axial_kAm", "H_perp_kAm", "Pc", "Hk90_kAm", "margin_kAm", "f_sw")
MAGNET_MESHES = ("magnet_exterior", "magnet_cutaway")


def _compact_numbers(value):
    if isinstance(value, dict):
        return {k: _compact_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compact_numbers(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.9g}")
    return value


def format_manifest(manifest):
    """Serialize public metadata with nine significant digits and validate the release text."""
    payload = json.dumps(
        _compact_numbers(dict(manifest, schema_version=VERSION)), indent=2, ensure_ascii=False, allow_nan=False
    )
    for label, pattern in HYGIENE_PATTERNS:
        if re.search(pattern, payload):
            raise ValueError(f"Manifest matched {label}")
    return payload + "\n"


class BinaryBuffer:
    def __init__(self):
        self.data = bytearray()

    def add(self, values, dtype="float32"):
        source = np.asarray(values)
        if dtype not in TYPES or not source.size or not np.isfinite(source).all():
            raise ValueError("Invalid array for binary view")
        if dtype != "float32":
            bounds = np.iinfo(TYPES[dtype])
            if (
                np.any(source < bounds.min)
                or np.any(source > bounds.max)
                or np.any(source != np.floor(source))
            ):
                raise ValueError("Invalid integer view")
        array = np.ascontiguousarray(source, dtype=TYPES[dtype])
        if not np.isfinite(array).all():
            raise ValueError("Float overflow in binary view")
        self.data.extend(bytes(-len(self.data) % 4))
        offset = len(self.data)
        self.data.extend(array.tobytes())
        return dict(
            byte_offset=offset,
            byte_length=array.nbytes,
            count=array.size,
            dtype=dtype,
            shape=list(array.shape),
        )

    def merge(self, fragment, metadata):
        """Append a separately packed buffer and return metadata with absolute view offsets."""
        padding = -len(self.data) % 4
        base = len(self.data) + padding

        def relocate(value):
            if isinstance(value, dict):
                if "byte_offset" in value:
                    read_view(fragment.data, value)
                    return dict(value, byte_offset=base + value["byte_offset"])
                return {key: relocate(child) for key, child in value.items()}
            if isinstance(value, (list, tuple)):
                return [relocate(child) for child in value]
            return value

        rebased = relocate(metadata)
        self.data.extend(bytes(padding))
        self.data.extend(fragment.data)
        return rebased

    append_fragment = merge

    def write(self, directory, manifest):
        directory = Path(directory)
        payload = format_manifest(manifest)
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "bundle.bin").write_bytes(self.data)
        (directory / "manifest.json").write_text(payload, encoding="utf-8")


def read_view(data, view):
    dtype = np.dtype(TYPES[view["dtype"]])
    offset, size, count = (view[k] for k in ("byte_offset", "byte_length", "count"))
    if (
        offset < 0
        or offset % 4
        or count <= 0
        or size != count * dtype.itemsize
        or offset + size > len(data)
        or math.prod(view["shape"]) != count
    ):
        raise ValueError("Invalid binary view bounds")
    return np.frombuffer(data, dtype=dtype, offset=offset, count=count).reshape(view["shape"])


def check_size(data):
    raw, compressed = len(data), len(gzip.compress(data, mtime=0))
    if raw >= 5_000_000 or compressed >= 2_200_000:
        raise ValueError(f"Bundle exceeds size budget ({raw} raw, {compressed} gzipped)")
    return {"raw": raw, "gzip": compressed}
