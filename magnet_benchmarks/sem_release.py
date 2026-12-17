"""Fetch and verify the companion SEM microscopy release (standard library only).

The image files behind ``data/images.csv`` are distributed as tar archives attached to a GitHub
Release of this repository and mirrored to a Hugging Face dataset. ``releases/sem/manifest.json``
lists every archive with its size, SHA-256 and download URLs, and every image with its archive
member, digests, availability and permitted uses. This module checks an archive against that
manifest and against ``data/images.csv`` before anything is extracted.

    python -m magnet_benchmarks.sem_release fetch --dest DIR [--tiff] [--source github|huggingface]
    python -m magnet_benchmarks.sem_release verify ARCHIVE [--manifest PATH]
    python -m magnet_benchmarks.sem_release extract ARCHIVE --dest DIR

``fetch`` refuses to download while the manifest's ``release_status`` is not ``released``.
``--allow-staged DIR`` reads the archives from a local directory of staged assets instead, so the
whole path can be exercised offline before publication; it also lets items whose permitted use is
still ``"pending"`` through. An item whose relevant use is ``false`` is always refused.

In a manifest whose archives are not built yet, an archive ``sha256`` of ``""`` with ``bytes`` and
``members`` of ``0`` means pending. Pending archives cannot be fetched or verified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "releases" / "sem" / "manifest.json"
DEFAULT_IMAGES_CSV = REPO_ROOT / "data" / "images.csv"

SCHEMA_VERSION = 1
DATASET = "magnet-benchmarks-sem"
SOURCE_TABLE_PATH = "data/images.csv"
AVAILABILITY = ("staged", "held", "released", "excluded")
PACKAGED = ("staged", "released")  # states whose files belong in an archive
COLLECTIONS = ("campaign", "historical")
MODALITIES = ("sem", "optical")
TRANSFORMATIONS = ("original", "metadata_sanitized")
USES = ("web_display", "original_download", "dataset_redistribution", "native_tiff_redistribution")
PENDING = "pending"
SOURCES = ("github", "huggingface")
CHUNK_BYTES = 1 << 20
USER_AGENT = "magnet-benchmarks-sem-release"

TOP_KEYS = frozenset({
    "schema_version", "dataset", "version", "release_status", "source_table", "license",
    "hf_repo", "github_repo", "archives", "images",
})
ARCHIVE_KEYS = frozenset({"name", "kind", "bytes", "sha256", "members", "availability", "urls"})
IMAGE_KEYS = frozenset({
    "image_id", "collection", "modality", "specimen_id", "stage", "availability", "held_reason",
    "permitted_uses", "sha256", "bytes", "format", "distributed", "native_tiff", "hf",
})
DISTRIBUTED_KEYS = frozenset({"archive", "member", "sha256", "is_original", "hf_path"})
TIFF_KEYS = frozenset({
    "availability", "original_sha256", "distributed_sha256", "transformation", "removed_metadata",
    "pixels_equal_to_original", "bytes", "archive", "member", "hf_path",
})
HF_KEYS = frozenset({"config", "split", "row"})
CSV_COLUMNS = ("image_id", "sha256", "specimen_id", "stage")

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_FORMAT = re.compile(r"[a-z0-9]+")


class ReleaseError(Exception):
    """A manifest, table, archive or permission check failed."""


class Member(NamedTuple):
    """One file an archive must contain, as the manifest describes it."""

    image_id: str
    field: str  # "distributed" or "native_tiff"
    sha256: str
    size: int | None  # None when the manifest records no size for these bytes
    use: str  # the permitted_uses key that governs this channel


def _fail(title: str, problems: list[str], limit: int = 40) -> None:
    if problems:
        shown = problems[:limit]
        more = f"\n  ... and {len(problems) - limit} more" if len(problems) > limit else ""
        raise ReleaseError(title + "\n  " + "\n  ".join(shown) + more)


def canonical_json(obj: Any) -> str:
    """Serialization the schema prescribes for manifest.json."""
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ReleaseError(f"duplicate JSON key in manifest: {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _no_constants(name: str) -> None:
    raise ReleaseError(f"manifest contains non-finite number {name}")


def load_manifest(path: str | os.PathLike[str] = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Read and validate a manifest; raise ReleaseError if it does not match schema 1."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReleaseError(f"manifest not found at {path}") from None
    try:
        manifest = json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constants)
    except json.JSONDecodeError as exc:
        raise ReleaseError(f"manifest is not valid JSON ({exc})") from None
    validate_manifest(manifest)
    return manifest


# Schema validation ------------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip()


def _keys_ok(obj: Any, required: frozenset[str], where: str, problems: list[str], optional: tuple[str, ...] = ()) -> bool:
    if not isinstance(obj, dict):
        problems.append(f"{where} must be an object")
        return False
    missing = sorted(required - obj.keys())
    extra = sorted(obj.keys() - required - set(optional))
    if missing:
        problems.append(f"{where} is missing {missing}")
    if extra:
        problems.append(f"{where} has keys outside schema 1 {extra}")
    return not missing


def member_path_problem(name: Any) -> str | None:
    """Why a manifest member path or tar member name is unsafe, or None if it is a plain relative path."""
    if not isinstance(name, str) or name == "":
        return "empty or non-text path"
    if "\x00" in name or "\\" in name:
        return "NUL or backslash in path"
    if name.startswith("/") or re.match(r"[A-Za-z]:", name):
        return "absolute path"
    parts = name.split("/")
    if ".." in parts:
        return "'..' component"
    if any(p in ("", ".") for p in parts):
        return "empty or '.' component"
    return None


def _stem(name: str) -> str:
    return PurePosixPath(name).name.rsplit(".", 1)[0]


def _check_state(rec: dict[str, Any], where: str, problems: list[str]) -> None:
    state = rec.get("availability")
    if state not in AVAILABILITY:
        problems.append(f"{where} availability {state!r} is not one of {list(AVAILABILITY)}")
    reason = rec.get("held_reason")
    if state == "held":
        if not _is_text(reason):
            problems.append(f"{where} is held without a held_reason")
    elif reason is not None:
        problems.append(f"{where} has held_reason {reason!r} but is not held")


def _check_digest(value: Any, where: str, pending_ok: bool, problems: list[str]) -> bool:
    """True when value is a real digest; problems are recorded for anything else not allowed."""
    if pending_ok and value == "":
        return False
    if not (isinstance(value, str) and _HEX64.fullmatch(value)):
        problems.append(f"{where} must be a lowercase SHA-256 hex digest" + (" or '' while pending" if pending_ok else ""))
        return False
    return True


def _check_use(uses: dict[str, Any], use: str, state: str, where: str, problems: list[str]) -> None:
    value = uses.get(use)
    if value is False:
        problems.append(f"{where} is packaged but permitted_uses.{use} is false")
    elif state == "released" and value is not True:
        problems.append(f"{where} is released but permitted_uses.{use} is {value!r}")


def validate_manifest(manifest: Any) -> None:
    """Raise ReleaseError listing every way the manifest departs from schema 1."""
    problems: list[str] = []
    if not _keys_ok(manifest, TOP_KEYS, "manifest", problems):
        _fail("manifest does not match schema 1", problems)
    if not (_is_int(manifest["schema_version"]) and manifest["schema_version"] == SCHEMA_VERSION):
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if manifest["dataset"] != DATASET:
        problems.append(f"dataset must be {DATASET!r}")
    if not (isinstance(manifest["version"], str) and _VERSION.fullmatch(manifest["version"])):
        problems.append("version must look like 1.1.0")
    status = manifest["release_status"]
    if status not in AVAILABILITY:
        problems.append(f"release_status {status!r} is not one of {list(AVAILABILITY)}")
    if manifest["license"] is not None and not _is_text(manifest["license"]):
        problems.append("license must be null or a license identifier")
    if status == "released" and manifest["license"] is None:
        problems.append("release_status is released while license is null")
    for key in ("hf_repo", "github_repo"):
        if not (isinstance(manifest[key], str) and _REPO_ID.fullmatch(manifest[key])):
            problems.append(f"{key} must look like owner/name")

    archives: dict[str, dict[str, Any]] = {}
    if not isinstance(manifest["archives"], list) or not manifest["archives"]:
        problems.append("archives must be a non-empty list")
    else:
        for i, arc in enumerate(manifest["archives"]):
            if not _keys_ok(arc, ARCHIVE_KEYS, f"archives[{i}]", problems, optional=("held_reason",)):
                continue
            name = arc["name"]
            if not (isinstance(name, str) and _SAFE_NAME.fullmatch(name)):
                problems.append(f"archives[{i}] name {name!r} must be a plain file name")
                continue
            if name in archives:
                problems.append(f"archive {name} is listed twice")
            archives[name] = arc
            where = f"archive {name}"
            _check_state(arc, where, problems)
            if not _is_text(arc["kind"]):
                problems.append(f"{where} kind must be non-empty text")
            if arc["sha256"] == "":
                if arc["bytes"] != 0 or arc["members"] != 0 or not (_is_int(arc["bytes"]) and _is_int(arc["members"])):
                    problems.append(f"{where} is pending (sha256 '') so bytes and members must be 0")
                if arc["availability"] == "released":
                    problems.append(f"{where} is released without a digest")
            else:
                _check_digest(arc["sha256"], f"{where} sha256", False, problems)
                for key in ("bytes", "members"):
                    if not (_is_int(arc[key]) and arc[key] > 0):
                        problems.append(f"{where} {key} must be a positive integer")
            if arc["availability"] == "released" and status != "released":
                problems.append(f"{where} is released while release_status is {status!r}")
            urls = arc["urls"]
            if _keys_ok(urls, frozenset(SOURCES), f"{where} urls", problems):
                for source in SOURCES:
                    url = urls[source]
                    if not (isinstance(url, str) and url.startswith("https://") and url.endswith("/" + name)):
                        problems.append(f"{where} urls.{source} must be an https URL ending in /{name}")

    images = manifest["images"]
    if not isinstance(images, list):
        problems.append("images must be a list")
        images = []
    ids: list[str] = []
    members: dict[str, dict[str, str]] = {name: {} for name in archives}
    member_records: dict[str, list[tuple[str, str]]] = {name: [] for name in archives}
    hf_paths: dict[str, str] = {}
    hf_rows: dict[tuple[str, str], list[int]] = {}
    for i, img in enumerate(images):
        if not _keys_ok(img, IMAGE_KEYS, f"images[{i}]", problems):
            continue
        image_id = img["image_id"]
        if not (isinstance(image_id, str) and _SAFE_NAME.fullmatch(image_id)):
            problems.append(f"images[{i}] image_id {image_id!r} must be a plain identifier")
            continue
        ids.append(image_id)
        where = f"image {image_id}"
        state = img["availability"]
        _check_state(img, where, problems)
        if state == "released" and status != "released":
            problems.append(f"{where} is released while release_status is {status!r}")
        if img["collection"] not in COLLECTIONS:
            problems.append(f"{where} collection must be one of {list(COLLECTIONS)}")
        if img["modality"] not in MODALITIES:
            problems.append(f"{where} modality must be one of {list(MODALITIES)}")
        for key in ("specimen_id", "stage"):
            if not _is_text(img[key]):
                problems.append(f"{where} {key} must be non-empty text")
        _check_digest(img["sha256"], f"{where} sha256", False, problems)
        if not (_is_int(img["bytes"]) and img["bytes"] >= 0):
            problems.append(f"{where} bytes must be a non-negative integer")
        if not (isinstance(img["format"], str) and _FORMAT.fullmatch(img["format"])):
            problems.append(f"{where} format must be a lowercase extension such as png")
        uses = img["permitted_uses"]
        if _keys_ok(uses, frozenset(USES), f"{where} permitted_uses", problems):
            for use in USES:
                if uses[use] is not True and uses[use] is not False and uses[use] != PENDING:
                    problems.append(f"{where} permitted_uses.{use} must be true, false or 'pending'")
        else:
            uses = {}
        packaged = state in PACKAGED

        dist = img["distributed"]
        if dist is None:
            if packaged:
                problems.append(f"{where} is {state} but distributed is null")
        elif not packaged:
            problems.append(f"{where} is {state} so distributed must be null (never in an archive)")
        elif _keys_ok(dist, DISTRIBUTED_KEYS, f"{where} distributed", problems):
            arc = archives.get(dist["archive"]) if isinstance(dist["archive"], str) else None
            if arc is None:
                problems.append(f"{where} distributed.archive {dist['archive']!r} is not a listed archive")
            pending = arc is None or arc["sha256"] == ""
            for key in ("member", "hf_path"):
                issue = member_path_problem(dist[key])
                if issue:
                    problems.append(f"{where} distributed.{key} {dist[key]!r}: {issue}")
                elif _stem(dist[key]) != image_id:
                    problems.append(f"{where} distributed.{key} must be named {image_id}.<ext>")
            if not isinstance(dist["is_original"], bool):
                problems.append(f"{where} distributed.is_original must be true or false")
            if _check_digest(dist["sha256"], f"{where} distributed.sha256", pending, problems):
                if dist["is_original"] is True and dist["sha256"] != img["sha256"]:
                    problems.append(f"{where} claims is_original but its distributed digest differs from sha256")
                if dist["is_original"] is False and dist["sha256"] == img["sha256"]:
                    problems.append(f"{where} distributed digest equals sha256 but is_original is false")
            if not pending and not (_is_int(img["bytes"]) and img["bytes"] > 0):
                problems.append(f"{where} bytes must be positive once its archive is built")
            if arc is not None:
                if arc["availability"] == "released" and state != "released":
                    problems.append(f"{where} is {state} inside released archive {arc['name']}")
                if state == "released" and arc["availability"] != "released":
                    problems.append(f"{where} is released but archive {arc['name']} is {arc['availability']}")
                member_records[arc["name"]].append((dist["member"], image_id))
            _check_use(uses, "original_download", state, where, problems)
            if isinstance(dist["hf_path"], str):
                if dist["hf_path"] in hf_paths:
                    problems.append(f"{where} hf_path is also used by {hf_paths[dist['hf_path']]}")
                hf_paths[dist["hf_path"]] = image_id

        tiff = img["native_tiff"]
        if tiff is not None and (img["modality"] == "optical" or img["collection"] == "historical"):
            problems.append(f"{where} native_tiff must be null for optical and historical rows")
        if tiff is not None and _keys_ok(tiff, TIFF_KEYS, f"{where} native_tiff", problems, optional=("held_reason",)):
            twhere = f"{where} native_tiff"
            _check_state(tiff, twhere, problems)
            tstate = tiff["availability"]
            if tstate in PACKAGED and not packaged:
                problems.append(f"{twhere} is {tstate} but the image is {state}")
            arc = archives.get(tiff["archive"]) if isinstance(tiff["archive"], str) else None
            if arc is None:
                problems.append(f"{twhere}.archive {tiff['archive']!r} is not a listed archive")
            pending = arc is None or arc["sha256"] == ""
            for key in ("member", "hf_path"):
                issue = member_path_problem(tiff[key])
                if issue:
                    problems.append(f"{twhere}.{key} {tiff[key]!r}: {issue}")
                elif _stem(tiff[key]) != image_id:
                    problems.append(f"{twhere}.{key} must be named {image_id}.<ext>")
            real_orig = _check_digest(tiff["original_sha256"], f"{twhere}.original_sha256", pending, problems)
            real_dist = _check_digest(tiff["distributed_sha256"], f"{twhere}.distributed_sha256", pending, problems)
            removed = tiff["removed_metadata"]
            if not (isinstance(removed, list) and all(_is_text(x) for x in removed)):
                problems.append(f"{twhere}.removed_metadata must be a list of tag or block names")
                removed = []
            transformation = tiff["transformation"]
            pixels = tiff["pixels_equal_to_original"]
            if pending and transformation == "" and pixels is None:
                pass  # placeholder before the TIFF archive is built
            else:
                if transformation not in TRANSFORMATIONS:
                    problems.append(f"{twhere}.transformation must be one of {list(TRANSFORMATIONS)}")
                if not isinstance(pixels, bool):
                    problems.append(f"{twhere}.pixels_equal_to_original must be true or false")
                if transformation == "original":
                    if removed:
                        problems.append(f"{twhere} is original but lists removed_metadata")
                    if pixels is False:
                        problems.append(f"{twhere} is original but pixels_equal_to_original is false")
                    if real_orig and real_dist and tiff["original_sha256"] != tiff["distributed_sha256"]:
                        problems.append(f"{twhere} is original but its two digests differ")
                if transformation == "metadata_sanitized":
                    if not removed:
                        problems.append(f"{twhere} is metadata_sanitized but removed_metadata is empty")
                    if real_orig and real_dist and tiff["original_sha256"] == tiff["distributed_sha256"]:
                        problems.append(f"{twhere} is metadata_sanitized but its digest equals the original")
            if not _is_int(tiff["bytes"]) or tiff["bytes"] < 0 or (not pending and tiff["bytes"] == 0):
                problems.append(f"{twhere}.bytes must be " + ("0 or more" if pending else "positive once its archive is built"))
            if tstate in PACKAGED and arc is not None:
                if arc["availability"] == "released" and tstate != "released":
                    problems.append(f"{twhere} is {tstate} inside released archive {arc['name']}")
                if tstate == "released" and arc["availability"] != "released":
                    problems.append(f"{twhere} is released but archive {arc['name']} is {arc['availability']}")
                member_records[arc["name"]].append((tiff["member"], image_id))
                _check_use(uses, "native_tiff_redistribution", tstate, twhere, problems)
            if isinstance(tiff["hf_path"], str):
                if tiff["hf_path"] in hf_paths:
                    problems.append(f"{twhere}.hf_path is also used by {hf_paths[tiff['hf_path']]}")
                hf_paths[tiff["hf_path"]] = image_id

        hf = img["hf"]
        if hf is None:
            pass  # not in the Parquet dataset
        elif not packaged:
            problems.append(f"{where} is {state} so hf must be null (no Parquet row)")
        elif _keys_ok(hf, HF_KEYS, f"{where} hf", problems):
            if not (_is_text(hf["config"]) and _is_text(hf["split"]) and _is_int(hf["row"]) and hf["row"] >= 0):
                problems.append(f"{where} hf needs text config and split and a non-negative row")
            else:
                hf_rows.setdefault((hf["config"], hf["split"]), []).append(hf["row"])
            _check_use(uses, "dataset_redistribution", state, where, problems)

    if ids != sorted(set(ids)):
        problems.append("images must be sorted by image_id with no repeats")
    for (config, split), rows in sorted(hf_rows.items()):
        if sorted(rows) != list(range(len(rows))):
            problems.append(f"hf rows in {config}/{split} must run 0..{len(rows) - 1} without gaps or repeats")
    for name, recs in member_records.items():
        seen: dict[str, str] = {}
        for member, image_id in recs:
            if member in seen:
                problems.append(f"archive {name} member {member} is claimed by {seen[member]} and {image_id}")
            seen[member] = image_id
        members[name] = seen
        arc = archives[name]
        if arc["sha256"] != "" and _is_int(arc["members"]) and arc["members"] != len(seen):
            problems.append(f"archive {name} members is {arc['members']} but the manifest places {len(seen)} files in it")
    table = manifest["source_table"]
    if _keys_ok(table, frozenset({"path", "rows"}), "source_table", problems):
        if table["path"] != SOURCE_TABLE_PATH:
            problems.append(f"source_table.path must be {SOURCE_TABLE_PATH!r}")
        if not _is_int(table["rows"]) or table["rows"] != len(images):
            problems.append(f"source_table.rows must equal the {len(images)} listed images")
    _fail("manifest does not match schema 1", problems)


def expected_members(manifest: dict[str, Any]) -> dict[str, dict[str, Member]]:
    """Map archive name to the files it must contain. Assumes a validated manifest."""
    out: dict[str, dict[str, Member]] = {arc["name"]: {} for arc in manifest["archives"]}
    for img in manifest["images"]:
        dist, tiff = img["distributed"], img["native_tiff"]
        if dist is not None and img["availability"] in PACKAGED:
            size = img["bytes"] if dist["is_original"] else None
            out[dist["archive"]][dist["member"]] = Member(img["image_id"], "distributed", dist["sha256"], size, "original_download")
        if tiff is not None and tiff["availability"] in PACKAGED:
            out[tiff["archive"]][tiff["member"]] = Member(
                img["image_id"], "native_tiff", tiff["distributed_sha256"], tiff["bytes"], "native_tiff_redistribution"
            )
    return out


def permission_problems(
    manifest: dict[str, Any], archive_name: str, *, allow_pending: bool, source: str | None = None
) -> list[str]:
    """Items in an archive whose relevant permitted use does not allow this channel.

    ``true`` always passes, ``false`` never does, and ``"pending"`` passes only with
    ``allow_pending`` (offline verification of staged assets). Fetching from the Hugging Face
    mirror additionally needs ``dataset_redistribution``.
    """
    uses_by_id = {img["image_id"]: img["permitted_uses"] for img in manifest["images"]}
    problems = []
    for member, exp in sorted(expected_members(manifest).get(archive_name, {}).items()):
        needed = [exp.use] + (["dataset_redistribution"] if source == "huggingface" else [])
        for use in needed:
            value = uses_by_id[exp.image_id].get(use)
            if value is True or (allow_pending and value == PENDING):
                continue
            problems.append(f"{exp.image_id} ({member}) permitted_uses.{use} is {json.dumps(value)}")
    return problems


# images.csv join --------------------------------------------------------------------------------


def read_images_csv(path: str | os.PathLike[str] = DEFAULT_IMAGES_CSV) -> dict[str, dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        raise ReleaseError(f"images table not found at {path}; pass --images-csv pointing at data/images.csv")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ReleaseError(f"{path.name} lacks columns {missing}")
        rows = list(reader)
    table: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["image_id"] in table:
            raise ReleaseError(f"{path.name} lists image_id {row['image_id']} twice")
        table[row["image_id"]] = row
    return table


def check_against_images_csv(manifest: dict[str, Any], images_csv: str | os.PathLike[str] = DEFAULT_IMAGES_CSV) -> None:
    """Every images.csv row appears once in the manifest with the same digest, specimen and stage."""
    table = read_images_csv(images_csv)
    listed = {img["image_id"]: img for img in manifest["images"]}
    problems = []
    missing, extra = sorted(table.keys() - listed.keys()), sorted(listed.keys() - table.keys())
    if missing:
        problems.append(f"{len(missing)} images.csv rows are missing from the manifest, e.g. {missing[:5]}")
    if extra:
        problems.append(f"{len(extra)} manifest images are not in images.csv, e.g. {extra[:5]}")
    if len(listed) != len(manifest["images"]):
        problems.append("manifest repeats an image_id")
    for image_id in sorted(table.keys() & listed.keys()):
        for col in ("sha256", "specimen_id", "stage"):
            if listed[image_id][col] != table[image_id][col]:
                problems.append(f"{image_id} {col} {listed[image_id][col]!r} differs from images.csv {table[image_id][col]!r}")
    if manifest["source_table"]["rows"] != len(table):
        problems.append(f"source_table.rows {manifest['source_table']['rows']} differs from {len(table)} images.csv rows")
    _fail("manifest does not join data/images.csv", problems)


# Archive checks ---------------------------------------------------------------------------------


def _hash_stream(src: BinaryIO, sink: BinaryIO | None = None, limit: int | None = None) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    while chunk := src.read(CHUNK_BYTES):
        size += len(chunk)
        if limit is not None and size > limit:
            raise ReleaseError(f"stream is larger than the {limit} bytes the manifest records")
        digest.update(chunk)
        if sink is not None:
            sink.write(chunk)
    return digest.hexdigest(), size


def hash_file(path: str | os.PathLike[str]) -> tuple[str, int]:
    """Streamed SHA-256 and byte count of a file."""
    with open(path, "rb") as fh:
        return _hash_stream(fh)


def _archive_entry(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    for arc in manifest["archives"]:
        if arc["name"] == name:
            if arc["sha256"] == "":
                raise ReleaseError(f"the manifest records no digest for {name} yet (pending); it cannot be fetched or verified")
            return arc
    raise ReleaseError(f"{name} is not an archive listed in the manifest")


def _check_archive_digest(path: Path, entry: dict[str, Any]) -> None:
    try:
        digest, size = hash_file(path)
    except OSError as exc:
        raise ReleaseError(f"cannot read {path} ({exc})") from None
    if size != entry["bytes"]:
        raise ReleaseError(f"{entry['name']} is {size} bytes but the manifest records {entry['bytes']}")
    if digest != entry["sha256"]:
        raise ReleaseError(f"{entry['name']} SHA-256 {digest} does not match the manifest {entry['sha256']}")


def _screen_members(tf: tarfile.TarFile, manifest: dict[str, Any], name: str) -> dict[str, tarfile.TarInfo]:
    """Check every header before any content is read or written."""
    expected = expected_members(manifest)[name]

    def why(rec: dict[str, Any]) -> str:
        return f"{rec['availability']} ({rec['held_reason']})" if rec.get("held_reason") else rec["availability"]

    withheld_ids, withheld_members = {}, {}
    for img in manifest["images"]:
        if img["availability"] not in PACKAGED:
            withheld_ids[img["image_id"]] = f"{img['image_id']} is {why(img)}"
        tiff = img["native_tiff"]
        if tiff is not None and tiff["availability"] not in PACKAGED:
            withheld_members[tiff["member"]] = f"{img['image_id']} native TIFF is {why(tiff)}"
    allowed_dirs = {str(p) for m in expected for p in PurePosixPath(m).parents if str(p) != "."}
    problems: list[str] = []
    files: dict[str, tarfile.TarInfo] = {}
    dirs: set[str] = set()
    for info in tf.getmembers():
        label = repr(info.name)
        issue = member_path_problem(info.name)
        if issue:
            problems.append(f"{label}: {issue}")
            continue
        if info.issym():
            problems.append(f"{label}: symbolic link to {info.linkname!r}")
            continue
        if info.islnk():
            problems.append(f"{label}: hard link to {info.linkname!r}")
            continue
        if info.ischr() or info.isblk():
            problems.append(f"{label}: device file")
            continue
        if info.isfifo():
            problems.append(f"{label}: FIFO")
            continue
        if info.isdir():
            if info.name not in allowed_dirs:
                problems.append(f"{label}: unexpected directory")
            elif info.name in dirs:
                problems.append(f"{label}: duplicate entry")
            dirs.add(info.name)
            continue
        if not info.isreg():
            problems.append(f"{label}: unsupported member type {info.type!r}")
            continue
        if info.name in files:
            problems.append(f"{label}: duplicate entry")
            continue
        files[info.name] = info
        exp = expected.get(info.name)
        if exp is None:
            held = withheld_members.get(info.name) or withheld_ids.get(_stem(info.name))
            if held is not None:
                problems.append(f"{label}: {held} and must not be in any archive")
            else:
                problems.append(f"{label}: unexpected member, not placed in {name} by the manifest")
            continue
        if exp.size is not None and info.size != exp.size:
            problems.append(f"{label}: {info.size} bytes but the manifest records {exp.size}")
    for member in sorted(expected.keys() - files.keys()):
        problems.append(f"{member!r}: missing member ({expected[member].image_id})")
    _fail(f"{name} rejected before extraction", problems)
    return files


def _check_member_digests(tf: tarfile.TarFile, files: dict[str, tarfile.TarInfo], manifest: dict[str, Any], name: str) -> None:
    expected = expected_members(manifest)[name]
    problems = []
    for member, info in files.items():
        src = tf.extractfile(info)
        if src is None:
            problems.append(f"{member!r}: unreadable member")
            continue
        with src:
            digest, size = _hash_stream(src)
        if size != info.size:
            problems.append(f"{member!r}: truncated ({size} of {info.size} bytes)")
        elif digest != expected[member].sha256:
            problems.append(f"{member!r}: SHA-256 {digest} does not match the manifest {expected[member].sha256}")
    _fail(f"{name} rejected before extraction", problems)


def verify_archive(
    archive: str | os.PathLike[str],
    manifest: dict[str, Any],
    images_csv: str | os.PathLike[str] = DEFAULT_IMAGES_CSV,
) -> dict[str, Any]:
    """Verify an archive's own digest, then every header, then every member digest.

    Order matters: the archive SHA-256 is checked against the manifest first, all headers are
    screened (paths, link and device types, duplicates, unexpected, held and missing members,
    sizes) before any member content is read, and nothing is written anywhere.
    """
    path = Path(archive)
    validate_manifest(manifest)
    check_against_images_csv(manifest, images_csv)
    entry = _archive_entry(manifest, path.name)
    _check_archive_digest(path, entry)
    try:
        with tarfile.open(path, mode="r:*") as tf:
            files = _screen_members(tf, manifest, entry["name"])
            _check_member_digests(tf, files, manifest, entry["name"])
    except tarfile.TarError as exc:
        raise ReleaseError(f"{entry['name']} is not a readable tar archive ({exc})") from None
    expected = expected_members(manifest)[entry["name"]]
    return {
        "archive": entry["name"],
        "bytes": entry["bytes"],
        "sha256": entry["sha256"],
        "members": len(files),
        "images": len({m.image_id for m in expected.values()}),
    }


def extract_archive(
    archive: str | os.PathLike[str],
    dest: str | os.PathLike[str],
    manifest: dict[str, Any],
    images_csv: str | os.PathLike[str] = DEFAULT_IMAGES_CSV,
    *,
    allow_staged: bool = False,
) -> list[Path]:
    """Verify fully, check permitted uses, then write each member under dest.

    Nothing is written unless every check passes. Each file is hashed again while it is written
    and only moved into place when the digest matches. Existing identical files are kept; an
    existing different file, a symlink or a non-directory in the way stops extraction.
    """
    path = Path(archive)
    report = verify_archive(path, manifest, images_csv)
    name = report["archive"]
    _fail(
        f"{name} contains items whose permitted use does not allow download"
        + ("" if allow_staged else " (pending counts as not permitted without --allow-staged)"),
        permission_problems(manifest, name, allow_pending=allow_staged),
    )
    expected = expected_members(manifest)[name]
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    targets: dict[str, Path] = {}
    problems = []
    for member in sorted(expected):
        parts = PurePosixPath(member).parts
        probe = root
        for part in parts[:-1]:
            probe = probe / part
            if probe.is_symlink() or (probe.exists() and not probe.is_dir()):
                problems.append(f"{probe} is in the way (not a plain directory)")
                break
        target = root.joinpath(*parts)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            problems.append(f"{target} is in the way (not a plain file)")
        elif target.exists() and hash_file(target)[0] != expected[member].sha256:
            problems.append(f"{target} exists with different content")
        elif not target.exists():
            targets[member] = target
    _fail(f"refusing to extract {name}", problems)
    written: list[Path] = []
    with tarfile.open(path, mode="r:*") as tf:
        for member, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.parent.resolve().is_relative_to(root):
                raise ReleaseError(f"{member} would land outside {root}")
            tmp = target.with_name(f".{target.name}.part")
            tmp.unlink(missing_ok=True)
            src = tf.extractfile(tf.getmember(member))
            if src is None:
                raise ReleaseError(f"{member} is unreadable")
            try:
                with src, open(tmp, "xb") as out:
                    digest, _ = _hash_stream(src, out)
                if digest != expected[member].sha256:
                    raise ReleaseError(f"{member} changed during extraction (SHA-256 {digest})")
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
            written.append(target)
    return written


# Fetch ------------------------------------------------------------------------------------------


def _urlopen(url: str) -> BinaryIO:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=60)  # noqa: S310 (https URLs from a validated manifest)


def _locate_staged(directory: Path, name: str) -> Path:
    for candidate in (directory / name, directory / "archives" / name):
        if candidate.is_file():
            return candidate
    raise ReleaseError(f"{name} not found in staged directory {directory} (looked in . and archives/)")


def _receive(src: BinaryIO, target: Path, entry: dict[str, Any]) -> None:
    tmp = target.with_name(f".{target.name}.part")
    tmp.unlink(missing_ok=True)
    try:
        with open(tmp, "xb") as out:
            digest, size = _hash_stream(src, out, limit=entry["bytes"])
        if size != entry["bytes"] or digest != entry["sha256"]:
            raise ReleaseError(f"{entry['name']} arrived as {size} bytes with SHA-256 {digest}; the manifest records {entry['bytes']} bytes and {entry['sha256']}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def selected_archives(manifest: dict[str, Any], *, tiff: bool) -> list[dict[str, Any]]:
    """Archives holding packaged image files, plus the native TIFF archives when tiff is set."""
    wanted = set()
    for img in manifest["images"]:
        if img["distributed"] is not None and img["availability"] in PACKAGED:
            wanted.add(img["distributed"]["archive"])
        if tiff and img["native_tiff"] is not None and img["native_tiff"]["availability"] in PACKAGED:
            wanted.add(img["native_tiff"]["archive"])
    return [arc for arc in manifest["archives"] if arc["name"] in wanted]


def fetch(
    dest: str | os.PathLike[str],
    manifest: dict[str, Any],
    *,
    source: str = "github",
    tiff: bool = False,
    allow_staged: str | os.PathLike[str] | None = None,
    images_csv: str | os.PathLike[str] = DEFAULT_IMAGES_CSV,
) -> list[Path]:
    """Download (or copy from a staged directory) and fully verify the selected archives."""
    validate_manifest(manifest)
    check_against_images_csv(manifest, images_csv)
    if source not in SOURCES:
        raise ReleaseError(f"source must be one of {list(SOURCES)}")
    entries = selected_archives(manifest, tiff=tiff)
    if not entries:
        raise ReleaseError("the manifest places no files in any archive")
    pending = [e["name"] for e in entries if e["sha256"] == ""]
    if pending:
        raise ReleaseError(f"the manifest records no digest yet for {', '.join(pending)} (pending); nothing to fetch")
    if allow_staged is None:
        if manifest["release_status"] != "released":
            raise ReleaseError(
                f"release_status is {manifest['release_status']!r}: the SEM release is not published. "
                "Use --allow-staged DIR to verify a local directory of staged assets instead."
            )
        held = [f"{e['name']} ({e['availability']})" for e in entries if e["availability"] != "released"]
        if held:
            raise ReleaseError(f"archives not released: {', '.join(held)}")
    problems = []
    for e in entries:
        problems += permission_problems(manifest, e["name"], allow_pending=allow_staged is not None,
                                        source=None if allow_staged is not None else source)
    _fail("refusing to fetch items whose permitted use does not allow it", problems)
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    fetched = []
    for e in entries:
        target = out / e["name"]
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ReleaseError(f"{target} is in the way (not a plain file)")
        if not (target.exists() and hash_file(target) == (e["sha256"], e["bytes"])):
            if allow_staged is not None:
                with open(_locate_staged(Path(allow_staged), e["name"]), "rb") as src:
                    _receive(src, target, e)
            else:
                try:
                    with _urlopen(e["urls"][source]) as src:
                        _receive(src, target, e)
                except (urllib.error.URLError, OSError) as exc:
                    raise ReleaseError(f"download of {e['name']} from {source} failed ({exc})") from None
        verify_archive(target, manifest, images_csv)
        fetched.append(target)
    return fetched


# Command line -----------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="manifest.json (default: releases/sem/manifest.json in this repository)")
    common.add_argument("--images-csv", type=Path, default=DEFAULT_IMAGES_CSV, help="images.csv to join against (default: data/images.csv in this repository)")
    parser = argparse.ArgumentParser(
        prog="python -m magnet_benchmarks.sem_release",
        description="Fetch, verify and extract the companion SEM microscopy release.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_p = sub.add_parser("fetch", parents=[common], help="download and verify the release archives")
    fetch_p.add_argument("--dest", type=Path, required=True, help="directory for the archives (keep it outside the Git tree)")
    fetch_p.add_argument("--tiff", action="store_true", help="also fetch the native TIFF archive")
    fetch_p.add_argument("--source", choices=SOURCES, default="github", help="download mirror (default: github)")
    fetch_p.add_argument("--allow-staged", type=Path, metavar="DIR", help="copy archives from a local directory of staged assets instead of downloading; pending permissions pass")
    verify_p = sub.add_parser("verify", parents=[common], help="check an archive against the manifest and images.csv")
    verify_p.add_argument("archive", type=Path)
    extract_p = sub.add_parser("extract", parents=[common], help="verify an archive, then extract it")
    extract_p.add_argument("archive", type=Path)
    extract_p.add_argument("--dest", type=Path, required=True, help="directory to extract into")
    extract_p.add_argument("--allow-staged", action="store_true", help="let items whose permitted use is still pending through, for offline checks of staged assets")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.command == "fetch":
            for path in fetch(args.dest, manifest, source=args.source, tiff=args.tiff,
                              allow_staged=args.allow_staged, images_csv=args.images_csv):
                print(f"verified {path}")
        elif args.command == "verify":
            r = verify_archive(args.archive, manifest, args.images_csv)
            print(f"verified {r['archive']} ({r['bytes']} bytes, sha256 {r['sha256']}), {r['members']} members match the manifest and images.csv")
        else:
            written = extract_archive(args.archive, args.dest, manifest, args.images_csv, allow_staged=args.allow_staged)
            print(f"extracted {len(written)} verified files into {args.dest}")
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
