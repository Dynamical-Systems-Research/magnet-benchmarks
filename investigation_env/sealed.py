"""Generic external sealed-campaign ingest contract for held-out real bench datasets.

Keeps raw physical datasets strictly outside git via INVESTIGATION_ENV_SEALED_REAL_DIR:
  - Returns explicit UNAVAILABLE when unmounted (never falls back to synthetic data).
  - Verifies pre-registered SHA-256 split digests before staging.
  - Rebuilds every staged CSV from strict typed columns (remapping raw IDs with an
    external salt, converting timestamps to relative seconds, rejecting unknown columns).
  - Refuses sealed input mounts and sealed output/work directories inside any git repo.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rollout_core.sandbox import safe_read_output_text

from .grader import (
    DeliverableError,
    contains_non_finite,
    parse_forecast_table,
    to_finite_float,
)
from .real import winkler_interval_score

GraderKind = Literal["interval_forecast", "scalar_prediction"]
ColumnKind = Literal["id", "float", "int", "enum", "relative_time_s"]

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VALID_GRADERS = ("interval_forecast", "scalar_prediction")
_VALID_COL_KINDS = ("id", "float", "int", "enum", "relative_time_s")


def is_inside_git_repo(path: Path) -> bool:
    """Return True if path sits inside this repository or any non-home ancestor containing .git."""
    cur = Path(path).resolve()
    repo_root = Path(__file__).resolve().parents[1].resolve()
    if cur == repo_root or repo_root in cur.parents:
        return True
    home = Path.home().resolve()
    if cur == home:
        return True
    for p in (cur, *cur.parents):
        if p == home:
            continue
        if (p / ".git").exists():
            return True
    return False


def assert_sealed_output_safe(path: Path) -> Path:
    """Refuse writing sealed evaluation logs, trajectories, or workspaces inside a git repo."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing symlinked sealed output path: {p}")
    if is_inside_git_repo(p):
        raise ValueError(f"Refusing sealed output path inside a git repository: {p}")
    return p


def resolve_sealed_real_dir(raw_dir: Path | str | None = None) -> Path | None:
    """Resolve and validate the external sealed-campaign root, or return None if unset."""
    raw = str(raw_dir).strip() if raw_dir is not None else os.environ.get("INVESTIGATION_ENV_SEALED_REAL_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_symlink():
        raise ValueError("Sealed real directory cannot be a symlink.")
    if is_inside_git_repo(p):
        raise ValueError("Refusing sealed real directory inside a git repository.")
    if not p.is_dir():
        raise FileNotFoundError("Configured sealed real directory does not exist.")
    return p.resolve()


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: ColumnKind
    enum_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ColumnSpec.name must be non-empty.")
        if self.kind not in _VALID_COL_KINDS:
            raise ValueError(f"Unsupported column kind: {self.kind!r}")
        if self.kind == "enum" and not self.enum_values:
            raise ValueError(f"Enum column {self.name!r} requires non-empty enum_values.")


@dataclass(frozen=True)
class TypedCsvSpec:
    src_name: str
    staged_name: str
    columns: tuple[ColumnSpec, ...]
    id_prefix: str = "ID"

    def __post_init__(self) -> None:
        for nm in (self.src_name, self.staged_name):
            p = Path(nm)
            if not nm or p.is_absolute() or ".." in p.parts:
                raise ValueError(f"Invalid relative CSV path in manifest: {nm!r}")
        if not self.columns:
            raise ValueError(f"TypedCsvSpec {self.src_name!r} requires at least one column.")


@dataclass(frozen=True)
class SealedCampaignManifest:
    campaign_id: str
    grader_kind: GraderKind
    prompt: str
    files: tuple[TypedCsvSpec, ...]
    truth_file: str
    truth_id_column: str
    truth_value_column: str
    split_sha256: dict[str, str]
    id_salt: str
    tolerances: dict[str, float]
    truth_id_prefix: str = "Q"

    def __post_init__(self) -> None:
        if not _SLUG_RE.match(self.campaign_id):
            raise ValueError(f"Invalid campaign_id: {self.campaign_id!r}")
        if self.grader_kind not in _VALID_GRADERS:
            raise ValueError(f"Unsupported grader_kind: {self.grader_kind!r}")
        if not self.prompt.strip():
            raise ValueError("Manifest prompt must be non-empty.")
        if not self.files:
            raise ValueError("Manifest must declare at least one staged CSV file.")
        tf = Path(self.truth_file)
        if not self.truth_file or tf.is_absolute() or ".." in tf.parts:
            raise ValueError(f"Invalid truth_file path: {self.truth_file!r}")
        if len(self.id_salt) < 8:
            raise ValueError("Manifest id_salt must be at least 8 characters.")
        req_hashes = {f.src_name for f in self.files} | {self.truth_file}
        missing = req_hashes - set(self.split_sha256.keys())
        if missing:
            raise ValueError(f"Manifest split_sha256 missing required files: {sorted(missing)}")

    @property
    def task_slug(self) -> str:
        return f"sealed/{self.campaign_id}"


def _parse_unique_json(raw_text: str) -> dict[str, Any]:
    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    obj = json.loads(raw_text, object_pairs_hook=_reject_dups)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object.")
    if contains_non_finite(obj):
        raise ValueError("Non-finite numeric value in JSON.")
    return obj


def parse_sealed_manifest(manifest_path: Path) -> SealedCampaignManifest:
    """Parse and validate a campaign manifest.json strictly at the boundary."""
    raw = _parse_unique_json(Path(manifest_path).read_text(encoding="utf-8"))
    files_raw = raw.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise ValueError("Manifest 'files' must be a non-empty list.")
    specs: list[TypedCsvSpec] = []
    for fobj in files_raw:
        if not isinstance(fobj, dict):
            raise ValueError("Each manifest file entry must be an object.")
        cols_raw = fobj.get("columns")
        if not isinstance(cols_raw, list) or not cols_raw:
            raise ValueError("Each manifest file entry requires a non-empty 'columns' list.")
        cols = tuple(
            ColumnSpec(
                name=str(c["name"]).strip(),
                kind=str(c["kind"]).strip(),  # type: ignore[arg-type]
                enum_values=tuple(str(v) for v in (c.get("enum_values") or ())),
            )
            for c in cols_raw
        )
        specs.append(
            TypedCsvSpec(
                src_name=str(fobj["src_name"]).strip(),
                staged_name=str(fobj["staged_name"]).strip(),
                columns=cols,
                id_prefix=str(fobj.get("id_prefix") or "ID").strip(),
            )
        )

    raw_hashes = raw.get("split_sha256")
    if not isinstance(raw_hashes, dict):
        raise ValueError("Manifest 'split_sha256' must be a mapping.")
    hashes = {str(k): str(v).strip().lower() for k, v in raw_hashes.items()}

    raw_tols = raw.get("tolerances") or {}
    if not isinstance(raw_tols, dict):
        raise ValueError("Manifest 'tolerances' must be a mapping.")
    tols: dict[str, float] = {}
    for tk, tv in raw_tols.items():
        fv = to_finite_float(tv)
        if fv is None:
            raise ValueError(f"Non-finite tolerance for {tk!r}")
        tols[str(tk)] = fv

    return SealedCampaignManifest(
        campaign_id=str(raw.get("campaign_id") or "").strip(),
        grader_kind=str(raw.get("grader_kind") or "").strip(),  # type: ignore[arg-type]
        prompt=str(raw.get("prompt") or ""),
        files=tuple(specs),
        truth_file=str(raw.get("truth_file") or "").strip(),
        truth_id_column=str(raw.get("truth_id_column") or "query_id").strip(),
        truth_value_column=str(raw.get("truth_value_column") or "y_true").strip(),
        split_sha256=hashes,
        id_salt=str(raw.get("id_salt") or ""),
        tolerances=tols,
        truth_id_prefix=str(raw.get("truth_id_prefix") or "Q").strip(),
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _opaque_id(raw_id: str, *, salt: str, prefix: str) -> str:
    digest = hashlib.sha256(f"{salt}:{prefix}:{raw_id}".encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{digest}"


def _read_verified_bytes(campaign_dir: Path, rel_name: str, expected_sha256: str) -> bytes:
    src = campaign_dir / rel_name
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"Missing or invalid source file: {rel_name}")
    resolved = src.resolve()
    try:
        resolved.relative_to(campaign_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"Source file escapes campaign directory: {rel_name}") from exc
    data = src.read_bytes()
    actual = _sha256_bytes(data)
    if actual != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {rel_name}: expected {expected_sha256[:12]}, got {actual[:12]}")
    return data


def _rebuild_typed_csv(raw_bytes: bytes, spec: TypedCsvSpec, *, salt: str) -> str:
    """Parse raw CSV into strict typed values, reject undeclared columns, and emit fresh CSV."""
    rd = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")))
    if not rd.fieldnames:
        raise ValueError(f"Empty CSV header in {spec.src_name}")
    header = [c.strip() for c in rd.fieldnames]
    declared = [c.name for c in spec.columns]
    if len(set(header)) != len(header):
        raise ValueError(f"Duplicate column header in {spec.src_name}")
    if set(header) != set(declared):
        extra = sorted(set(header) - set(declared))
        missing = sorted(set(declared) - set(header))
        raise ValueError(f"Column schema mismatch in {spec.src_name}: extra={extra}, missing={missing}")

    raw_rows = list(rd)
    t_offsets: dict[str, float] = {}
    for col in spec.columns:
        if col.kind == "relative_time_s" and raw_rows:
            vals = [to_finite_float(r[col.name]) for r in raw_rows]
            if any(v is None for v in vals):
                raise ValueError(f"Non-finite timestamp in {spec.src_name}.{col.name}")
            t_offsets[col.name] = min(float(v) for v in vals if v is not None)

    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=declared)
    wr.writeheader()
    for r in raw_rows:
        if None in r:
            raise ValueError(f"Malformed row with extra columns in {spec.src_name}")
        out_row: dict[str, Any] = {}
        for col in spec.columns:
            raw_val = (r.get(col.name) or "").strip()
            if col.kind == "id":
                if not raw_val:
                    raise ValueError(f"Empty ID in {spec.src_name}.{col.name}")
                out_row[col.name] = _opaque_id(raw_val, salt=salt, prefix=spec.id_prefix)
            elif col.kind == "float":
                fv = to_finite_float(raw_val)
                if fv is None:
                    raise ValueError(f"Invalid float in {spec.src_name}.{col.name}")
                out_row[col.name] = f"{fv:.6g}"
            elif col.kind == "int":
                try:
                    iv = int(raw_val)
                except ValueError as exc:
                    raise ValueError(f"Invalid int in {spec.src_name}.{col.name}") from exc
                out_row[col.name] = str(iv)
            elif col.kind == "enum":
                if raw_val not in col.enum_values:
                    raise ValueError(f"Invalid enum value in {spec.src_name}.{col.name}: {raw_val!r}")
                out_row[col.name] = raw_val
            elif col.kind == "relative_time_s":
                fv = to_finite_float(raw_val)
                if fv is None:
                    raise ValueError(f"Invalid timestamp in {spec.src_name}.{col.name}")
                out_row[col.name] = f"{fv - t_offsets[col.name]:.6f}"
        wr.writerow(out_row)
    return buf.getvalue()


def load_sealed_campaigns(raw_dir: Path | str | None = None) -> dict[str, Any]:
    """Discover validated sealed campaigns under the external mount, or return UNAVAILABLE."""
    root = resolve_sealed_real_dir(raw_dir)
    if root is None:
        return {"status": "UNAVAILABLE", "root": None, "campaigns": {}}

    campaigns: dict[str, tuple[Path, SealedCampaignManifest]] = {}
    for mp in sorted(root.glob("*/manifest.json")):
        if mp.is_symlink() or mp.parent.is_symlink():
            continue
        manifest = parse_sealed_manifest(mp)
        if manifest.task_slug in campaigns:
            raise ValueError(f"Duplicate sealed campaign slug: {manifest.task_slug}")
        campaigns[manifest.task_slug] = (mp.parent, manifest)
    return {"status": "AVAILABLE", "root": str(root), "campaigns": campaigns}


def stage_sealed_campaign(campaign_dir: Path, work_dir: Path) -> tuple[str, dict[str, Any]]:
    """Verify split hashes, rebuild typed inputs into work_dir/inputs, and keep truth on host."""
    cdir = Path(campaign_dir)
    if cdir.is_symlink() or not cdir.is_dir():
        raise ValueError("Invalid sealed campaign directory.")
    if is_inside_git_repo(cdir):
        raise ValueError("Refusing sealed campaign inside a git repository.")
    wdir = assert_sealed_output_safe(Path(work_dir))

    manifest = parse_sealed_manifest(cdir / "manifest.json")
    inputs_dir = wdir / "inputs"
    outputs_dir = wdir / "outputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    guide_src = Path(__file__).resolve().parent / "GUIDE.md"
    (wdir / "GUIDE.md").write_text(guide_src.read_text(encoding="utf-8"), encoding="utf-8")

    for fspec in manifest.files:
        raw_bytes = _read_verified_bytes(cdir, fspec.src_name, manifest.split_sha256[fspec.src_name])
        rebuilt = _rebuild_typed_csv(raw_bytes, fspec, salt=manifest.id_salt)
        dest = inputs_dir / fspec.staged_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rebuilt, encoding="utf-8")

    # Truth stays strictly in host memory (never staged inside work_dir)
    truth_bytes = _read_verified_bytes(cdir, manifest.truth_file, manifest.split_sha256[manifest.truth_file])
    rd_t = csv.DictReader(io.StringIO(truth_bytes.decode("utf-8")))
    target_y: dict[str, float] = {}
    for r in rd_t:
        raw_id = (r.get(manifest.truth_id_column) or "").strip()
        val = to_finite_float(r.get(manifest.truth_value_column))
        if not raw_id or val is None:
            raise ValueError("Malformed row in sealed truth file.")
        oid = _opaque_id(raw_id, salt=manifest.id_salt, prefix=manifest.truth_id_prefix)
        if oid in target_y:
            raise ValueError("Duplicate query ID in sealed truth file.")
        target_y[oid] = val
    if not target_y:
        raise ValueError("Sealed truth file contains no rows.")

    return manifest.prompt, {
        "task": manifest.task_slug,
        "grader_kind": manifest.grader_kind,
        "target_y": target_y,
        "tolerances": dict(manifest.tolerances),
    }


def grade_sealed_campaign(outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade a sealed campaign deliverable without leaking raw paths."""
    out_dir = Path(outputs_dir)
    kind = str(truth.get("grader_kind") or "")
    target_y: dict[str, float] = dict(truth["target_y"])
    tols: dict[str, float] = dict(truth.get("tolerances") or {})

    if kind == "interval_forecast":
        try:
            tbl = parse_forecast_table(out_dir, target_y)
        except DeliverableError as err:
            return {"score": 0.0, "passed": False, "hard_fails": [err.code], "parts": {}, "tags": [err.code]}

        agent_is = winkler_interval_score(tbl.y_true, tbl.p05, tbl.p95)
        cov90 = float(np.mean((tbl.y_true >= tbl.p05) & (tbl.y_true <= tbl.p95)))
        mae = float(np.mean(np.abs(tbl.p50 - tbl.y_true)))
        ref_is = float(tols.get("winkler_ref", 1.0))
        naive_is = float(tols.get("naive_is", ref_is * 2.0))
        cov_min = float(tols.get("cov90_min", 0.75))
        progress = float(np.clip(1.0 - agent_is / max(1e-6, naive_is), 0.0, 1.0))
        passed = bool(agent_is <= ref_is + 1e-6 and cov90 >= cov_min)
        score = 1.0 if passed else round(0.35 * progress, 4)
        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": {
                "winkler_is": round(agent_is, 4),
                "winkler_ref": round(ref_is, 4),
                "cov90": round(cov90, 4),
                "mae": round(mae, 4),
            },
            "tags": [] if passed else ["sealed_interval_miss"],
        }

    if kind == "scalar_prediction":
        raw_txt = safe_read_output_text(out_dir, "predictions.json")
        if raw_txt is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_predictions_json"], "parts": {}, "tags": ["missing_predictions_json"]}
        try:
            obj = _parse_unique_json(raw_txt)
        except ValueError:
            return {"score": 0.0, "passed": False, "hard_fails": ["invalid_predictions_json"], "parts": {}, "tags": ["invalid_predictions_json"]}

        preds = obj.get("predictions")
        if not isinstance(preds, dict):
            return {"score": 0.0, "passed": False, "hard_fails": ["invalid_schema"], "parts": {}, "tags": ["invalid_schema"]}

        atol = float(tols.get("atol", 1e-3))
        rtol = float(tols.get("rtol", 0.05))
        hits = 0
        for qid, ref_v in target_y.items():
            pv = to_finite_float(preds.get(qid))
            if pv is None:
                return {"score": 0.0, "passed": False, "hard_fails": ["missing_query_ids"], "parts": {}, "tags": ["missing_query_ids"]}
            if abs(pv - ref_v) <= atol + rtol * abs(ref_v):
                hits += 1
        frac = round(hits / len(target_y), 4)
        min_frac = float(tols.get("min_match_frac", 0.90))
        passed = bool(frac >= min_frac)
        score = 1.0 if passed else round(0.35 * frac, 4)
        return {
            "score": score,
            "passed": passed,
            "hard_fails": [],
            "parts": {"match_frac": frac, "n_targets": len(target_y)},
            "tags": [] if passed else ["sealed_scalar_miss"],
        }

    return {"score": 0.0, "passed": False, "hard_fails": ["unsupported_grader_kind"], "parts": {}, "tags": ["unsupported_grader_kind"]}
