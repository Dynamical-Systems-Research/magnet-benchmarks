"""External manifest-driven ingest contract for held-out real datasets outside git.

Loads campaigns strictly from INVESTIGATION_ENV_SEALED_REAL_DIR (returning UNAVAILABLE
when unset), verifies SHA-256 split digests, rebuilds staged CSVs from typed columns,
keeps ground truth in host memory, and blocks sealed paths inside git repositories.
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
from typing import Any, Literal, get_args

import numpy as np

from rollout_core.sandbox import safe_read_output_text

from .grader import DeliverableError, contains_non_finite, parse_forecast_table, to_finite_float
from .real import winkler_interval_score

GraderKind = Literal["interval_forecast", "scalar_prediction"]
ColumnKind = Literal["id", "float", "int", "enum", "relative_time_s"]

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VALID_GRADERS = get_args(GraderKind)
_VALID_COL_KINDS = get_args(ColumnKind)


def is_inside_git_repo(path: Path) -> bool:
    """Return True if path sits inside this repository or any non-home ancestor containing .git."""
    cur = Path(path).resolve()
    repo_root = Path(__file__).resolve().parents[1].resolve()
    home = Path.home().resolve()
    if cur == repo_root or repo_root in cur.parents or cur == home:
        return True
    return any((p / ".git").exists() for p in (cur, *cur.parents) if p != home)


def assert_sealed_output_safe(path: Path) -> Path:
    """Refuse symlinked or in-repository sealed paths."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing symlinked sealed path: {p}")
    if is_inside_git_repo(p):
        raise ValueError(f"Refusing sealed path inside a git repository: {p}")
    return p


def resolve_sealed_real_dir(raw_dir: Path | str | None = None) -> Path | None:
    """Resolve and validate the external sealed-campaign root, or return None if unset."""
    raw = str(raw_dir).strip() if raw_dir is not None else os.environ.get("INVESTIGATION_ENV_SEALED_REAL_DIR", "").strip()
    if not raw:
        return None
    p = assert_sealed_output_safe(Path(raw))
    if not p.is_dir():
        raise FileNotFoundError("Configured sealed real directory does not exist.")
    return p.resolve()


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: ColumnKind
    enum_values: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or self.kind not in _VALID_COL_KINDS:
            raise ValueError(f"Invalid column spec: {self.name!r} ({self.kind!r})")
        if self.kind == "enum" and not self.enum_values:
            raise ValueError(f"Enum column {self.name!r} requires enum_values.")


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
                raise ValueError(f"Invalid relative CSV path: {nm!r}")
        if not self.columns:
            raise ValueError(f"CSV spec {self.src_name!r} requires columns.")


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
        if not _SLUG_RE.match(self.campaign_id) or self.grader_kind not in _VALID_GRADERS:
            raise ValueError(f"Invalid campaign header: {self.campaign_id!r} / {self.grader_kind!r}")
        if not self.prompt.strip() or not self.files or len(self.id_salt) < 8:
            raise ValueError("Manifest requires prompt, files, and id_salt (>= 8 chars).")
        tf = Path(self.truth_file)
        if not self.truth_file or tf.is_absolute() or ".." in tf.parts:
            raise ValueError(f"Invalid truth_file path: {self.truth_file!r}")
        if any(f.src_name == self.truth_file for f in self.files):
            raise ValueError("Manifest truth_file must not also appear in staged files.")
        if len({f.staged_name for f in self.files}) != len(self.files):
            raise ValueError("Duplicate staged_name in manifest files.")
        missing = ({f.src_name for f in self.files} | {self.truth_file}) - set(self.split_sha256)
        if missing:
            raise ValueError(f"Manifest split_sha256 missing files: {sorted(missing)}")

    @property
    def task_slug(self) -> str:
        return f"sealed/{self.campaign_id}"


def _parse_unique_json(raw_text: str) -> dict[str, Any]:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    obj = json.loads(raw_text, object_pairs_hook=_no_dups)
    if not isinstance(obj, dict) or contains_non_finite(obj):
        raise ValueError("Expected finite JSON object.")
    return obj


def _opaque_id(raw_id: str, *, salt: str, prefix: str) -> str:
    return f"{prefix}-{hashlib.sha256(f'{salt}:{prefix}:{raw_id}'.encode('utf-8')).hexdigest()[:8]}"


def _fail(code: str) -> dict[str, Any]:
    return {"score": 0.0, "passed": False, "hard_fails": [code], "parts": {}, "tags": [code]}


def parse_sealed_manifest(manifest_path: Path) -> SealedCampaignManifest:
    """Parse and validate a campaign manifest.json strictly at the boundary."""
    raw = _parse_unique_json(Path(manifest_path).read_text(encoding="utf-8"))
    files_raw = raw.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise ValueError("Manifest 'files' must be a non-empty list.")
    specs = tuple(
        TypedCsvSpec(
            src_name=str(f["src_name"]).strip(),
            staged_name=str(f["staged_name"]).strip(),
            id_prefix=str(f.get("id_prefix") or "ID").strip(),
            columns=tuple(
                ColumnSpec(
                    name=str(c["name"]).strip(),
                    kind=str(c["kind"]).strip(),  # type: ignore[arg-type]
                    enum_values=tuple(str(v) for v in (c.get("enum_values") or ())),
                )
                for c in f["columns"]
            ),
        )
        for f in files_raw
    )
    raw_hashes = raw.get("split_sha256")
    raw_tols = raw.get("tolerances") or {}
    if not isinstance(raw_hashes, dict) or not isinstance(raw_tols, dict):
        raise ValueError("Manifest split_sha256 and tolerances must be mappings.")
    tols: dict[str, float] = {}
    for tk, tv in raw_tols.items():
        fv = to_finite_float(tv)
        if fv is None:
            raise ValueError(f"Non-finite tolerance: {tk!r}")
        tols[str(tk)] = fv

    return SealedCampaignManifest(
        campaign_id=str(raw.get("campaign_id") or "").strip(),
        grader_kind=str(raw.get("grader_kind") or "").strip(),  # type: ignore[arg-type]
        prompt=str(raw.get("prompt") or ""),
        files=specs,
        truth_file=str(raw.get("truth_file") or "").strip(),
        truth_id_column=str(raw.get("truth_id_column") or "query_id").strip(),
        truth_value_column=str(raw.get("truth_value_column") or "y_true").strip(),
        split_sha256={str(k): str(v).strip().lower() for k, v in raw_hashes.items()},
        id_salt=str(raw.get("id_salt") or ""),
        tolerances=tols,
        truth_id_prefix=str(raw.get("truth_id_prefix") or "Q").strip(),
    )


def _read_verified_bytes(campaign_dir: Path, rel_name: str, expected_sha256: str) -> bytes:
    src = campaign_dir / rel_name
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"Missing or invalid source file: {rel_name}")
    src.resolve().relative_to(campaign_dir.resolve())
    data = src.read_bytes()
    actual = hashlib.sha256(data).hexdigest().lower()
    if actual != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {rel_name}: expected {expected_sha256[:12]}, got {actual[:12]}")
    return data


def _rebuild_typed_csv(raw_bytes: bytes, spec: TypedCsvSpec, *, salt: str) -> str:
    """Parse raw CSV into strict typed values, reject undeclared columns, and emit fresh CSV."""
    rd = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")))
    header = [c.strip() for c in (rd.fieldnames or [])]
    declared = [c.name for c in spec.columns]
    if not header or len(set(header)) != len(header) or set(header) != set(declared):
        raise ValueError(f"Column schema mismatch in {spec.src_name}")

    rows = list(rd)
    t_offsets: dict[str, float] = {}
    for col in spec.columns:
        if col.kind == "relative_time_s" and rows:
            vals = [to_finite_float(r[col.name]) for r in rows]
            if any(v is None for v in vals):
                raise ValueError(f"Non-finite timestamp in {spec.src_name}.{col.name}")
            t_offsets[col.name] = min(float(v) for v in vals if v is not None)

    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=declared)
    wr.writeheader()
    for r in rows:
        if None in r:
            raise ValueError(f"Extra columns in {spec.src_name}")
        out: dict[str, str] = {}
        for col in spec.columns:
            raw_v = (r.get(col.name) or "").strip()
            if col.kind == "id":
                if not raw_v:
                    raise ValueError(f"Empty ID in {spec.src_name}.{col.name}")
                out[col.name] = _opaque_id(raw_v, salt=salt, prefix=spec.id_prefix)
            elif col.kind == "float":
                fv = to_finite_float(raw_v)
                if fv is None:
                    raise ValueError(f"Invalid float in {spec.src_name}.{col.name}")
                out[col.name] = f"{fv:.6g}"
            elif col.kind == "int":
                out[col.name] = str(int(raw_v))
            elif col.kind == "enum":
                if raw_v not in col.enum_values:
                    raise ValueError(f"Invalid enum value in {spec.src_name}.{col.name}: {raw_v!r}")
                out[col.name] = raw_v
            else:  # relative_time_s
                fv = to_finite_float(raw_v)
                if fv is None:
                    raise ValueError(f"Invalid timestamp in {spec.src_name}.{col.name}")
                out[col.name] = f"{fv - t_offsets[col.name]:.6f}"
        wr.writerow(out)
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
    cdir = assert_sealed_output_safe(Path(campaign_dir))
    if not cdir.is_dir():
        raise ValueError("Invalid sealed campaign directory.")
    wdir = assert_sealed_output_safe(Path(work_dir))

    manifest = parse_sealed_manifest(cdir / "manifest.json")
    inputs_dir, outputs_dir = wdir / "inputs", wdir / "outputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (wdir / "GUIDE.md").write_text((Path(__file__).resolve().parent / "GUIDE.md").read_text(encoding="utf-8"), encoding="utf-8")

    for fspec in manifest.files:
        raw_bytes = _read_verified_bytes(cdir, fspec.src_name, manifest.split_sha256[fspec.src_name])
        dest = inputs_dir / fspec.staged_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_rebuild_typed_csv(raw_bytes, fspec, salt=manifest.id_salt), encoding="utf-8")

    truth_bytes = _read_verified_bytes(cdir, manifest.truth_file, manifest.split_sha256[manifest.truth_file])
    target_y: dict[str, float] = {}
    for r in csv.DictReader(io.StringIO(truth_bytes.decode("utf-8"))):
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
            return _fail(err.code)

        agent_is = winkler_interval_score(tbl.y_true, tbl.p05, tbl.p95)
        cov90 = float(np.mean((tbl.y_true >= tbl.p05) & (tbl.y_true <= tbl.p95)))
        mae = float(np.mean(np.abs(tbl.p50 - tbl.y_true)))
        ref_is = float(tols.get("winkler_ref", 1.0))
        naive_is = float(tols.get("naive_is", ref_is * 2.0))
        progress = float(np.clip(1.0 - agent_is / max(1e-6, naive_is), 0.0, 1.0))
        passed = bool(agent_is <= ref_is + 1e-6 and cov90 >= float(tols.get("cov90_min", 0.75)))
        return {
            "score": 1.0 if passed else round(0.35 * progress, 4),
            "passed": passed,
            "hard_fails": [],
            "parts": {"winkler_is": round(agent_is, 4), "winkler_ref": round(ref_is, 4), "cov90": round(cov90, 4), "mae": round(mae, 4)},
            "tags": [] if passed else ["sealed_interval_miss"],
        }

    if kind == "scalar_prediction":
        raw_txt = safe_read_output_text(out_dir, "predictions.json")
        if raw_txt is None:
            return _fail("missing_predictions_json")
        try:
            preds = _parse_unique_json(raw_txt).get("predictions")
        except ValueError:
            return _fail("invalid_predictions_json")
        if not isinstance(preds, dict):
            return _fail("invalid_schema")

        atol, rtol = float(tols.get("atol", 1e-3)), float(tols.get("rtol", 0.05))
        hits = 0
        for qid, ref_v in target_y.items():
            pv = to_finite_float(preds.get(qid))
            if pv is None:
                return _fail("missing_query_ids")
            if abs(pv - ref_v) <= atol + rtol * abs(ref_v):
                hits += 1
        frac = round(hits / len(target_y), 4)
        passed = bool(frac >= float(tols.get("min_match_frac", 0.90)))
        return {
            "score": 1.0 if passed else round(0.35 * frac, 4),
            "passed": passed,
            "hard_fails": [],
            "parts": {"match_frac": frac, "n_targets": len(target_y)},
            "tags": [] if passed else ["sealed_scalar_miss"],
        }

    return _fail("unsupported_grader_kind")
