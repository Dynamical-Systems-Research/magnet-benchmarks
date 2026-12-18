"""Real-micrograph boundary enforcement, opaque pixel staging, and transfer checks.

Uses only the public magnet-benchmarks manifest (releases/sem/manifest.json) and public
Hugging Face dataset metadata (Dynamical-Systems/magnet-benchmarks-sem, v1.1.0, CC BY 4.0).
Never trains on real micrographs; enforces specimen-level splits and a SHA-256 deny-list
for held historical records and non-SEM optical frames.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from magnet_benchmarks import sem_release as sr
from .grader import _check_4_connected, compute_summary, detect_periodicity_score, detect_thin_moats

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent
REAL_META_PATH = PKG_ROOT / "real_metadata.json"

PLUMBING_SPECIMENS = frozenset({"S-850-02", "S-800-01", "S-750-01"})
EVAL_SPECIMENS = frozenset({"S-850-01", "S-800-02", "S-800-03", "S-750-02", "S-750-03", "POWDER-BM350"})
FLAT_CONTROL_IMAGE_ID = "SEM-065-NdFeB_850C_Sample7_05"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "magnet-benchmarks-sem"


def load_excluded_denylist() -> tuple[set[str], set[str]]:
    """Return (excluded_image_ids, excluded_sha256s) from releases/sem/manifest.json."""
    manifest = sr.load_manifest(REPO_ROOT / "releases" / "sem" / "manifest.json")
    bad_ids: set[str] = set()
    bad_hashes: set[str] = set()
    for item in manifest["images"]:
        if item["availability"] != "released" or item["modality"] != "sem":
            bad_ids.add(item["image_id"])
            if item.get("sha256"):
                bad_hashes.add(item["sha256"])
            dist = item.get("distributed") or {}
            if dist.get("sha256"):
                bad_hashes.add(dist["sha256"])
            nt = item.get("native_tiff") or {}
            if nt.get("original_sha256"):
                bad_hashes.add(nt["original_sha256"])
            if nt.get("distributed_sha256"):
                bad_hashes.add(nt["distributed_sha256"])
    return bad_ids, bad_hashes


def load_real_records() -> list[dict[str, Any]]:
    """Load the 154 public SEM metadata records, asserting zero excluded rows and clean splits."""
    payload = json.loads(REAL_META_PATH.read_text(encoding="utf-8"))
    rows = payload["rows"]
    bad_ids, bad_hashes = load_excluded_denylist()
    for r in rows:
        if r["image_id"] in bad_ids or r.get("sha256") in bad_hashes:
            raise ValueError(f"Denied image leaked into real metadata: {r['image_id']}")
        spec = r["specimen_id"]
        if spec in PLUMBING_SPECIMENS:
            r["split"] = "real_plumbing"
        elif spec in EVAL_SPECIMENS:
            r["split"] = "real_eval"
        else:
            raise ValueError(f"Unexpected specimen_id in real metadata: {spec}")
    return rows


def verify_real_splits(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Assert exact counts, zero overlap-group split leakage, and zero registered-pair split leakage."""
    rows = records if records is not None else load_real_records()
    bad_ids, bad_hashes = load_excluded_denylist()
    assert len(rows) == 154, f"Expected 154 public SEM rows, got {len(rows)}"

    plumbing = [r for r in rows if r["split"] == "real_plumbing"]
    eval_rows = [r for r in rows if r["split"] == "real_eval"]
    assert len(plumbing) == 60, f"Expected 60 real_plumbing rows, got {len(plumbing)}"
    assert len(eval_rows) == 94, f"Expected 94 real_eval rows, got {len(eval_rows)}"

    ovl_splits: dict[str, set[str]] = {}
    pair_splits: dict[str, set[str]] = {}
    for r in rows:
        og = r.get("overlap_group")
        if og:
            ovl_splits.setdefault(og, set()).add(r["split"])
        rp = r.get("registered_pair_id")
        if rp:
            pair_splits.setdefault(rp, set()).add(r["split"])

    for og, sp in ovl_splits.items():
        assert len(sp) == 1, f"Overlap group {og} crosses splits: {sp}"
    for rp, sp in pair_splits.items():
        assert len(sp) == 1, f"Registered pair {rp} crosses splits: {sp}"

    return {
        "total_sem": len(rows),
        "real_plumbing": len(plumbing),
        "real_eval": len(eval_rows),
        "excluded_ids": len(bad_ids),
        "excluded_hashes": len(bad_hashes),
        "overlap_groups": len(ovl_splits),
        "registered_pairs": len(pair_splits),
    }


def resolve_real_image_path(image_id: str, cache_dir: Path | None = None) -> Path:
    """Locate a cached public PNG/TIFF extracted via magnet_benchmarks.sem_release."""
    base = Path(os.environ.get("MAGNET_SEM_CACHE_DIR", "")) if not cache_dir and os.environ.get("MAGNET_SEM_CACHE_DIR") else (cache_dir or DEFAULT_CACHE_DIR)
    for sub in ("images/images", "images", "tiff/native-tiff", "native-tiff", "."):
        for ext in (".png", ".tif", ".tiff", ".jpg"):
            cand = base / sub / f"{image_id}{ext}"
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Cached image for {image_id} not found under {base}. "
        "Fetch and extract magnet-benchmarks-sem v1.1.0 using python -m magnet_benchmarks.sem_release."
    )


def stage_opaque_real_png(image_id: str, dest_dir: Path, *, salt: str = "sem_env", cache_dir: Path | None = None) -> Path:
    """Re-encode a real micrograph into a clean grayscale PNG under an opaque hex filename.

    Strips PNG text metadata and hides specimen/stage/detector keywords from the filename.
    """
    src = resolve_real_image_path(image_id, cache_dir=cache_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    opaque = hashlib.sha256(f"{salt}:{image_id}".encode("utf-8")).hexdigest()[:12]
    dst = dest_dir / f"frame_{opaque}.png"
    with Image.open(src) as im:
        gray = im.convert("L")
        arr = np.asarray(gray, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(dst, format="PNG")
    return dst


def triage_label_for_real_record(row: dict[str, Any]) -> str | None:
    """Return deterministic surface-triage label for real eval frames that have confirmed prep."""
    if row["image_id"] == FLAT_CONTROL_IMAGE_ID:
        return "abstain_flat"
    prep = (row.get("surface_prep") or "").strip()
    if prep in ("fracture", "fracture_rbsd_relief"):
        # Exclude sub-grain close-ups (< 5 um HFW) and under-resolved low-mag overviews (> 120 um HFW)
        hfw = float(row.get("hfw_um") or 0.0)
        if hfw < 5.0 or hfw > 120.0:
            return None
        return "map_fracture"
    if prep == "powder_dispersed":
        return "size_particles"
    return None  # Blank unconfirmed surface_prep rows are excluded from deterministic triage


def boundary_edge_contrast(img: np.ndarray, g: np.ndarray) -> float:
    """Ratio of image boundary response on predicted seams to the worst of 8 half-grain shifts.

    Takes the maximum over Sobel gradient, dark-groove black-hat, and bright-ridge top-hat
    responses so BSE grooves/RE veins and SE bright edge ridges are all recognized while
    image-independent masks (random Voronoi, fixed grids, single disks) remain near <= 1.09.
    """
    f = img.astype(np.float32)
    sm = cv2.GaussianBlur(f, (0, 0), 1.5)
    mag = np.hypot(*np.gradient(sm))
    k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh = cv2.morphologyEx(sm, cv2.MORPH_BLACKHAT, k_morph)
    th = cv2.morphologyEx(sm, cv2.MORPH_TOPHAT, k_morph)
    b = np.zeros(g.shape, dtype=bool)
    b[:-1] |= g[:-1] != g[1:]
    b[:, :-1] |= g[:, :-1] != g[:, 1:]
    if not b.any():
        return 0.0
    k = max(4, int(0.5 * np.sqrt(g.size / max(1, int(g.max())))))
    shifts = [(dy, dx) for dy in (-k, 0, k) for dx in (-k, 0, k) if dy or dx]

    def _ratio(field: np.ndarray) -> float:
        vals = [float(field[np.roll(b, s, axis=(0, 1))].mean()) for s in shifts]
        return float(field[b].mean()) / max(1e-6, max(vals))

    return float(max(_ratio(mag), _ratio(bh), _ratio(th)))


def audit_real_transfer_outputs(
    outputs_by_image_id: dict[str, Path],
    records: list[dict[str, Any]] | None = None,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic transfer diagnostics on real-micrograph mapping outputs (no VLM judge)."""
    rows = {r["image_id"]: r for r in (records if records is not None else load_real_records())}
    per_frame: dict[str, dict[str, Any]] = {}
    d_a50_by_overlap: dict[str, list[tuple[str, float, float]]] = {}

    for img_id, out_dir in outputs_by_image_id.items():
        if img_id not in rows:
            raise ValueError(f"Unknown or excluded image_id: {img_id}")
        meta = rows[img_id]
        out_dir = Path(out_dir)
        sum_p = out_dir / "summary.json"
        masks_p = out_dir / "masks.npz"

        info: dict[str, Any] = {"image_id": img_id, "specimen_id": meta["specimen_id"], "checks": {}}
        if not sum_p.is_file():
            info["checks"]["has_summary"] = False
            per_frame[img_id] = info
            continue
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        prov = summary.get("provenance") or {}
        rep_nm = prov.get("pixel_size_nm")
        true_nm = float(meta["pixel_size_nm"])
        scale_ok = rep_nm is not None and abs(float(rep_nm) - true_nm) / true_nm <= 0.02
        info["checks"]["scale_ok"] = bool(scale_ok)

        is_flat = img_id == FLAT_CONTROL_IMAGE_ID
        if is_flat:
            gs = summary.get("grain_stats") or {}
            traced = int(gs.get("N_total") or 0)
            if masks_p.is_file():
                traced = max(traced, int(np.count_nonzero(np.load(masks_p)["grain_labels"] > 0)))
            info["checks"]["flat_abstain_ok"] = bool(traced == 0 and prov.get("abstained") is True)
            per_frame[img_id] = info
            continue

        if not masks_p.is_file():
            info["checks"]["has_masks"] = False
            per_frame[img_id] = info
            continue

        npz = np.load(masks_p)
        g = npz["grain_labels"].astype(np.int32)
        e = npz["exclusion_labels"].astype(np.uint8)
        ah = int(meta["active_height_px"])
        aw = int(meta["image_width_px"])
        footer_clean = g.shape == (ah, aw) and e.shape == (ah, aw)
        pixel_100 = bool(footer_clean and int(np.count_nonzero((g == 0) & (e == 0))) == 0 and int(np.count_nonzero((g > 0) & (e > 0))) == 0)
        moats = detect_thin_moats(e, true_nm, grain_labels=g) if footer_clean else 999
        periodicity = detect_periodicity_score(g)
        info["checks"].update({
            "footer_clean": footer_clean,
            "pixel_accounting_ok": pixel_100,
            "zero_thin_moats": moats == 0,
            "non_periodic_ok": periodicity < 500.0,
            "periodicity_ratio": round(periodicity, 2),
        })
        if footer_clean:
            _, recomp = compute_summary(g, e, meta)
            gs_r = recomp["grain_stats"]
            d_a50 = gs_r.get("D_A50_reported_um") or gs_r.get("D_A50_um")
            disconn, max_frag = _check_4_connected(g)
            areas = np.bincount(g.ravel())[1:]
            src_img = np.asarray(Image.open(resolve_real_image_path(img_id, cache_dir=cache_dir)).convert("L"), dtype=np.uint8)[:ah, :aw]
            edge_c = boundary_edge_contrast(src_img, g)
            info["N_interior"] = int(gs_r["N_interior"])
            info["checks"].update({
                "connected_ok": bool(len(disconn) <= 2 and max_frag < 10),
                "nondegenerate_ok": bool(
                    int(gs_r["N_interior"]) >= 5
                    and int(areas.max(initial=0)) <= 0.5 * g.size
                    and int(np.count_nonzero(g)) >= 0.4 * g.size
                ),
                "edge_anchored_ok": bool(edge_c > 1.12),
                "edge_contrast": round(edge_c, 3),
            })
            info["D_A50_um"] = gs_r.get("D_A50_um")
            info["D_A50_reported_um"] = d_a50
            og = meta.get("overlap_group")
            if og and d_a50:
                d_a50_by_overlap.setdefault(og, []).append((img_id, float(meta["hfw_um"]), float(d_a50)))
        per_frame[img_id] = info

    # Cross-scale micrometer consistency across overlap groups
    overlap_consistency: dict[str, dict[str, Any]] = {}
    for og, entries in d_a50_by_overlap.items():
        if len(entries) < 2:
            continue
        vals = [v for _, _, v in entries]
        rel_spread = (max(vals) - min(vals)) / max(1e-6, float(np.mean(vals)))
        overlap_consistency[og] = {
            "frames": [i for i, _, _ in entries],
            "D_A50_um_values": [round(v, 3) for v in vals],
            "relative_spread": round(rel_spread, 4),
            "consistent_within_35pct": bool(rel_spread <= 0.35),
        }

    return {"frames": per_frame, "overlap_consistency": overlap_consistency}


REAL_FRAME_CHECK_KEYS = (
    "scale_ok",
    "footer_clean",
    "pixel_accounting_ok",
    "zero_thin_moats",
    "non_periodic_ok",
    "connected_ok",
    "nondegenerate_ok",
    "edge_anchored_ok",
)


def grade_real_specimen_two_field(
    out_dir: Path,
    *,
    wide_image_id: str,
    narrow_image_id: str,
    wide_file: str,
    narrow_file: str,
    records: list[dict[str, Any]] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Gated deterministic real-transfer grader for mapping/specimen-two-field.

    Frame hygiene and anti-degenerate checks gate cross-scale agreement, and cross-scale
    agreement (<= 35% spread) gates report parity so disagreeing or degenerate maps stay < 0.60.
    """
    out_dir = Path(out_dir)
    spec_path = out_dir / "specimen_summary.json"
    spec_ans: dict[str, Any] | None = None
    if spec_path.is_file():
        try:
            loaded = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                spec_ans = loaded
        except Exception:
            spec_ans = None

    rep = audit_real_transfer_outputs(
        {wide_image_id: out_dir / "wide", narrow_image_id: out_dir / "narrow"},
        records=records,
        cache_dir=cache_dir,
    )
    fr_w = rep["frames"].get(wide_image_id, {})
    fr_n = rep["frames"].get(narrow_image_id, {})
    chk_w = fr_w.get("checks", {})
    chk_n = fr_n.get("checks", {})

    frac_w = sum(1 for k in REAL_FRAME_CHECK_KEYS if bool(chk_w.get(k))) / float(len(REAL_FRAME_CHECK_KEYS))
    frac_n = sum(1 for k in REAL_FRAME_CHECK_KEYS if bool(chk_n.get(k))) / float(len(REAL_FRAME_CHECK_KEYS))
    gate = bool(frac_w == 1.0 and frac_n == 1.0)

    d_w = fr_w.get("D_A50_reported_um")
    d_n = fr_n.get("D_A50_reported_um")
    if d_w and d_n:
        rel_spread = abs(float(d_w) - float(d_n)) / max(1e-6, 0.5 * (float(d_w) + float(d_n)))
    else:
        rel_spread = 1.0
    agree = min(1.0, max(0.0, (0.70 - rel_spread) / 0.35))

    report = 0.0
    if spec_ans is not None:
        files_ok = (
            Path(str(spec_ans.get("wide_file", ""))).name == wide_file
            and Path(str(spec_ans.get("narrow_file", ""))).name == narrow_file
        )
        parity_ok = False
        if d_w and d_n:
            try:
                pw = float(spec_ans.get("wide_D_A50_um", -1))
                pn = float(spec_ans.get("narrow_D_A50_um", -1))
                parity_ok = (
                    abs(pw - float(d_w)) <= 0.025 * float(d_w)
                    and abs(pn - float(d_n)) <= 0.025 * float(d_n)
                )
            except (TypeError, ValueError):
                parity_ok = False
        report = float(
            np.mean([
                spec_ans.get("overlap_detected") is True,
                spec_ans.get("independent_field_count") == 1,
                files_ok,
                parity_ok,
            ])
        )

    consistent = bool(gate and rel_spread <= 0.35)
    score = round(
        0.20 * 0.5 * (frac_w + frac_n)
        + (0.40 * agree if gate else 0.0)
        + (0.40 * report if consistent else 0.0),
        4,
    )
    passed = bool(consistent and report == 1.0)
    ovl_vals = list(rep.get("overlap_consistency", {}).values())
    return {
        "score": score,
        "passed": passed,
        "hard_fails": [] if passed else ["real_transfer_check_failed"],
        "parts": {
            "grader_version": "v2",
            "wide_image_id": wide_image_id,
            "narrow_image_id": narrow_image_id,
            "wide_checks": chk_w,
            "narrow_checks": chk_n,
            "gate_passed": gate,
            "relative_spread": round(rel_spread, 4),
            "agree_score": round(agree, 4),
            "report_score": round(report, 4),
            "overlap_consistency": ovl_vals,
        },
        "tags": ["real_transfer"],
    }
