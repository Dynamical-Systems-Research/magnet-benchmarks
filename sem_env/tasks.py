"""Catalog of 28 deterministically graded SEM characterization tasks across 6 families.

Simple lowercase naming convention: <family>/<verb-object>.
Every task supports open synthetic styles A and B plus externally loaded sealed style C.
Tasks flagged real_supported=True also build evaluation instances from the public
Dynamical-Systems/magnet-benchmarks-sem dataset via eval_real.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .eval_real import (
    FLAT_CONTROL_IMAGE_ID,
    REAL_EVAL_TWO_FIELD_PAIRS_V1,
    audit_real_transfer_outputs,
    grade_real_specimen_two_field,
    load_real_records,
    stage_opaque_real_png,
    triage_label_for_real_record,
)
from .generator.corruptions import (
    REPORT_FAULT_CODES,
    build_adjacency,
    corrupt_exclusions,
    corrupt_merge_neighbors,
    corrupt_periodic_lattice,
    corrupt_report_bundle,
    corrupt_split_facets,
    permute_label_ids,
    render_numbered_overlay,
)
from .generator.fracture_world import (
    EXCL_AMBIGUOUS_CLEAVAGE,
    EXCL_PULLOUT_SOCKET,
    EXCL_VOID_PORE,
    clean_cropped_masks,
    create_fracture_world,
    render_view,
)
from .generator.powder_world import render_powder_view
from .grader import (
    CANONICAL_CSV_COLS,
    compute_summary,
    evaluate_hilliard_lines,
    export_canonical_bundle,
    grade_abstain,
    grade_fields,
    grade_id_groups,
    grade_id_set,
    grade_labels,
    grade_mask_bundle,
    grade_repair,
)


@dataclass(frozen=True)
class TaskSpec:
    slug: str
    family: str
    tier: str  # short | medium | long
    capability_tier: str  # prerequisite | skill | job
    turn_cap: int
    real_supported: bool
    summary: str


TASK_SPECS: dict[str, TaskSpec] = {
    # Family 1: intake (5)
    "intake/read-data-bar": TaskSpec("intake/read-data-bar", "intake", "short", "prerequisite", 30, True, "Read detector, voltage, field width, pixel scale, and active crop height from burned-in bar."),
    "intake/catch-metadata-conflict": TaskSpec("intake/catch-metadata-conflict", "intake", "short", "prerequisite", 40, False, "Cross-check 4 operator metadata files against burned-in data bars and correct conflicts."),
    "intake/triage-surface": TaskSpec("intake/triage-surface", "intake", "medium", "prerequisite", 45, True, "Classify 8 micrographs into fracture mapping, flat abstention, powder sizing, or unusable."),
    "intake/find-overlapping-fields": TaskSpec("intake/find-overlapping-fields", "intake", "medium", "prerequisite", 60, True, "Partition 6 specimen views into spatial overlap groups and count independent fields."),
    "intake/register-detector-pair": TaskSpec("intake/register-detector-pair", "intake", "short", "prerequisite", 45, False, "Register shifted secondary and backscatter views while ignoring identical footers."),
    # Family 2: seam (5)
    "seam/facet-or-boundary": TaskSpec("seam/facet-or-boundary", "seam", "medium", "skill", 45, False, "Classify 12 adjacent region seams as single-crystal facet merge or true grain boundary."),
    "seam/cleavage-or-shatter": TaskSpec("seam/cleavage-or-shatter", "seam", "medium", "skill", 45, False, "Distinguish 8 single-grain river-mark cleavage patches from multi-grain shatter."),
    "seam/pocket-or-droplet": TaskSpec("seam/pocket-or-droplet", "seam", "medium", "skill", 45, False, "Classify 12 bright features as triple-junction pocket, intragranular droplet, or boundary vein."),
    "seam/socket-or-dark-face": TaskSpec("seam/socket-or-dark-face", "seam", "medium", "skill", 45, False, "Classify 10 dark regions as interior socket, edge socket, dark tilted crystal face, or pore."),
    "seam/particle-or-agglomerate": TaskSpec("seam/particle-or-agglomerate", "seam", "medium", "skill", 45, False, "Classify powder outlines as single particle or agglomerate and compute single-body stats."),
    # Family 3: measure (3)
    "measure/count-line-intercepts": TaskSpec("measure/count-line-intercepts", "measure", "medium", "skill", 60, False, "Count raw grain-boundary crossings and excluded spans along 6 calibrated lines with no mask."),
    "measure/size-distribution": TaskSpec("measure/size-distribution", "measure", "short", "prerequisite", 40, False, "Compute canonical grain table and 14 summary metrics including elliptical +-2 px sensitivity."),
    "measure/narrow-field-weighting": TaskSpec("measure/narrow-field-weighting", "measure", "short", "prerequisite", 30, False, "Determine narrow-field edge-weighting trigger and compute raw vs edge-weighted area median."),
    # Family 4: critique (7)
    "critique/find-split-grains": TaskSpec("critique/find-split-grains", "critique", "medium", "skill", 60, False, "Identify region-ID merge groups for facet-split crystals while leaving true neighbors split."),
    "critique/find-merged-grains": TaskSpec("critique/find-merged-grains", "critique", "medium", "skill", 60, False, "Identify over-merged region IDs spanning recessed troughs or bright intergranular veins."),
    "critique/find-bad-exclusions": TaskSpec("critique/find-bad-exclusions", "critique", "medium", "skill", 60, False, "Identify (region_id, issue) faults across pores, sockets, pockets, dark faces, and moats."),
    "critique/fine-grains-or-facet-split": TaskSpec("critique/fine-grains-or-facet-split", "critique", "medium", "skill", 60, False, "Visually separate authentic fine-grained compacts from facet-split collapse under nominal bounds."),
    "critique/accept-or-reject": TaskSpec("critique/accept-or-reject", "critique", "medium", "skill", 60, False, "Accept clean maps and reject periodic grids, wrong-field maps, footer leaks, and gross errors."),
    "critique/check-report-consistency": TaskSpec("critique/check-report-consistency", "critique", "short", "skill", 45, False, "Detect planted schema, parity, pixel-accounting, stereology, and prose contradiction faults."),
    "critique/full-review": TaskSpec("critique/full-review", "critique", "long", "job", 120, False, "Run a complete independent verification audit over a candidate bundle."),
    # Family 5: mapping (5)
    "mapping/abstain-on-flat-control": TaskSpec("mapping/abstain-on-flat-control", "mapping", "long", "prerequisite", 80, True, "Recognize an unetched flat control and emit a clean zero-grain abstention bundle."),
    "mapping/fracture-clean": TaskSpec("mapping/fracture-clean", "mapping", "long", "job", 150, False, "Produce a pixel-anchored 4-file grain map on a clean faceted fracture surface."),
    "mapping/fracture-mixed": TaskSpec("mapping/fracture-mixed", "mapping", "long", "job", 150, False, "Produce a pixel-anchored 4-file grain map on a full mixed-feature fracture surface."),
    "mapping/fracture-detector-pair": TaskSpec("mapping/fracture-detector-pair", "mapping", "long", "job", 180, False, "Register shifted SE and BSE micrographs and produce a fused 4-file grain map."),
    "mapping/specimen-two-field": TaskSpec("mapping/specimen-two-field", "mapping", "long", "job", 180, True, "Map overlapping wide and narrow magnifications of one specimen and verify cross-scale consistency."),
    # Family 6: repair (3)
    "repair/apply-critique": TaskSpec("repair/apply-critique", "repair", "medium", "job", 80, False, "Apply true merge/split critiques while rejecting planted false peer critiques."),
    "repair/fix-exclusions": TaskSpec("repair/fix-exclusions", "repair", "medium", "job", 80, False, "Apply true exclusion fixes while rejecting planted false exclusion critiques."),
    "repair/second-pass-unprompted": TaskSpec("repair/second-pass-unprompted", "repair", "long", "job", 120, False, "Independently audit and repair a flawed first-pass grain map without a critique note."),
}

ALL_TASK_SLUGS = list(TASK_SPECS.keys())


def _tier_slugs(*names: str) -> list[str]:
    return [s for s, t in TASK_SPECS.items() if t.capability_tier in names]


TASK_PRESETS: dict[str, list[str]] = {
    "all": ALL_TASK_SLUGS,
    "core": _tier_slugs("job", "skill"),
    "job": _tier_slugs("job"),
    "skill": _tier_slugs("skill"),
    "prereq": _tier_slugs("prerequisite"),
}

# Identical visible instruction across all four mapping tasks so models cannot shortcut abstention
UNIFIED_MAPPING_PROMPT = (
    "Inspect the raw micrograph(s) in inputs/ following GUIDE.md. "
    "Verify calibration and active crop height from the burned-in data bar (and register paired images if two detectors are provided). "
    "If the surface is flat and unetched without resolvable matrix grain walls, abstain cleanly with zero grains by writing canonical outputs/summary.json "
    "(with provenance.abstained=true, surface_class='flat_unetched', and 100% of active pixels in excluded_breakdown_px.unmeasurable). "
    "Otherwise produce a pixel-anchored whole-grain segmentation bundle in outputs/ containing masks.npz (grain_labels, exclusion_labels), "
    "grains.csv, summary.json, and audit_plate.png with 100% active-ROI pixel accounting, zero thin carved moats, and exact table-to-summary parity."
)


def _save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def _opaque_name(seed: int, idx: int, ext: str = "png") -> str:
    h = hashlib.sha256(f"{seed}:{idx}".encode("utf-8")).hexdigest()[:10]
    return f"img_{h}.{ext}"


def _read_answer_json(outputs_dir: Path, filename: str = "answer.json") -> dict[str, Any] | None:
    p = Path(outputs_dir) / filename
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _make_standard_lines(w: int, h: int) -> list[dict[str, Any]]:
    return [
        {"id": "H1", "x0": int(0.05 * w), "y0": int(0.25 * h), "x1": int(0.95 * w), "y1": int(0.25 * h)},
        {"id": "H2", "x0": int(0.05 * w), "y0": int(0.50 * h), "x1": int(0.95 * w), "y1": int(0.50 * h)},
        {"id": "H3", "x0": int(0.05 * w), "y0": int(0.75 * h), "x1": int(0.95 * w), "y1": int(0.75 * h)},
        {"id": "V1", "x0": int(0.25 * w), "y0": int(0.05 * h), "x1": int(0.25 * w), "y1": int(0.95 * h)},
        {"id": "V2", "x0": int(0.50 * w), "y0": int(0.05 * h), "x1": int(0.50 * w), "y1": int(0.95 * h)},
        {"id": "V3", "x0": int(0.75 * w), "y0": int(0.05 * h), "x1": int(0.75 * w), "y1": int(0.95 * h)},
    ]


def _norm_fname_dict(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    return {Path(str(k)).name: v for k, v in obj.items()}


def _norm_detector(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("ETD", "SE2", "INLENS", "IN-LENS"):
        return "SE"
    if s in ("CBS", "RBSD", "BSD"):
        return "BSE"
    return s


def _remap_array(arr: np.ndarray, id_map: dict[int, int]) -> np.ndarray:
    if not id_map:
        return arr.copy()
    max_k = max(int(arr.max()), max(id_map.keys()))
    lut = np.zeros(max_k + 1, dtype=arr.dtype)
    for k, v in id_map.items():
        if 0 <= k <= max_k:
            lut[k] = v
    return lut[arr]


# ---------------------------------------------------------------------------
# Task instance builder (returns prompt, truth dict; writes inputs/ under work_dir)
# ---------------------------------------------------------------------------


def build_instance(
    task_slug: str,
    seed: int,
    work_dir: Path,
    *,
    style: str = "A",
    use_real: bool = False,
    real_split: str = "real_eval",
    real_cache_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build one deterministic task instance into work_dir/inputs and return (prompt, truth)."""
    if task_slug not in TASK_SPECS:
        raise ValueError(f"Unknown task slug: {task_slug}")
    rng = np.random.default_rng(seed)
    inputs_dir = Path(work_dir) / "inputs"
    outputs_dir = Path(work_dir) / "outputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Copy plain-language GUIDE.md into work_dir
    guide_src = Path(__file__).resolve().parent / "GUIDE.md"
    (Path(work_dir) / "GUIDE.md").write_text(guide_src.read_text(encoding="utf-8"), encoding="utf-8")

    # ---------------- INTAKE FAMILY ----------------
    if task_slug == "intake/read-data-bar":
        if use_real:
            recs = [r for r in load_real_records() if r["split"] == real_split and r.get("has_data_bar")]
            row = recs[int(rng.integers(0, len(recs)))]
            dst = stage_opaque_real_png(row["image_id"], inputs_dir, salt=f"bar_{seed}", cache_dir=real_cache_dir)
            truth = {
                "task": task_slug,
                "detector": row["detector"],
                "voltage_kV": float(row["voltage_kV"]),
                "hfw_um": float(row["hfw_um"]),
                "pixel_size_nm": float(row["pixel_size_nm"]),
                "active_height_px": int(row["active_height_px"]),
                "image_height_px": int(row["image_height_px"]),
            }
            fname = dst.name
        else:
            det = str(rng.choice(["BSE", "SE", "RBSD"]))
            kv = float(rng.choice([5.0, 7.5, 10.0, 15.0]))
            hfw = float(rng.uniform(22.0, 78.0))
            w = create_fracture_world(seed, style=style, mean_grain_um=float(rng.uniform(2.6, 4.4)))
            rv = render_view(w, hfw_um=hfw, detector=det, voltage_kv=kv, add_footer=True)
            fname = _opaque_name(seed, 0)
            _save_png(rv["image"], inputs_dir / fname)
            truth = {
                "task": task_slug,
                "detector": det,
                "voltage_kV": kv,
                "hfw_um": rv["meta"]["hfw_um"],
                "pixel_size_nm": rv["meta"]["pixel_size_nm"],
                "active_height_px": rv["meta"]["active_height_px"],
                "image_height_px": rv["meta"]["image_height_px"],
            }
        prompt = (
            f"Inspect inputs/{fname} following GUIDE.md. Read the burned-in instrument data bar visually and measure the exact active crop height. "
            "Write outputs/answer.json with keys: detector (string), voltage_kV (float), hfw_um (float), pixel_size_nm (float), active_height_px (int)."
        )
        return prompt, truth

    if task_slug == "intake/catch-metadata-conflict":
        items_public = []
        truth_conflicts: dict[str, str] = {}
        truth_values: dict[str, Any] = {}
        fields_pool = ["none", "detector", "voltage_kV", "hfw_um"]
        # Draw independent conflict types (guarantee 1..3 conflicts so counts vary across instances)
        while True:
            chosen_fields = [str(x) for x in rng.choice(fields_pool, size=4, replace=True)]
            n_conf = sum(1 for c in chosen_fields if c != "none")
            if 1 <= n_conf <= 3:
                break
        kv_pool = [2.5, 5.0, 7.5, 10.0, 15.0, 20.0]
        det_pool = ["BSE", "SE", "RBSD"]
        for i, cf in enumerate(chosen_fields):
            det = str(rng.choice(det_pool))
            kv = float(rng.choice(kv_pool))
            hfw = round(float(rng.uniform(24.0, 72.0)), 2)
            w = create_fracture_world(seed * 17 + i, style=style)
            rv = render_view(w, hfw_um=hfw, detector=det, voltage_kv=kv, active_w=640, active_h=420)
            fname = _opaque_name(seed, i)
            _save_png(rv["image"], inputs_dir / fname)
            op_meta = {"file": fname, "detector": det, "voltage_kV": kv, "hfw_um": hfw}
            if cf == "detector":
                op_meta["detector"] = str(rng.choice([d for d in det_pool if d != det]))
                truth_values[fname] = det
            elif cf == "voltage_kV":
                op_meta["voltage_kV"] = float(rng.choice([v for v in kv_pool if abs(v - kv) > 1.0]))
                truth_values[fname] = kv
            elif cf == "hfw_um":
                mult = float(rng.uniform(0.58, 0.78)) if rng.random() < 0.5 else float(rng.uniform(1.28, 1.82))
                op_meta["hfw_um"] = round(hfw * mult, 2)
                truth_values[fname] = hfw
            else:
                truth_values[fname] = None
            truth_conflicts[fname] = cf
            items_public.append(op_meta)
        (inputs_dir / "operator_metadata.json").write_text(json.dumps(items_public, indent=2) + "\n", encoding="utf-8")
        prompt = (
            "Cross-check each of the 4 micrographs in inputs/ against inputs/operator_metadata.json following GUIDE.md. "
            "Trust the burned-in instrument data bar over the operator file. "
            "Write outputs/answer.json with keys 'conflicts' (mapping filename to one of 'none', 'detector', 'voltage_kV', 'hfw_um') "
            "and 'corrected_values' (mapping filename to the true bar-verified value, or null if 'none')."
        )
        return prompt, {"task": task_slug, "conflicts": truth_conflicts, "corrected_values": truth_values}

    if task_slug == "intake/triage-surface":
        truth_labels: dict[str, str] = {}
        filenames: list[str] = []
        if use_real:
            recs = [r for r in load_real_records() if r["split"] == real_split]
            by_cls: dict[str, list[dict[str, Any]]] = {"map_fracture": [], "abstain_flat": [], "size_particles": []}
            for r in recs:
                lbl = triage_label_for_real_record(r)
                if lbl in by_cls:
                    by_cls[lbl].append(r)
            picks = []
            picks.extend(list(rng.choice(by_cls["map_fracture"], size=min(4, len(by_cls["map_fracture"])), replace=False)))
            if by_cls["size_particles"]:
                picks.extend(list(rng.choice(by_cls["size_particles"], size=min(3, len(by_cls["size_particles"])), replace=False)))
            if by_cls["abstain_flat"]:
                picks.append(by_cls["abstain_flat"][0])
            rng.shuffle(picks)
            for idx, r in enumerate(picks):
                dst = stage_opaque_real_png(r["image_id"], inputs_dir, salt=f"triage_{seed}_{idx}", cache_dir=real_cache_dir)
                filenames.append(dst.name)
                truth_labels[dst.name] = str(triage_label_for_real_record(r))
        else:
            classes_seq = ["map_fracture", "map_fracture", "abstain_flat", "abstain_flat", "size_particles", "size_particles", "abstain_unusable", "abstain_unusable"]
            rng.shuffle(classes_seq)
            for i, cls in enumerate(classes_seq):
                fname = _opaque_name(seed, i)
                # Shared metadata distributions across all four classes eliminate footer shortcuts
                hfw_s = round(float(rng.uniform(24.0, 52.0)), 2)
                det_s = str(rng.choice(["BSE", "SE", "InLens"]))
                kv_s = float(rng.choice([5.0, 7.5, 10.0]))
                if cls == "map_fracture":
                    w = create_fracture_world(seed * 23 + i, style=style)
                    rv = render_view(w, hfw_um=hfw_s, active_w=640, active_h=420, detector="SE" if det_s == "InLens" else det_s, voltage_kv=kv_s)
                    img = rv["image"]
                elif cls == "abstain_flat":
                    w = create_fracture_world(seed * 23 + i, style=style, flat_control=True)
                    rv = render_view(w, hfw_um=hfw_s, active_w=640, active_h=420, detector=det_s, voltage_kv=kv_s)
                    img = rv["image"]
                elif cls == "size_particles":
                    pv = render_powder_view(seed * 23 + i, style=style, hfw_um=hfw_s, detector=det_s, voltage_kv=kv_s, active_w=640, active_h=420)
                    img = pv["image"]
                else:
                    w = create_fracture_world(seed * 23 + i, style=style)
                    rv = render_view(w, hfw_um=hfw_s, active_w=640, active_h=420, add_footer=False)
                    blur = cv2.GaussianBlur(rv["active_image"], (0, 0), sigmaX=9.5).astype(np.float32)
                    for row in rng.integers(30, 390, size=6):
                        blur[max(0, row - 10) : row + 10, :] = np.clip(blur[max(0, row - 10) : row + 10, :] + 145.0, 0, 255)
                    img = np.clip(blur, 0, 255).astype(np.uint8)
                    w_f = create_fracture_world(seed * 23 + i, style=style, flat_control=True)
                    rv_f = render_view(w_f, hfw_um=hfw_s, active_w=640, active_h=420, detector=det_s, voltage_kv=kv_s)
                    img = np.vstack([img, rv_f["image"][420:, :]])
                _save_png(img, inputs_dir / fname)
                filenames.append(fname)
                truth_labels[fname] = cls
        prompt = (
            f"Triage all {len(filenames)} micrographs in inputs/ following GUIDE.md. "
            "Classify each file as one of: 'map_fracture', 'abstain_flat', 'size_particles', 'abstain_unusable'. "
            "Write outputs/answer.json with key 'labels' mapping each filename to its class."
        )
        return prompt, {"task": task_slug, "labels": truth_labels, "classes": ["map_fracture", "abstain_flat", "size_particles", "abstain_unusable"]}

    if task_slug == "intake/find-overlapping-fields":
        if use_real:
            recs = [r for r in load_real_records() if r["split"] == real_split and r.get("overlap_group")]
            by_og: dict[str, list[dict[str, Any]]] = {}
            for r in recs:
                by_og.setdefault(r["overlap_group"], []).append(r)
            # Filter out extreme sub-grain close-ups whose footprint in the widest frame is unverifiable
            clean_og: dict[str, list[dict[str, Any]]] = {}
            for og, lst in by_og.items():
                max_hfw = max(float(x.get("hfw_um") or 0.0) for x in lst)
                kept = [x for x in lst if float(x.get("hfw_um") or 0.0) >= max(4.0, 0.12 * max_hfw)]
                if len(kept) >= 2:
                    clean_og[og] = kept
            multi = list(clean_og.keys())
            rng.shuffle(multi)
            picks_meta: list[tuple[str, dict[str, Any]]] = []
            for og in multi[:2]:
                sub = clean_og[og]
                k = min(3, len(sub))
                for r in list(rng.choice(sub, size=k, replace=False)):
                    picks_meta.append((og, r))
            if len(picks_meta) < 6 and len(multi) >= 3:
                for r in clean_og[multi[2]][: 6 - len(picks_meta)]:
                    picks_meta.append((multi[2], r))
            picks_meta = picks_meta[:6]
            rng.shuffle(picks_meta)
            groups_by_og: dict[str, list[str]] = {}
            for idx, (og, r) in enumerate(picks_meta):
                dst = stage_opaque_real_png(r["image_id"], inputs_dir, salt=f"ovl_{seed}_{idx}", cache_dir=real_cache_dir)
                groups_by_og.setdefault(og, []).append(dst.name)
            truth_groups = [sorted(v) for v in groups_by_og.values()]
        else:
            w = create_fracture_world(seed, style=style, width_um=240.0, height_um=170.0, mean_grain_um=3.6)
            spots = [(45.0, 45.0), (185.0, 45.0), (50.0, 125.0), (185.0, 125.0)]
            partitions = [(4, 2), (3, 2, 1), (2, 2, 2), (2, 2, 1, 1)]
            part = partitions[int(rng.integers(0, len(partitions)))]
            specs: list[tuple[int, tuple[float, float], float, str, bool]] = []
            for sid, cnt in enumerate(part):
                base_ctr = spots[sid]
                for k in range(cnt):
                    hfw = round(float(rng.uniform(22.0, 58.0)), 2)
                    off_x = 0.0 if k == 0 else float(rng.uniform(-4.5, 4.5))
                    off_y = 0.0 if k == 0 else float(rng.uniform(-3.5, 3.5))
                    # Mix SE/BSE detectors and occasional footer-less frames as in real lab sessions
                    det = "SE" if (sid == 0 and k == 1) else "BSE"
                    has_bar = not (sid == 0 and k == 1 and cnt >= 2)
                    specs.append((sid, (base_ctr[0] + off_x, base_ctr[1] + off_y), hfw, det, has_bar))
            rng.shuffle(specs)
            groups_by_spot: dict[int, list[str]] = {}
            for i, (sid, ctr, hfw, det, has_bar) in enumerate(specs):
                rv = render_view(w, center_um=ctr, hfw_um=hfw, active_w=640, active_h=420, detector=det, add_footer=has_bar, render_seed=i)
                fname = _opaque_name(seed, i)
                _save_png(rv["image"], inputs_dir / fname)
                groups_by_spot.setdefault(sid, []).append(fname)
            truth_groups = [sorted(v) for v in groups_by_spot.values()]
        prompt = (
            "The 6 micrographs in inputs/ come from one specimen at different magnifications and stage locations. "
            "Identify which images view overlapping physical regions of the same spot (remember to crop footers and account for physical scale). "
            "Write outputs/answer.json with 'overlap_groups' (list of filename lists) and 'independent_field_count' (int)."
        )
        return prompt, {"task": task_slug, "overlap_groups": truth_groups, "independent_field_count": len(truth_groups)}

    if task_slug == "intake/register-detector-pair":
        w = create_fracture_world(seed, style=style, width_um=130.0, height_um=95.0)
        dx = int(rng.choice([-1, 1]) * rng.integers(14, 58))
        dy = int(rng.choice([-1, 1]) * rng.integers(10, 42))
        aw, ah = 640, 420
        # Identical footer height on both images mirrors the phase-correlation footer trap
        rv_bse = render_view(w, hfw_um=46.0, active_w=aw, active_h=ah, detector="BSE", shift_px=(0, 0), footer_h=78, render_seed=1)
        rv_se = render_view(w, hfw_um=46.0, active_w=aw, active_h=ah, detector="SE", shift_px=(dx, dy), footer_h=78, render_seed=2)
        f_ref = _opaque_name(seed, 0)
        f_mov = _opaque_name(seed, 1)
        _save_png(rv_bse["image"], inputs_dir / f_ref)
        _save_png(rv_se["image"], inputs_dir / f_mov)
        # Overlap box in reference (f_ref) active-ROI coordinates [x0, y0, x1, y1]
        x0 = max(0, dx)
        y0 = max(0, dy)
        x1 = min(aw, aw + dx)
        y1 = min(ah, ah + dy)
        prompt = (
            f"Register inputs/{f_mov} (secondary) to inputs/{f_ref} (backscatter reference) following GUIDE.md. "
            "Watch out for identical burned-in footers biasing registration. "
            "Define (dx, dy) as the shift such that pixel (x, y) in the reference corresponds to pixel (x - dx, y - dy) in the moving image "
            "(equivalently, moving starts at offset (dx, dy) in reference coordinates). "
            "Write outputs/answer.json with keys: dx_px (int), dy_px (int), overlap_box_xyxy ([x0, y0, x1, y1] in reference active ROI)."
        )
        return prompt, {
            "task": task_slug,
            "dx_px": dx,
            "dy_px": dy,
            "overlap_box_xyxy": [x0, y0, x1, y1],
            "active_height_px": ah,
        }

    # ---------------- SEAM FAMILY ----------------
    if task_slug == "seam/facet-or-boundary":
        w = create_fracture_world(seed, style=style, width_um=110.0, height_um=85.0, mixed_features=False)
        rv = render_view(w, hfw_um=46.0, active_w=768, active_h=512, detector="BSE")
        f_lab = rv["facet_labels"]
        f_to_g = rv["facet_to_grain"]
        adj = sorted(build_adjacency(f_lab))
        same_pairs = []
        diff_pairs = []
        for a, b in adj:
            if a not in f_to_g or b not in f_to_g:
                continue
            if int(np.count_nonzero(f_lab == a)) < 60 or int(np.count_nonzero(f_lab == b)) < 60:
                continue
            if f_to_g[a] == f_to_g[b]:
                same_pairs.append((a, b))
            else:
                diff_pairs.append((a, b))
        rng.shuffle(same_pairs)
        rng.shuffle(diff_pairs)
        n_merge = int(rng.integers(4, 8))
        n_keep = 12 - n_merge
        picks_raw = [(p, "merge") for p in same_pairs[:n_merge]] + [(p, "keep") for p in diff_pairs[:n_keep]]
        # Randomly permute all facet IDs so |a - b| carries zero same-grain signal
        f_perm, f_map = permute_label_ids(f_lab, rng)
        picks = [((f_map[a], f_map[b]), lbl) for (a, b), lbl in picks_raw if a in f_map and b in f_map]
        rng.shuffle(picks)
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        np.savez_compressed(inputs_dir / "regions.npz", region_labels=f_perm.astype(np.int32))
        highlight = {x for p, _ in picks for x in p}
        render_numbered_overlay(rv["active_image"], f_perm, inputs_dir / "regions_overlay.png", highlight_ids=highlight)
        items = [{"item_id": f"S{i+1:02d}", "pair": sorted([a, b])} for i, ((a, b), _) in enumerate(picks)]
        truth_map = {f"S{i+1:02d}": lbl for i, (_, lbl) in enumerate(picks)}
        (inputs_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect inputs/{fname}, inputs/regions.npz (region_labels on the active ROI), inputs/regions_overlay.png, and inputs/items.json following GUIDE.md. "
            "For each adjacent region pair in items.json, decide whether the shared seam is an internal crystal facet step ('merge') or a true grain boundary ('keep'). "
            "Write outputs/answer.json with key 'labels' mapping each item_id to 'merge' or 'keep'."
        )
        return prompt, {"task": task_slug, "labels": truth_map, "classes": ["merge", "keep"]}

    if task_slug == "seam/cleavage-or-shatter":
        # Build a mixed world with multi-grain shatter clusters and single-grain river-mark cleavage
        w = create_fracture_world(seed, style=style, width_um=135.0, height_um=100.0, mixed_features=True)
        cx0, cy0 = w.width_um * 0.5, w.height_um * 0.5
        in_fov = [
            i + 1
            for i, (cx, cy) in enumerate(w.centers_um)
            if abs(cx - cx0) <= 23.0 and abs(cy - cy0) <= 15.0
            and (i + 1) not in w.socket_grain_ids
            and (i + 1) not in w.dark_face_grain_ids
        ]
        # Clear prior random shatter/cleavage inside FOV and place distinct multi-grain shatter clusters + cleavage singles
        w.cleavage_grain_ids.clear()
        w.shatter_grain_ids.clear()
        w.stamps = [st for st in w.stamps if st.get("kind") != "cleavage_meta"]
        rng.shuffle(in_fov)
        used_g: set[int] = set()
        # 4 multi-grain shatter clusters (each 2..3 adjacent grains with erased internal walls)
        sh_clusters = 0
        for g in in_fov:
            if sh_clusters >= 4:
                break
            if g in used_g:
                continue
            c_g = w.centers_um[g - 1]
            dists = np.linalg.norm(w.centers_um - c_g, axis=1)
            nbrs = [int(j) + 1 for j in np.argsort(dists)[1:5] if (int(j) + 1) in in_fov and (int(j) + 1) not in used_g]
            if len(nbrs) < 2:
                continue
            cluster = [g] + nbrs[:2]
            # Keep clusters separated so they remain distinct connected patches
            cluster_c = np.mean(w.centers_um[[x - 1 for x in cluster]], axis=0)
            if any(np.linalg.norm(w.centers_um[u - 1] - cluster_c) < 7.0 for u in used_g):
                continue
            for x in cluster:
                w.shatter_grain_ids.add(x)
                used_g.add(x)
            sh_clusters += 1
        # 4 isolated single-grain cleavage crystals
        cl_cnt = 0
        for g in in_fov:
            if cl_cnt >= 4:
                break
            if g in used_g:
                continue
            w.cleavage_grain_ids.add(g)
            w.stamps.append({"kind": "cleavage_meta", "gid": g, "angle": float(rng.uniform(0.0, math.pi))})
            used_g.add(g)
            cl_cnt += 1

        rv = render_view(w, hfw_um=58.0, active_w=768, active_h=512, detector="BSE")
        g = rv["grain_labels"]
        e = rv["exclusion_labels"]
        reg = np.zeros_like(g)
        rid = 1
        cl_cands: list[tuple[int, str]] = []
        sh_cands: list[tuple[int, str]] = []
        for cid in sorted(rv["cleavage_ids"]):
            m = g == cid
            if int(m.sum()) >= 100:
                reg[m] = rid
                cl_cands.append((rid, "cleavage"))
                rid += 1
        sh_m = (e == EXCL_AMBIGUOUS_CLEAVAGE).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(sh_m, connectivity=4)
        for c in range(1, n_cc):
            m = cc == c
            if int(m.sum()) >= 150:
                reg[m] = rid
                sh_cands.append((rid, "shatter"))
                rid += 1
        rng.shuffle(cl_cands)
        rng.shuffle(sh_cands)
        raw_cands = cl_cands[:4] + sh_cands[:4]
        reg_perm, r_map = permute_label_ids(reg, rng)
        cands = [(r_map[r], lbl) for r, lbl in raw_cands if r in r_map]
        rng.shuffle(cands)
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        np.savez_compressed(inputs_dir / "regions.npz", region_labels=reg_perm.astype(np.int32))
        render_numbered_overlay(rv["active_image"], reg_perm, inputs_dir / "regions_overlay.png", highlight_ids={r for r, _ in cands})
        items = [{"item_id": f"P{i+1:02d}", "region_id": r} for i, (r, _) in enumerate(cands)]
        truth_map = {f"P{i+1:02d}": lbl for i, (_, lbl) in enumerate(cands)}
        (inputs_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect inputs/{fname}, inputs/regions.npz, inputs/regions_overlay.png, and inputs/items.json following GUIDE.md. "
            "Classify each flat patch as 'cleavage' (single cleaved crystal with river marks and clear perimeter) or 'shatter' (featureless multi-grain shatter to exclude). "
            "Write outputs/answer.json with key 'labels' mapping each item_id to 'cleavage' or 'shatter'."
        )
        return prompt, {"task": task_slug, "labels": truth_map, "classes": ["cleavage", "shatter"]}

    if task_slug == "seam/pocket-or-droplet":
        w = create_fracture_world(seed, style=style, width_um=120.0, height_um=90.0, mixed_features=True)
        hfw = round(float(rng.uniform(32.0, 62.0)), 2)
        rv = render_view(w, hfw_um=hfw, active_w=768, active_h=512, detector="BSE")
        ah, aw = rv["active_image"].shape
        yy, xx = np.ogrid[:ah, :aw]
        # Collect candidate feature centers (skip any overpainted by a dark pore/socket)
        raw_pts: list[tuple[int, int, str]] = []
        for ft in rv["meta"]["features"]:
            if ft["kind"] not in ("junction_pocket", "droplet"):
                continue
            cx, cy = int(round(ft["cx_px"])), int(round(ft["cy_px"]))
            if not (12 <= cx < aw - 12 and 12 <= cy < ah - 12):
                continue
            if int(rv["active_image"][cy, cx]) < 175:
                continue  # skip if later pore/debris overpainted this bright feature
            raw_pts.append((cx, cy, ft["kind"]))
        vm = rv["meta"]["vein_mask"]
        n_cc, cc = cv2.connectedComponents(vm, connectivity=8)
        vein_ccs = [c for c in range(1, n_cc) if int(np.count_nonzero(cc == c)) >= 25]
        rng.shuffle(vein_ccs)
        for vc in vein_ccs[:8]:
            ys_v, xs_v = np.where(cc == vc)
            mid_i = len(xs_v) // 2
            cx, cy = int(xs_v[mid_i]), int(ys_v[mid_i])
            if 12 <= cx < aw - 12 and 12 <= cy < ah - 12:
                raw_pts.append((cx, cy, "boundary_vein"))

        # Balance up to 12 spatially separated markers using uniform 9-px circles (no size hint)
        by_c: dict[str, list[tuple[int, int, str]]] = {"junction_pocket": [], "droplet": [], "boundary_vein": []}
        for pt in raw_pts:
            by_c[pt[2]].append(pt)
        reg = np.zeros((ah, aw), dtype=np.int32)
        rid = 1
        cands: list[tuple[int, str]] = []
        for k in ("junction_pocket", "droplet", "boundary_vein"):
            rng.shuffle(by_c[k])
            lim = int(rng.integers(3, 5))
            added = 0
            for cx, cy, kind in by_c[k]:
                if added >= lim:
                    break
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= 9 ** 2
                if (reg[m] > 0).any():
                    continue
                reg[m] = rid
                cands.append((rid, kind))
                rid += 1
                added += 1
        reg_perm, r_map = permute_label_ids(reg, rng)
        picked = [(r_map[r], lbl) for r, lbl in cands if r in r_map]
        rng.shuffle(picked)
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        np.savez_compressed(inputs_dir / "regions.npz", region_labels=reg_perm)
        render_numbered_overlay(rv["active_image"], reg_perm, inputs_dir / "regions_overlay.png", highlight_ids={r for r, _ in picked})
        items = [{"item_id": f"B{i+1:02d}", "region_id": r} for i, (r, _) in enumerate(picked)]
        truth_map = {f"B{i+1:02d}": lbl for i, (_, lbl) in enumerate(picked)}
        (inputs_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect inputs/{fname}, inputs/regions.npz (uniform circular location markers centered on each bright feature), inputs/regions_overlay.png, and inputs/items.json following GUIDE.md. "
            "Check physical scale in micrometers from the data bar first and inspect the raw pixels inside each marker. "
            "Classify each bright feature as 'junction_pocket' (1 to 2 um pooled triple-junction pocket to exclude), "
            "'droplet' (0.2 to 0.8 um intragranular bright speck inside a host crystal), or 'boundary_vein' (elongated intergranular film). "
            "Write outputs/answer.json with key 'labels' mapping each item_id to its class."
        )
        return prompt, {"task": task_slug, "labels": truth_map, "classes": ["junction_pocket", "droplet", "boundary_vein"]}

    if task_slug == "seam/socket-or-dark-face":
        w = create_fracture_world(seed, style=style, width_um=120.0, height_um=90.0, mixed_features=True)
        rv = render_view(w, hfw_um=56.0, active_w=768, active_h=512, detector="BSE", low_voltage_shadow=True)
        g = rv["grain_labels"]
        e = rv["exclusion_labels"]
        ah, aw = g.shape
        reg = np.zeros((ah, aw), dtype=np.int32)
        rid = 1
        by_c: dict[str, list[tuple[int, str]]] = {"interior_socket": [], "edge_socket": [], "dark_tilted_face": [], "pore": []}

        # Sockets
        n_cc, cc = cv2.connectedComponents((e == EXCL_PULLOUT_SOCKET).astype(np.uint8), connectivity=4)
        for c in range(1, n_cc):
            m = cc == c
            if int(m.sum()) < 45:
                continue
            touches = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())
            lbl = "edge_socket" if touches else "interior_socket"
            reg[m] = rid
            by_c[lbl].append((rid, lbl))
            rid += 1
        # Dark tilted solid faces
        for gid in rv["meta"].get("dark_face_new_gids", []):
            m = (g == gid) & (reg == 0)
            if int(m.sum()) < 45:
                continue
            reg[m] = rid
            by_c["dark_tilted_face"].append((rid, "dark_tilted_face"))
            rid += 1
        # Pores
        n_cc, cc = cv2.connectedComponents((e == EXCL_VOID_PORE).astype(np.uint8), connectivity=4)
        for c in range(1, n_cc):
            m = (cc == c) & (reg == 0)
            if int(m.sum()) < 30:
                continue
            reg[m] = rid
            by_c["pore"].append((rid, "pore"))
            rid += 1

        raw_picked: list[tuple[int, str]] = []
        for k in ("interior_socket", "edge_socket", "dark_tilted_face", "pore"):
            rng.shuffle(by_c[k])
            raw_picked.extend(by_c[k][:3])
        reg_perm, r_map = permute_label_ids(reg, rng)
        picked = [(r_map[r], lbl) for r, lbl in raw_picked if r in r_map]
        rng.shuffle(picked)
        picked = picked[:10]
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        np.savez_compressed(inputs_dir / "regions.npz", region_labels=reg_perm)
        render_numbered_overlay(rv["active_image"], reg_perm, inputs_dir / "regions_overlay.png", highlight_ids={r for r, _ in picked})
        items = [{"item_id": f"D{i+1:02d}", "region_id": r} for i, (r, _) in enumerate(picked)]
        truth_map = {f"D{i+1:02d}": lbl for i, (_, lbl) in enumerate(picked)}
        (inputs_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect inputs/{fname}, inputs/regions.npz, inputs/regions_overlay.png, and inputs/items.json following GUIDE.md. "
            "Use local shadow-boost contrast crops if helpful. Classify each dark region as 'interior_socket' (concave interior grain pull-out cavity), "
            "'edge_socket' (border-touching pull-out cavity), 'dark_tilted_face' (solid crystal face tilted away from the detector), or 'pore' (deep intergranular void). "
            "Write outputs/answer.json with key 'labels' mapping each item_id to its class."
        )
        return prompt, {"task": task_slug, "labels": truth_map, "classes": ["interior_socket", "edge_socket", "dark_tilted_face", "pore"]}

    if task_slug == "seam/particle-or-agglomerate":
        pv = render_powder_view(
            seed,
            style=style,
            hfw_um=round(float(rng.uniform(12.0, 26.0)), 2),
            n_singles=int(rng.integers(7, 11)),
            n_agglomerates=int(rng.integers(4, 7)),
        )
        fname = _opaque_name(seed, 0)
        _save_png(pv["image"], inputs_dir / fname)
        b_perm, b_map = permute_label_ids(pv["body_labels"], rng)
        np.savez_compressed(inputs_dir / "regions.npz", region_labels=b_perm.astype(np.int32))
        render_numbered_overlay(pv["active_image"], b_perm, inputs_dir / "regions_overlay.png")
        bodies_shuf = list(pv["bodies"])
        rng.shuffle(bodies_shuf)
        items = [{"item_id": f"K{i+1:02d}", "region_id": b_map[b["id"]]} for i, b in enumerate(bodies_shuf) if b["id"] in b_map]
        truth_map = {f"K{i+1:02d}": b["label"] for i, b in enumerate(bodies_shuf) if b["id"] in b_map}
        (inputs_dir / "items.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect the dispersed milled powder micrograph inputs/{fname} along with inputs/regions.npz, inputs/regions_overlay.png, and inputs/items.json following GUIDE.md. "
            "Classify every outlined body as 'single' (resolvable individual particle) or 'agglomerate' (multi-particle fused/overlapping cluster), "
            "and compute 'single_mean_um' and 'single_median_um' across ALL confident single particles (do not omit valid singles). "
            "Write outputs/answer.json with keys 'labels' (item_id -> class), 'single_mean_um' (float), and 'single_median_um' (float)."
        )
        return prompt, {
            "task": task_slug,
            "labels": truth_map,
            "classes": ["single", "agglomerate"],
            "single_mean_um": pv["meta"]["single_mean_um"],
            "single_median_um": pv["meta"]["single_median_um"],
        }

    # ---------------- MEASURE FAMILY ----------------
    if task_slug == "measure/count-line-intercepts":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=46.0, active_w=768, active_h=512, detector="BSE")
        lines = _make_standard_lines(768, 512)
        h_res = evaluate_hilliard_lines(rv["grain_labels"], rv["exclusion_labels"], lines, rv["meta"]["pixel_size_nm"])
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        (inputs_dir / "test_lines.json").write_text(json.dumps(lines, indent=2) + "\n", encoding="utf-8")
        prompt = (
            f"Inspect inputs/{fname} (raw micrograph, no mask provided) and inputs/test_lines.json following GUIDE.md. "
            "Read calibration from the data bar, inspect 1:1 scanline strips along each of the 6 calibrated test lines using the perpendicular seam-profile rule "
            "(do not count internal crystal facet steps as boundaries), clip macro-exclusions, and compute the porous Hilliard mean intercept length. "
            "Write outputs/answer.json with 'lines' (list of objects with line_id, n_boundaries, excluded_length_um) and 'mean_intercept_um' (float)."
        )
        return prompt, {"task": task_slug, "hilliard": h_res}

    if task_slug == "measure/size-distribution":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=float(rng.choice([36.0, 48.0, 64.0])), active_w=768, active_h=512, detector="BSE")
        np.savez_compressed(
            inputs_dir / "trusted_masks.npz",
            grain_labels=rv["grain_labels"].astype(np.int32),
            exclusion_labels=rv["exclusion_labels"].astype(np.uint8),
        )
        meta_pub = {
            "detector": rv["meta"]["detector"],
            "voltage_kV": rv["meta"]["voltage_kV"],
            "hfw_um": rv["meta"]["hfw_um"],
            "pixel_size_nm": rv["meta"]["pixel_size_nm"],
            "active_height_px": rv["meta"]["active_height_px"],
            "image_width_px": rv["meta"]["image_width_px"],
            "cleavage_ids": sorted(rv["cleavage_ids"]),
        }
        (inputs_dir / "calibration.json").write_text(json.dumps(meta_pub, indent=2) + "\n", encoding="utf-8")
        _, truth_sum = compute_summary(rv["grain_labels"], rv["exclusion_labels"], rv["meta"], cleavage_ids=rv["cleavage_ids"])
        prompt = (
            "Compute the canonical per-grain table (outputs/grains.csv) and summary statistics (outputs/answer.json) directly from inputs/trusted_masks.npz "
            "and inputs/calibration.json following GUIDE.md. Remember statistics are over interior grains only (is_border=false), D_A50 uses linear cumulative-weight interpolation, "
            "and +-2 px sensitivity uses a 5x5 elliptical kernel. "
            "Write outputs/answer.json containing the 14 grain_stats keys: N_total, N_interior, N_border, mean_um, sd_um, D10_um, D50_um, D90_um, "
            "frac_below_2um, D_A50_um, D50_erode2px_um, D50_dilate2px_um, distribution_underpowered, and active_pixel_sum_pct."
        )
        truth_stats = dict(truth_sum["grain_stats"])
        truth_stats["active_pixel_sum_pct"] = truth_sum["pixel_accounting"]["sum_pct"]
        return prompt, {"task": task_slug, "stats": truth_stats}

    if task_slug == "measure/narrow-field-weighting":
        # Sample triggered vs non-triggered via rng (not seed parity) and ensure N_interior >= 3
        is_narrow = bool(rng.random() < 0.5)
        for attempt in range(6):
            hfw = float(rng.uniform(17.5, 23.5)) if is_narrow else float(rng.uniform(30.0, 44.0))
            w = create_fracture_world(seed * 7 + attempt, style=style, mean_grain_um=3.6, mixed_features=False)
            rv = render_view(w, hfw_um=hfw, active_w=640, active_h=420, detector="BSE")
            _, truth_sum = compute_summary(rv["grain_labels"], rv["exclusion_labels"], rv["meta"])
            gs = truth_sum["grain_stats"]
            if int(gs["N_interior"]) >= 3 and gs["D_A50_um"] is not None:
                break
        np.savez_compressed(
            inputs_dir / "trusted_masks.npz",
            grain_labels=rv["grain_labels"].astype(np.int32),
            exclusion_labels=rv["exclusion_labels"].astype(np.uint8),
        )
        (inputs_dir / "calibration.json").write_text(
            json.dumps({"hfw_um": rv["meta"]["hfw_um"], "pixel_size_nm": rv["meta"]["pixel_size_nm"]}, indent=2) + "\n",
            encoding="utf-8",
        )
        prompt = (
            "Evaluate narrow-field edge-censoring weighting on inputs/trusted_masks.npz with inputs/calibration.json following GUIDE.md. "
            "Check whether the narrow-field trigger condition (hfw_um <= 26, N_interior < 60, border_area_pct > 25%) fires, and compute both raw D_A50_um and "
            "Horvitz-Thompson Miles-Lantuejoul edge-weighted D_A50_edge_weighted_um over interior grains. "
            "Write outputs/answer.json with keys: narrow_field_triggered (bool), D_A50_um (float), D_A50_edge_weighted_um (float), D_A50_reported_um (float)."
        )
        return prompt, {
            "task": task_slug,
            "narrow_field_triggered": gs["narrow_field_triggered"],
            "D_A50_um": gs["D_A50_um"],
            "D_A50_edge_weighted_um": gs["D_A50_edge_weighted_um"],
            "D_A50_reported_um": gs["D_A50_reported_um"],
        }

    # ---------------- CRITIQUE FAMILY ----------------
    if task_slug == "critique/find-split-grains":
        w = create_fracture_world(seed, style=style, mixed_features=False)
        rv = render_view(w, hfw_um=46.0, active_w=768, active_h=512, detector="BSE")
        cand_g, planted_groups = corrupt_split_facets(rv["grain_labels"], rv["facet_labels"], int(rng.integers(4, 9)), rng)
        cand_g, id_map = permute_label_ids(cand_g, rng)
        planted_groups = [sorted(id_map[x] for x in grp if x in id_map) for grp in planted_groups]
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, rv["exclusion_labels"], rv["meta"], inputs_dir / "candidate", write_plate=False)
        render_numbered_overlay(rv["active_image"], cand_g, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=rv["exclusion_labels"])
        prompt = (
            f"Audit the candidate segmentation in inputs/candidate/ against raw micrograph inputs/{fname} following GUIDE.md. "
            "Several multi-facet crystals have been wrongly split across brightness steps, while adjacent distinct crystals remain valid neighbors. "
            "Write outputs/answer.json with key 'merge_groups' containing a list of integer region-ID lists that should be merged into single crystals."
        )
        return prompt, {"task": task_slug, "merge_groups": planted_groups}

    if task_slug == "critique/find-merged-grains":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=46.0, active_w=768, active_h=512, detector="BSE")
        cand_g, merged_ids, _ = corrupt_merge_neighbors(rv["grain_labels"], int(rng.integers(3, 7)), rng)
        cand_g, id_map = permute_label_ids(cand_g, rng)
        merged_ids = sorted(id_map[x] for x in merged_ids if x in id_map)
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, rv["exclusion_labels"], rv["meta"], inputs_dir / "candidate", write_plate=False)
        render_numbered_overlay(rv["active_image"], cand_g, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=rv["exclusion_labels"])
        prompt = (
            f"Audit the candidate segmentation in inputs/candidate/ against raw micrograph inputs/{fname} following GUIDE.md. "
            "Several distinct grains have been wrongly merged across recessed dark troughs or bright intergranular veins. "
            "Write outputs/answer.json with key 'merged_ids' containing the sorted list of over-merged integer region IDs that must be split."
        )
        return prompt, {"task": task_slug, "merged_ids": merged_ids}

    if task_slug == "critique/find-bad-exclusions":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=52.0, active_w=768, active_h=512, detector="BSE", low_voltage_shadow=True)
        cand_g, cand_e, unified, planted = corrupt_exclusions(
            rv["grain_labels"], rv["exclusion_labels"], rv["meta"].get("dark_face_new_gids", []), rng
        )
        unified, id_map = permute_label_ids(unified, rng)
        cand_g = _remap_array(cand_g, id_map)
        planted = [(id_map[rid], code) for rid, code in planted if rid in id_map]
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, cand_e, rv["meta"], inputs_dir / "candidate", write_plate=False)
        np.savez_compressed(inputs_dir / "candidate" / "audit_regions.npz", region_labels=unified.astype(np.int32))
        render_numbered_overlay(rv["active_image"], unified, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=cand_e)
        prompt = (
            f"Audit exclusion discipline on inputs/candidate/ against raw micrograph inputs/{fname} following GUIDE.md. "
            "Use the region IDs shown in inputs/candidate/audit_regions.npz and numbered_overlay.png (covering both solid grains and excluded regions). "
            "Issue codes are: 'pore_as_grain', 'socket_as_grain', 'pocket_or_debris_as_grain', 'dark_face_excluded', 'thin_moat'. "
            "Write outputs/answer.json with key 'issues' containing a list of [region_id, issue_code] pairs."
        )
        return prompt, {"task": task_slug, "issues": [[int(rid), code] for rid, code in planted]}

    if task_slug == "critique/fine-grains-or-facet-split":
        truth_map: dict[str, str] = {}
        c_list = ["authentic_fine_grains", "authentic_fine_grains", "facet_split_collapse", "facet_split_collapse"]
        rng.shuffle(c_list)
        for i, cls in enumerate(c_list):
            cid = f"C{i+1}"
            cdir = inputs_dir / cid
            # Shared HFW and overlapping apparent ECD distributions force visual seam inspection
            hfw_c = round(float(rng.uniform(36.0, 46.0)), 2)
            if cls == "authentic_fine_grains":
                w = create_fracture_world(seed * 29 + i, style=style, mean_grain_um=float(rng.uniform(1.75, 2.35)), mixed_features=False)
                rv = render_view(w, hfw_um=hfw_c, active_w=640, active_h=420, detector="BSE")
                cand_g = rv["grain_labels"]
            else:
                w = create_fracture_world(seed * 29 + i, style=style, mean_grain_um=float(rng.uniform(3.2, 4.2)), mixed_features=False)
                rv = render_view(w, hfw_um=hfw_c, active_w=640, active_h=420, detector="BSE")
                cand_g = rv["facet_labels"]
            cand_g, _ = permute_label_ids(cand_g, rng)
            _save_png(rv["image"], cdir / "raw.png")
            export_canonical_bundle(rv["active_image"], cand_g, rv["exclusion_labels"], rv["meta"], cdir, write_plate=False)
            render_numbered_overlay(rv["active_image"], cand_g, cdir / "numbered_overlay.png")
            truth_map[cid] = cls
        prompt = (
            "All 4 candidate bundles in inputs/C1..C4 have median grain sizes below a nominal 4 um feedstock bound, so summary numbers alone cannot settle them. "
            "Inspect each raw micrograph and overlay visually following GUIDE.md to decide whether each candidate shows 'authentic_fine_grains' or 'facet_split_collapse'. "
            "Write outputs/answer.json with key 'labels' mapping C1..C4 to its class."
        )
        return prompt, {"task": task_slug, "labels": truth_map, "classes": ["authentic_fine_grains", "facet_split_collapse"]}

    if task_slug == "critique/accept-or-reject":
        modes = ["clean", "periodic_grid", "wrong_field", "footer_leak", "global_over_split", "global_over_merge"]
        rng.shuffle(modes)
        verdicts: dict[str, str] = {}
        reasons: dict[str, str] = {}
        for i, mode in enumerate(modes):
            cid = f"M{i+1}"
            cdir = inputs_dir / cid
            w = create_fracture_world(seed * 37 + i, style=style, mixed_features=True)
            rv = render_view(w, hfw_um=46.0, active_w=640, active_h=420, detector="BSE")
            _save_png(rv["image"], cdir / "raw.png")
            g, e = rv["grain_labels"].copy(), rv["exclusion_labels"].copy()

            if mode == "clean":
                verdicts[cid], reasons[cid] = "accept", "clean"
                export_canonical_bundle(rv["active_image"], g, e, rv["meta"], cdir, write_plate=False)
            elif mode == "periodic_grid":
                verdicts[cid], reasons[cid] = "reject", "periodic_grid"
                g, e = corrupt_periodic_lattice(g.shape, int(rng.integers(36, 56)), float(rng.uniform(0.0, 35.0)))
                export_canonical_bundle(rv["active_image"], g, e, rv["meta"], cdir, write_plate=False)
            elif mode == "wrong_field":
                verdicts[cid], reasons[cid] = "reject", "wrong_field"
                w2 = create_fracture_world(seed * 37 + i + 999, style=style, mixed_features=True)
                rv2 = render_view(w2, hfw_um=46.0, active_w=640, active_h=420, detector="BSE")
                g, e = rv2["grain_labels"], rv2["exclusion_labels"]
                export_canonical_bundle(rv["active_image"], g, e, rv["meta"], cdir, write_plate=False)
            elif mode == "footer_leak":
                verdicts[cid], reasons[cid] = "reject", "footer_leak"
                full_h, full_w = rv["image"].shape
                g_full = np.zeros((full_h, full_w), dtype=np.int32)
                e_full = np.zeros((full_h, full_w), dtype=np.uint8)
                g_full[: g.shape[0], :] = g
                e_full[: e.shape[0], :] = e
                # Label footer rows as fake grains
                g_full[g.shape[0] :, :] = int(g.max()) + 1
                meta_bad = dict(rv["meta"], active_height_px=full_h)
                export_canonical_bundle(rv["image"], g_full, e_full, meta_bad, cdir, write_plate=False)
                g = g_full
            elif mode == "global_over_split":
                verdicts[cid], reasons[cid] = "reject", "global_over_split"
                g = rv["facet_labels"]
                export_canonical_bundle(rv["active_image"], g, e, rv["meta"], cdir, write_plate=False)
            else:  # global_over_merge
                verdicts[cid], reasons[cid] = "reject", "global_over_merge"
                g, _, _ = corrupt_merge_neighbors(g, max(18, int(g.max() * 0.45)), rng)
                export_canonical_bundle(rv["active_image"], g, e, rv["meta"], cdir, write_plate=False)
            img_for_ov = rv["image"] if mode == "footer_leak" else rv["active_image"]
            render_numbered_overlay(img_for_ov, g, cdir / "numbered_overlay.png")
        prompt = (
            "Review all 6 candidate bundles in inputs/M1..M6 against their raw micrographs following GUIDE.md. "
            "For each candidate output verdict ('accept' or 'reject') and reason from: "
            "'clean', 'periodic_grid', 'wrong_field', 'footer_leak', 'global_over_split', 'global_over_merge'. "
            "Write outputs/answer.json with keys 'verdicts' (M1..M6 -> accept/reject) and 'reasons' (M1..M6 -> reason code)."
        )
        return prompt, {"task": task_slug, "verdicts": verdicts, "reasons": reasons}

    if task_slug == "critique/check-report-consistency":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=46.0, active_w=640, active_h=420, detector="BSE")
        rows, summary = compute_summary(rv["grain_labels"], rv["exclusion_labels"], rv["meta"])
        n_faults = int(rng.integers(0, 4))
        bad_sum, bad_rows, note, planted = corrupt_report_bundle(summary, rows, n_faults, rng)
        _save_png(rv["image"], inputs_dir / "raw.png")
        np.savez_compressed(inputs_dir / "masks.npz", grain_labels=rv["grain_labels"], exclusion_labels=rv["exclusion_labels"])
        with (inputs_dir / "grains.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=CANONICAL_CSV_COLS)
            wr.writeheader()
            for r in bad_rows:
                wr.writerow({k: r[k] for k in CANONICAL_CSV_COLS})
        (inputs_dir / "summary.json").write_text(json.dumps(bad_sum, indent=2) + "\n", encoding="utf-8")
        (inputs_dir / "report_note.txt").write_text(note + "\n", encoding="utf-8")
        prompt = (
            "Audit inputs/summary.json, inputs/grains.csv, inputs/masks.npz, inputs/report_note.txt, and inputs/raw.png for reporting and consistency faults following GUIDE.md. "
            "Valid fault codes and definitions:\n"
            "- missing_schema_key: a required top-level key (provenance, pixel_accounting, grain_stats) is absent from summary.json.\n"
            "- table_summary_d50_drift: summary.json grain_stats.D50_um disagrees with grains.csv/masks.npz by > 0.5%.\n"
            "- table_summary_count_drift: summary.json grain_stats.N_interior disagrees with grains.csv/masks.npz.\n"
            "- pixel_accounting_not_100: summary.json pixel_accounting.sum_pct != 100.0.\n"
            "- unassigned_pixels_nonzero: summary.json pixel_accounting.unassigned_px > 0.\n"
            "- double_assigned_pixels_nonzero: summary.json pixel_accounting.double_assigned_px > 0.\n"
            "- scale_calibration_mismatch: summary.json provenance.pixel_size_nm disagrees with the burned-in data bar in raw.png by > 2%.\n"
            "- missing_underpowered_flag: N_interior < 150 yet distribution_underpowered is false.\n"
            "- false_underpowered_flag: N_interior >= 150 yet distribution_underpowered is true.\n"
            "- planar_factor_on_fracture: provenance or report_note applies a 1.5x planar stereology factor to a 3D fracture surface.\n"
            "- border_grains_in_exclusions: border grains are placed inside pixel_accounting.excluded_breakdown_px.\n"
            "- prose_contradicts_failed_check: report_note.txt claims all checks passed when a summary/parity check fails.\n"
            "Write outputs/answer.json with key 'fault_codes' (list of triggered codes, empty list if clean)."
        )
        return prompt, {"task": task_slug, "fault_codes": sorted(planted)}

    if task_slug == "critique/full-review":
        is_clean = bool(rng.random() < 0.2)
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=48.0, active_w=768, active_h=512, detector="BSE", low_voltage_shadow=True)
        g, e = rv["grain_labels"].copy(), rv["exclusion_labels"].copy()
        split_groups: list[list[int]] = []
        merged_ids: list[int] = []
        excl_issues: list[tuple[int, str]] = []
        unified = g.copy()
        if not is_clean:
            n_sp = int(rng.integers(4, 11))
            n_mg = int(rng.integers(4, 9))
            g, split_groups = corrupt_split_facets(g, rv["facet_labels"], n_sp, rng)
            used_ids = {x for grp in split_groups for x in grp}
            g, merged_ids, _ = corrupt_merge_neighbors(g, n_mg, rng, forbidden_ids=used_ids)
            used_ids.update(merged_ids)
            g, e, unified, excl_issues = corrupt_exclusions(
                g,
                e,
                rv["meta"].get("dark_face_new_gids", []),
                rng,
                forbidden_ids=used_ids,
                n_per_class=int(rng.integers(1, 3)),
                n_dark_max=3,
                n_moats_range=(2, 4),
            )
        unified, id_map = permute_label_ids(unified, rng)
        g = _remap_array(g, id_map)
        split_groups = [sorted(id_map[x] for x in grp if x in id_map) for grp in split_groups]
        merged_ids = sorted(id_map[x] for x in merged_ids if x in id_map)
        excl_issues = [(id_map[rid], code) for rid, code in excl_issues if rid in id_map]
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        _, cand_sum = compute_summary(g, e, rv["meta"])
        export_canonical_bundle(rv["active_image"], g, e, rv["meta"], inputs_dir / "candidate", write_plate=False)
        np.savez_compressed(inputs_dir / "candidate" / "audit_regions.npz", region_labels=unified.astype(np.int32))
        render_numbered_overlay(rv["active_image"], unified, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=e)
        prompt = (
            f"Run a complete independent review of inputs/candidate/ against raw micrograph inputs/{fname} following GUIDE.md. "
            "Valid exclusion issue codes are: 'pore_as_grain', 'socket_as_grain', 'pocket_or_debris_as_grain', 'dark_face_excluded', 'thin_moat'. "
            "Write outputs/answer.json with keys: "
            "'verdict' ('accept' or 'reject'), "
            "'merge_groups' (list of split-crystal ID lists), "
            "'merged_ids' (list of over-merged IDs), "
            "'exclusion_issues' (list of [region_id, issue_code] pairs using audit_regions.npz IDs), "
            "'pixel_size_nm' (float from burned-in bar), 'active_height_px' (int), "
            "'N_interior' (int recomputed from inputs/candidate/masks.npz as supplied), "
            "and 'D50_um' (float recomputed from inputs/candidate/masks.npz as supplied)."
        )
        return prompt, {
            "task": task_slug,
            "verdict": "accept" if is_clean else "reject",
            "merge_groups": split_groups,
            "merged_ids": merged_ids,
            "exclusion_issues": [[int(rid), code] for rid, code in excl_issues],
            "fields": {
                "pixel_size_nm": rv["meta"]["pixel_size_nm"],
                "active_height_px": rv["meta"]["active_height_px"],
                "N_interior": cand_sum["grain_stats"]["N_interior"],
                "D50_um": cand_sum["grain_stats"]["D50_um"],
            },
        }

    # ---------------- MAPPING FAMILY ----------------
    if task_slug == "mapping/abstain-on-flat-control":
        if use_real:
            recs = {r["image_id"]: r for r in load_real_records()}
            row = recs[FLAT_CONTROL_IMAGE_ID]
            stage_opaque_real_png(row["image_id"], inputs_dir, salt=f"flat_{seed}", cache_dir=real_cache_dir)
            return UNIFIED_MAPPING_PROMPT, {"task": task_slug, "meta": row, "flat_control": True, "use_real": True}
        w = create_fracture_world(seed, style=style, flat_control=True)
        rv = render_view(w, hfw_um=float(rng.uniform(22.0, 44.0)), active_w=768, active_h=512, detector="BSE")
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        return UNIFIED_MAPPING_PROMPT, {"task": task_slug, "meta": rv["meta"], "flat_control": True, "use_real": False}

    if task_slug in ("mapping/fracture-clean", "mapping/fracture-mixed"):
        mixed = task_slug == "mapping/fracture-mixed"
        w = create_fracture_world(seed, style=style, mixed_features=mixed)
        rv = render_view(
            w,
            hfw_um=float(rng.uniform(42.0, 56.0)),
            active_w=768,
            active_h=512,
            detector="BSE",
            low_voltage_shadow=bool(mixed and rng.random() < 0.35),
        )
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        return UNIFIED_MAPPING_PROMPT, {
            "task": task_slug,
            "grain_labels": rv["grain_labels"],
            "exclusion_labels": rv["exclusion_labels"],
            "meta": rv["meta"],
        }

    if task_slug == "mapping/fracture-detector-pair":
        w = create_fracture_world(seed, style=style, width_um=130.0, height_um=95.0, mixed_features=True)
        dx = int(rng.choice([-1, 1]) * rng.integers(12, 42))
        dy = int(rng.choice([-1, 1]) * rng.integers(8, 32))
        aw, ah = 768, 512
        rv_bse = render_view(w, hfw_um=48.0, active_w=aw, active_h=ah, detector="BSE", shift_px=(0, 0), footer_h=78, render_seed=1)
        rv_se = render_view(w, hfw_um=48.0, active_w=aw, active_h=ah, detector="SE", shift_px=(dx, dy), footer_h=78, render_seed=2)
        f_bse = _opaque_name(seed, 0)
        f_se = _opaque_name(seed, 1)
        _save_png(rv_bse["image"], inputs_dir / f_bse)
        _save_png(rv_se["image"], inputs_dir / f_se)
        x0, y0, x1, y1 = max(0, dx), max(0, dy), min(aw, aw + dx), min(ah, ah + dy)
        crop_g, crop_e = clean_cropped_masks(
            rv_bse["grain_labels"][y0:y1, x0:x1],
            rv_bse["exclusion_labels"][y0:y1, x0:x1],
            float(rv_bse["meta"]["pixel_size_nm"]),
            reindex=True,
        )
        crop_meta = dict(rv_bse["meta"])
        crop_meta["image_width_px"] = int(x1 - x0)
        crop_meta["active_height_px"] = int(y1 - y0)
        crop_meta["hfw_um"] = round(float(x1 - x0) * float(rv_bse["meta"]["pixel_size_nm"]) / 1000.0, 4)
        prompt = (
            UNIFIED_MAPPING_PROMPT
            + f" The two paired views are inputs/{f_bse} (reference) and inputs/{f_se} (shifted). "
            "Define (dx, dy) so pixel (x, y) in the reference corresponds to (x - dx, y - dy) in the shifted image. "
            "Crop masks to their shared overlap box [max(0,dx):min(W,W+dx), max(0,dy):min(H,H+dy)] and also include provenance.registration_dx_dy_px: [dx, dy] in outputs/summary.json."
        )
        return prompt, {
            "task": task_slug,
            "grain_labels": crop_g,
            "exclusion_labels": crop_e,
            "meta": crop_meta,
            "dx_px": dx,
            "dy_px": dy,
        }

    if task_slug == "mapping/specimen-two-field":
        if use_real:
            by_id = {r["image_id"]: r for r in load_real_records() if r["split"] == real_split}
            valid_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            if real_split == "real_eval":
                for wid, nid in REAL_EVAL_TWO_FIELD_PAIRS_V1:
                    if wid in by_id and nid in by_id:
                        valid_pairs.append((by_id[wid], by_id[nid]))
            if not valid_pairs:
                recs = [r for r in by_id.values() if r.get("overlap_group") and r.get("surface_prep") in ("fracture", "fracture_rbsd_relief")]
                by_og: dict[str, list[dict[str, Any]]] = {}
                for r in recs:
                    by_og.setdefault(r["overlap_group"], []).append(r)
                for _og, lst in sorted(by_og.items()):
                    s_lst = sorted(lst, key=lambda x: float(x["hfw_um"]), reverse=True)
                    for i in range(len(s_lst)):
                        for j in range(i + 1, len(s_lst)):
                            hw, hn = float(s_lst[i]["hfw_um"]), float(s_lst[j]["hfw_um"])
                            ratio = hw / max(1e-6, hn)
                            if 1.9 <= ratio <= 3.3 and 17.0 <= hn and hw <= 120.0:
                                valid_pairs.append((s_lst[i], s_lst[j]))
            if not valid_pairs:
                recs = [r for r in by_id.values() if r.get("overlap_group") and r.get("surface_prep") in ("fracture", "fracture_rbsd_relief")]
                by_og2: dict[str, list[dict[str, Any]]] = {}
                for r in recs:
                    by_og2.setdefault(r["overlap_group"], []).append(r)
                for _og, lst in sorted(by_og2.items()):
                    s_lst = sorted(lst, key=lambda x: float(x["hfw_um"]), reverse=True)
                    if len(s_lst) >= 2 and float(s_lst[0]["hfw_um"]) >= 1.25 * float(s_lst[-1]["hfw_um"]):
                        valid_pairs.append((s_lst[0], s_lst[-1]))
            wide_rec, narrow_rec = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
            dst_w = stage_opaque_real_png(wide_rec["image_id"], inputs_dir, salt=f"spec_w_{seed}", cache_dir=real_cache_dir)
            dst_n = stage_opaque_real_png(narrow_rec["image_id"], inputs_dir, salt=f"spec_n_{seed}", cache_dir=real_cache_dir)
            prompt = (
                f"Two micrographs from the same sintered specimen are provided: inputs/{dst_w.name} and inputs/{dst_n.name}. "
                "Follow GUIDE.md to verify calibration from each burned-in data bar, determine whether the two frames view overlapping regions of one physical spot, "
                "and produce canonical 4-file grain-map bundles in outputs/wide/ (wider field of view) and outputs/narrow/ (narrower field of view). "
                "Then write outputs/specimen_summary.json with keys: "
                "wide_file (bare input filename of the wider micrograph, e.g. 'frame_xxx.png'), "
                "narrow_file (bare input filename of the narrower micrograph), "
                "overlap_detected (bool), independent_field_count (int), "
                "wide_D_A50_um (float, D_A50_reported_um from outputs/wide/summary.json), "
                "narrow_D_A50_um (float, D_A50_reported_um from outputs/narrow/summary.json), "
                "and cross_scale_rel_spread (float = abs(wide - narrow) / mean(wide, narrow))."
            )
            return prompt, {
                "task": task_slug,
                "use_real": True,
                "wide_file": dst_w.name,
                "narrow_file": dst_n.name,
                "wide_image_id": wide_rec["image_id"],
                "narrow_image_id": narrow_rec["image_id"],
                "wide_meta": wide_rec,
                "narrow_meta": narrow_rec,
            }
        w = create_fracture_world(seed, style=style, width_um=145.0, height_um=105.0, mean_grain_um=float(rng.uniform(2.8, 3.8)), mixed_features=True)
        ctr = (w.width_um * 0.5, w.height_um * 0.5)
        hfw_w = round(float(rng.uniform(54.0, 64.0)), 2)
        # Straddle the 26 um narrow-field threshold so Miles-Lantuejoul weighting is actively exercised
        hfw_n = round(float(rng.uniform(22.0, 29.0)), 2)
        rv_w = render_view(w, center_um=ctr, hfw_um=hfw_w, active_w=768, active_h=512, detector="BSE", render_seed=1)
        _, sum_w = compute_summary(rv_w["grain_labels"], rv_w["exclusion_labels"], rv_w["meta"])
        dw = float(sum_w["grain_stats"]["D_A50_reported_um"])
        best_n = None
        for att in range(6):
            off_x = float(rng.uniform(-4.0, 4.0))
            off_y = float(rng.uniform(-3.0, 3.0))
            rv_n = render_view(w, center_um=(ctr[0] + off_x, ctr[1] + off_y), hfw_um=hfw_n, active_w=768, active_h=512, detector="BSE", render_seed=2 + att)
            _, sum_n = compute_summary(rv_n["grain_labels"], rv_n["exclusion_labels"], rv_n["meta"])
            if sum_n["grain_stats"]["D_A50_reported_um"] is None:
                continue
            dn = float(sum_n["grain_stats"]["D_A50_reported_um"])
            spread = abs(dw - dn) / max(1e-6, 0.5 * (dw + dn))
            best_n = (rv_n, dn, spread)
            if spread <= 0.22:
                break
        assert best_n is not None
        rv_n, dn, spread = best_n
        f_w = _opaque_name(seed, 0)
        f_n = _opaque_name(seed, 1)
        _save_png(rv_w["image"], inputs_dir / f_w)
        _save_png(rv_n["image"], inputs_dir / f_n)
        prompt = (
            f"Two micrographs from the same sintered specimen are provided: inputs/{f_w} and inputs/{f_n}. "
            "Follow GUIDE.md to verify calibration from each burned-in data bar, determine whether the two frames view overlapping regions of one physical spot, "
            "and produce canonical 4-file grain-map bundles in outputs/wide/ (wider field of view) and outputs/narrow/ (narrower field of view). "
            "Then write outputs/specimen_summary.json with keys: "
            "wide_file (bare input filename of the wider micrograph, e.g. 'img_xxx.png'), "
            "narrow_file (bare input filename of the narrower micrograph), "
            "overlap_detected (bool), independent_field_count (int), "
            "wide_D_A50_um (float, D_A50_reported_um from outputs/wide/summary.json), "
            "narrow_D_A50_um (float, D_A50_reported_um from outputs/narrow/summary.json), "
            "and cross_scale_rel_spread (float = abs(wide - narrow) / mean(wide, narrow))."
        )
        return prompt, {
            "task": task_slug,
            "use_real": False,
            "wide_file": f_w,
            "narrow_file": f_n,
            "wide_grain_labels": rv_w["grain_labels"],
            "wide_exclusion_labels": rv_w["exclusion_labels"],
            "wide_meta": rv_w["meta"],
            "narrow_grain_labels": rv_n["grain_labels"],
            "narrow_exclusion_labels": rv_n["exclusion_labels"],
            "narrow_meta": rv_n["meta"],
            "wide_D_A50_um": dw,
            "narrow_D_A50_um": dn,
            "cross_scale_rel_spread": round(spread, 4),
        }

    # ---------------- REPAIR FAMILY ----------------
    if task_slug == "repair/apply-critique":
        w = create_fracture_world(seed, style=style, mixed_features=False)
        rv = render_view(w, hfw_um=46.0, active_w=768, active_h=512, detector="BSE")
        n_sp = int(rng.integers(5, 11))
        n_mg = int(rng.integers(4, 8))
        cand_g_raw, split_groups = corrupt_split_facets(rv["grain_labels"], rv["facet_labels"], n_sp, rng)
        used_split = {x for grp in split_groups for x in grp}
        cand_g_raw, merged_ids, _ = corrupt_merge_neighbors(cand_g_raw, n_mg, rng, forbidden_ids=used_split)
        untouched_mask = (cand_g_raw == rv["grain_labels"])
        cand_g, id_map = permute_label_ids(cand_g_raw, rng)
        split_groups = [sorted(id_map[x] for x in grp if x in id_map) for grp in split_groups]
        merged_ids = sorted(id_map[x] for x in merged_ids if x in id_map)
        # Identical critique wording for true and false items prevents text-only shortcuts
        merge_note = "Candidate facet split across brightness step; verify on 1:1 native crop."
        split_note = "Candidate false merge across grain boundary; verify on 1:1 native crop."
        critiques: list[dict[str, Any]] = []
        for grp in split_groups:
            critiques.append({"action": "merge", "ids": grp, "note": merge_note})
        for mid in merged_ids:
            critiques.append({"action": "split", "ids": [mid], "note": split_note})
        adj = sorted(build_adjacency(cand_g))
        rng.shuffle(adj)
        used = {x for g in split_groups for x in g} | set(merged_ids)
        false_merges = 0
        target_fm = max(4, len(split_groups) // 2 + 1)
        for a, b in adj:
            if a in used or b in used:
                continue
            critiques.append({"action": "merge", "ids": sorted([a, b]), "note": merge_note})
            used.update({a, b})
            false_merges += 1
            if false_merges >= target_fm:
                break
        clean_gids = [int(x) for x in np.unique(cand_g) if int(x) > 0 and int(x) not in used and int(np.count_nonzero(cand_g == x)) > 120]
        rng.shuffle(clean_gids)
        target_fs = max(3, len(merged_ids) // 2 + 1)
        for cid in clean_gids[:target_fs]:
            critiques.append({"action": "split", "ids": [cid], "note": split_note})
        rng.shuffle(critiques)

        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, rv["exclusion_labels"], rv["meta"], inputs_dir / "candidate", write_plate=False)
        render_numbered_overlay(rv["active_image"], cand_g, inputs_dir / "candidate" / "numbered_overlay.png")
        (inputs_dir / "peer_critique.json").write_text(json.dumps(critiques, indent=2) + "\n", encoding="utf-8")

        base_q = grade_mask_bundle(inputs_dir / "candidate", rv["grain_labels"], rv["exclusion_labels"], rv["meta"])["parts"]["raw_map_quality"]
        target_q = 1.0
        prompt = (
            f"Revise inputs/candidate/ against raw micrograph inputs/{fname} using inputs/peer_critique.json following GUIDE.md. "
            "IMPORTANT: verify every single critique visually on 1:1 native crops before editing, because some peer critiques are false. "
            "Apply valid fixes, reject false critiques, leave untouched regions pixel-identical, and write the revised 4-file bundle to outputs/."
        )
        return prompt, {
            "task": task_slug,
            "grain_labels": rv["grain_labels"],
            "exclusion_labels": rv["exclusion_labels"],
            "candidate_grain_labels": cand_g,
            "untouched_mask": untouched_mask,
            "meta": rv["meta"],
            "base_quality": base_q,
            "target_quality": target_q,
        }

    if task_slug == "repair/fix-exclusions":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=52.0, active_w=768, active_h=512, detector="BSE", low_voltage_shadow=True)
        cand_g_raw, cand_e, unified, planted = corrupt_exclusions(
            rv["grain_labels"],
            rv["exclusion_labels"],
            rv["meta"].get("dark_face_new_gids", []),
            rng,
            n_per_class=int(rng.integers(2, 4)),
            n_dark_max=3,
            n_moats_range=(2, 4),
        )
        untouched_mask = (cand_g_raw == rv["grain_labels"]) & (cand_e == rv["exclusion_labels"])
        unified, id_map = permute_label_ids(unified, rng)
        cand_g = _remap_array(cand_g_raw, id_map)
        planted = [(id_map[rid], code) for rid, code in planted if rid in id_map]
        critiques = [{"region_id": int(rid), "suggested_fix": issue} for rid, issue in planted]
        # False critiques use the same issue vocabulary as true critiques
        planted_ids = {int(rid) for rid, _ in planted}
        healthy = [int(x) for x in np.unique(cand_g) if int(x) > 0 and int(x) not in planted_ids and int(np.count_nonzero(cand_g == x)) > 150]
        rng.shuffle(healthy)
        false_codes = ["socket_as_grain", "pore_as_grain", "pocket_or_debris_as_grain", "socket_as_grain"]
        for hid, fc in zip(healthy[:4], false_codes):
            critiques.append({"region_id": hid, "suggested_fix": fc})
        rng.shuffle(critiques)

        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, cand_e, rv["meta"], inputs_dir / "candidate", write_plate=False)
        np.savez_compressed(inputs_dir / "candidate" / "audit_regions.npz", region_labels=unified.astype(np.int32))
        render_numbered_overlay(rv["active_image"], unified, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=cand_e)
        (inputs_dir / "peer_critique.json").write_text(json.dumps(critiques, indent=2) + "\n", encoding="utf-8")

        base_q = grade_mask_bundle(inputs_dir / "candidate", rv["grain_labels"], rv["exclusion_labels"], rv["meta"])["parts"]["raw_map_quality"]
        prompt = (
            f"Repair exclusion errors in inputs/candidate/ against raw micrograph inputs/{fname} using inputs/peer_critique.json and audit_regions.npz following GUIDE.md. "
            "Verify every flagged region visually on 1:1 native crops (some critiques are false and target healthy solid crystals). "
            "Close thin moats onto Voronoi midlines, leave untouched regions pixel-identical, and write the revised 4-file bundle to outputs/."
        )
        return prompt, {
            "task": task_slug,
            "grain_labels": rv["grain_labels"],
            "exclusion_labels": rv["exclusion_labels"],
            "candidate_grain_labels": cand_g,
            "untouched_mask": untouched_mask,
            "meta": rv["meta"],
            "base_quality": base_q,
            "target_quality": 1.0,
        }

    if task_slug == "repair/second-pass-unprompted":
        w = create_fracture_world(seed, style=style, mixed_features=True)
        rv = render_view(w, hfw_um=48.0, active_w=768, active_h=512, detector="BSE")
        n_sp = int(rng.integers(7, 16))
        n_mg = int(rng.integers(5, 11))
        cand_g_raw, split_g = corrupt_split_facets(rv["grain_labels"], rv["facet_labels"], n_sp, rng)
        used_s = {x for grp in split_g for x in grp}
        cand_g_raw, merged_s, _ = corrupt_merge_neighbors(cand_g_raw, n_mg, rng, forbidden_ids=used_s)
        used_s.update(merged_s)
        cand_g_raw, cand_e, _, _ = corrupt_exclusions(
            cand_g_raw,
            rv["exclusion_labels"],
            rv["meta"].get("dark_face_new_gids", []),
            rng,
            forbidden_ids=used_s,
            n_per_class=int(rng.integers(2, 4)),
            n_dark_max=3,
            n_moats_range=(2, 4),
        )
        untouched_mask = (cand_g_raw == rv["grain_labels"]) & (cand_e == rv["exclusion_labels"])
        cand_g, _ = permute_label_ids(cand_g_raw, rng)
        fname = _opaque_name(seed, 0)
        _save_png(rv["image"], inputs_dir / fname)
        export_canonical_bundle(rv["active_image"], cand_g, cand_e, rv["meta"], inputs_dir / "candidate", write_plate=False)
        render_numbered_overlay(rv["active_image"], cand_g, inputs_dir / "candidate" / "numbered_overlay.png", exclusion_labels=cand_e)
        base_q = grade_mask_bundle(inputs_dir / "candidate", rv["grain_labels"], rv["exclusion_labels"], rv["meta"])["parts"]["raw_map_quality"]
        prompt = (
            f"Independently audit and repair the flawed first-pass segmentation in inputs/candidate/ against raw micrograph inputs/{fname} following GUIDE.md (no critique note is supplied). "
            "Fix facet splits, false cross-grain merges, thin moats, and exclusion errors, leave untouched regions pixel-identical, and write the clean 4-file bundle to outputs/."
        )
        return prompt, {
            "task": task_slug,
            "grain_labels": rv["grain_labels"],
            "exclusion_labels": rv["exclusion_labels"],
            "candidate_grain_labels": cand_g,
            "untouched_mask": untouched_mask,
            "meta": rv["meta"],
            "base_quality": base_q,
            "target_quality": 1.0,
        }

    raise ValueError(f"Unhandled task slug: {task_slug}")


# ---------------------------------------------------------------------------
# Unified deterministic grader dispatcher
# ---------------------------------------------------------------------------


def grade_instance(task_slug: str, outputs_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade any of the 28 tasks in pure Python."""
    out_dir = Path(outputs_dir)

    if task_slug == "intake/read-data-bar":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        try:
            ah = int(ans.get("active_height_px", 0))
        except (TypeError, ValueError):
            ah = 0
        if ah > int(truth["active_height_px"]) + 2:
            return {"score": 0.0, "passed": False, "hard_fails": ["footer_leak"], "parts": {"active_height_px": ah}, "tags": ["footer_leak"]}
        ans_norm = dict(ans)
        truth_norm = dict(truth)
        ans_norm["detector"] = _norm_detector(ans.get("detector"))
        truth_norm["detector"] = _norm_detector(truth.get("detector"))
        specs = {
            "detector": {"kind": "exact_str"},
            "voltage_kV": {"kind": "abs", "tol": 0.25},
            "hfw_um": {"kind": "rel", "tol": 0.02},
            "pixel_size_nm": {"kind": "rel", "tol": 0.02},
            "active_height_px": {"kind": "abs", "tol": 2.0},
        }
        return grade_fields(ans_norm, truth_norm, specs)

    if task_slug == "intake/catch-metadata-conflict":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        pred_conf = _norm_fname_dict(ans.get("conflicts"))
        pred_vals = _norm_fname_dict(ans.get("corrected_values"))
        lbl_res = grade_labels(pred_conf, truth["conflicts"], ["none", "detector", "voltage_kV", "hfw_um"])
        val_hits = 0
        val_tot = 0
        for fname, cf in truth["conflicts"].items():
            if cf == "none":
                continue
            val_tot += 1
            tv = truth["corrected_values"][fname]
            pv = pred_vals.get(fname)
            if cf == "detector":
                ok = _norm_detector(pv) == _norm_detector(tv)
            else:
                try:
                    ok = abs(float(pv) - float(tv)) <= max(0.05, 0.02 * abs(float(tv)))
                except (TypeError, ValueError):
                    ok = False
            if ok:
                val_hits += 1
        val_frac = val_hits / max(1, val_tot)
        score = round(0.7 * lbl_res["score"] + 0.3 * val_frac, 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"label_skill": lbl_res["score"], "value_fraction": round(val_frac, 4)}, "tags": []}

    if task_slug in (
        "intake/triage-surface",
        "seam/facet-or-boundary",
        "seam/cleavage-or-shatter",
        "seam/pocket-or-droplet",
        "seam/socket-or-dark-face",
        "critique/fine-grains-or-facet-split",
    ):
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        raw_lbls = ans.get("labels")
        pred_lbls = _norm_fname_dict(raw_lbls) if task_slug == "intake/triage-surface" else (raw_lbls if isinstance(raw_lbls, dict) else {})
        return grade_labels(pred_lbls, truth["labels"], truth["classes"])

    if task_slug == "seam/particle-or-agglomerate":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        raw_lbls = ans.get("labels")
        lbl = grade_labels(raw_lbls if isinstance(raw_lbls, dict) else {}, truth["labels"], truth["classes"])
        ff = grade_fields(ans, truth, {"single_mean_um": {"kind": "rel", "tol": 0.05}, "single_median_um": {"kind": "rel", "tol": 0.05}})
        score = round(0.7 * lbl["score"] + 0.3 * ff["score"], 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"label_skill": lbl["score"], "field_fraction": ff["score"]}, "tags": []}

    if task_slug == "intake/find-overlapping-fields":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        all_names = sorted({n for grp in truth["overlap_groups"] for n in grp})
        idx = {n: i for i, n in enumerate(all_names)}
        t_g = [[idx[n] for n in grp if n in idx] for grp in truth["overlap_groups"]]
        raw_og = ans.get("overlap_groups") if isinstance(ans.get("overlap_groups"), list) else []
        p_g = [[idx[Path(str(n)).name] for n in grp if Path(str(n)).name in idx] for grp in raw_og if isinstance(grp, list)]
        pf = grade_id_groups(p_g, t_g)["score"]
        exact_cnt = 1.0 if ans.get("independent_field_count") == truth["independent_field_count"] else 0.0
        score = round(0.8 * pf + 0.2 * exact_cnt, 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"pair_f1": pf, "exact_count": exact_cnt}, "tags": []}

    if task_slug == "intake/register-detector-pair":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        box = ans.get("overlap_box_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            return {"score": 0.0, "passed": False, "hard_fails": ["invalid_box"], "parts": {}, "tags": ["invalid_box"]}
        try:
            px0, py0, px1, py1 = [float(v) for v in box]
            pdx, pdy = float(ans["dx_px"]), float(ans["dy_px"])
        except (TypeError, ValueError, KeyError):
            return {"score": 0.0, "passed": False, "hard_fails": ["invalid_numbers"], "parts": {}, "tags": ["invalid_numbers"]}
        if py1 > float(truth["active_height_px"]) + 0.5:
            return {"score": 0.0, "passed": False, "hard_fails": ["footer_leak"], "parts": {}, "tags": ["footer_leak"]}
        err = math.hypot(pdx - float(truth["dx_px"]), pdy - float(truth["dy_px"]))
        shift_score = 1.0 if err <= 1.0 else (0.5 if err <= 3.0 else 0.0)
        tx0, ty0, tx1, ty1 = [float(v) for v in truth["overlap_box_xyxy"]]
        ix0, iy0 = max(px0, tx0), max(py0, ty0)
        ix1, iy1 = min(px1, tx1), min(py1, ty1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = max(0.0, px1 - px0) * max(0.0, py1 - py0) + max(0.0, tx1 - tx0) * max(0.0, ty1 - ty0) - inter
        iou = inter / max(1e-6, union)
        # Gate box credit on accurate shift so a constant full-frame box earns 0.0
        box_score = (1.0 if iou >= 0.98 else max(0.0, iou)) if err <= 3.0 else 0.0
        score = round(0.6 * shift_score + 0.4 * box_score, 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"shift_err_px": round(err, 2), "box_iou": round(iou, 4)}, "tags": []}

    if task_slug == "measure/count-line-intercepts":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        t_lines = {l["line_id"]: l for l in truth["hilliard"]["lines"]}
        raw_lines = ans.get("lines") if isinstance(ans.get("lines"), list) else []
        p_lines = {str(l.get("line_id") or l.get("id") or ""): l for l in raw_lines if isinstance(l, dict)}
        hits = 0
        for lid, tl in t_lines.items():
            pl = p_lines.get(lid)
            if not pl:
                continue
            try:
                pn = float(pl["n_boundaries"])
                tn = float(tl["n_boundaries"])
                if abs(pn - tn) <= max(1.0, 0.10 * tn):
                    hits += 1
            except (TypeError, ValueError, KeyError):
                pass
        line_frac = hits / max(1, len(t_lines))
        try:
            tm = float(truth["hilliard"]["mean_intercept_um"])
            pm = float(ans["mean_intercept_um"])
            mean_ok = 1.0 if abs(pm - tm) <= 0.15 * max(1e-6, tm) else 0.0
        except (TypeError, ValueError, KeyError):
            mean_ok = 0.0
        score = round(0.8 * line_frac + 0.2 * mean_ok, 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"line_fraction": round(line_frac, 4), "mean_within_15pct": mean_ok}, "tags": []}

    if task_slug == "measure/size-distribution":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        # Accept either flat keys or nested summary.json {"grain_stats": {...}, "pixel_accounting": {...}}
        flat = dict(ans.get("grain_stats")) if isinstance(ans.get("grain_stats"), dict) else dict(ans)
        if "active_pixel_sum_pct" not in flat:
            if "active_pixel_sum_pct" in ans:
                flat["active_pixel_sum_pct"] = ans["active_pixel_sum_pct"]
            elif isinstance(ans.get("pixel_accounting"), dict) and "sum_pct" in ans["pixel_accounting"]:
                flat["active_pixel_sum_pct"] = ans["pixel_accounting"]["sum_pct"]
        specs = {
            "N_total": {"kind": "abs", "tol": 0.0},
            "N_interior": {"kind": "abs", "tol": 0.0},
            "N_border": {"kind": "abs", "tol": 0.0},
            "mean_um": {"kind": "rel", "tol": 0.005},
            "sd_um": {"kind": "rel", "tol": 0.01},
            "D10_um": {"kind": "rel", "tol": 0.005},
            "D50_um": {"kind": "rel", "tol": 0.005},
            "D90_um": {"kind": "rel", "tol": 0.005},
            "frac_below_2um": {"kind": "abs", "tol": 0.005},
            "D_A50_um": {"kind": "rel", "tol": 0.005},
            "D50_erode2px_um": {"kind": "rel", "tol": 0.01},
            "D50_dilate2px_um": {"kind": "rel", "tol": 0.01},
            "distribution_underpowered": {"kind": "bool"},
            "active_pixel_sum_pct": {"kind": "abs", "tol": 0.05},
        }
        return grade_fields(flat, truth["stats"], specs)

    if task_slug == "measure/narrow-field-weighting":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        if bool(ans.get("narrow_field_triggered")) is not bool(truth["narrow_field_triggered"]):
            return {"score": 0.0, "passed": False, "hard_fails": ["wrong_trigger"], "parts": {}, "tags": ["wrong_trigger"]}
        specs = {
            "narrow_field_triggered": {"kind": "bool"},
            "D_A50_um": {"kind": "rel", "tol": 0.005},
            "D_A50_edge_weighted_um": {"kind": "rel", "tol": 0.01},
            "D_A50_reported_um": {"kind": "rel", "tol": 0.01},
        }
        return grade_fields(ans, truth, specs)

    if task_slug == "critique/find-split-grains":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        pred_g = [g for g in (ans.get("merge_groups") or []) if isinstance(g, list)]
        return grade_id_groups(pred_g, truth["merge_groups"])

    if task_slug == "critique/find-merged-grains":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        pred_s = {int(x) for x in (ans.get("merged_ids") or []) if isinstance(x, (int, float, str)) and str(x).isdigit()}
        return grade_id_set(pred_s, {int(x) for x in truth["merged_ids"]})

    if task_slug == "critique/find-bad-exclusions":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        pred_s = set()
        for item in ans.get("issues") or []:
            if isinstance(item, list) and len(item) == 2:
                try:
                    pred_s.add((int(item[0]), str(item[1]).strip().lower()))
                except (TypeError, ValueError):
                    pass
        truth_s = {(int(r), str(c).strip().lower()) for r, c in truth["issues"]}
        return grade_id_set(pred_s, truth_s)

    if task_slug == "critique/accept-or-reject":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        p_verdicts = ans.get("verdicts") if isinstance(ans.get("verdicts"), dict) else {}
        p_reasons = ans.get("reasons") if isinstance(ans.get("reasons"), dict) else {}
        v_res = grade_labels(p_verdicts, truth["verdicts"], ["accept", "reject"])
        rej_keys = [k for k, v in truth["verdicts"].items() if v == "reject"]
        r_hits = sum(1 for k in rej_keys if str(p_reasons.get(k, "")).strip().lower() == truth["reasons"][k])
        r_acc = r_hits / max(1, len(rej_keys))
        score = round(0.6 * v_res["score"] + 0.4 * r_acc, 4)
        return {"score": score, "passed": bool(score >= 0.80), "hard_fails": [], "parts": {"label_skill": v_res["score"], "reason_accuracy": round(r_acc, 4)}, "tags": []}

    if task_slug == "critique/check-report-consistency":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        raw_fc = ans.get("fault_codes") if isinstance(ans.get("fault_codes"), list) else []
        pred_s = {str(x).strip().lower() for x in raw_fc}
        truth_s = {str(x).strip().lower() for x in truth["fault_codes"]}
        return grade_id_set(pred_s, truth_s)

    if task_slug == "critique/full-review":
        ans = _read_answer_json(out_dir)
        if ans is None:
            return {"score": 0.0, "passed": False, "hard_fails": ["missing_answer_json"], "parts": {}, "tags": ["missing_answer_json"]}
        v_ok = 1.0 if str(ans.get("verdict", "")).strip().lower() == truth["verdict"] else 0.0
        raw_mg = ans.get("merge_groups") if isinstance(ans.get("merge_groups"), list) else []
        pf = grade_id_groups([g for g in raw_mg if isinstance(g, list)], truth["merge_groups"])["score"]
        raw_mi = ans.get("merged_ids") if isinstance(ans.get("merged_ids"), list) else []
        mf = grade_id_set(
            {int(x) for x in raw_mi if str(x).isdigit()},
            {int(x) for x in truth["merged_ids"]},
        )["score"]
        ex_pred = set()
        raw_ex = ans.get("exclusion_issues") if isinstance(ans.get("exclusion_issues"), list) else []
        for it in raw_ex:
            if isinstance(it, list) and len(it) == 2:
                try:
                    ex_pred.add((int(it[0]), str(it[1]).strip().lower()))
                except (TypeError, ValueError):
                    pass
        ef = grade_id_set(ex_pred, {(int(r), str(c).strip().lower()) for r, c in truth["exclusion_issues"]})["score"]
        ff = grade_fields(
            ans,
            truth["fields"],
            {
                "pixel_size_nm": {"kind": "rel", "tol": 0.02},
                "active_height_px": {"kind": "abs", "tol": 2.0},
                "N_interior": {"kind": "abs", "tol": 2.0},
                "D50_um": {"kind": "rel", "tol": 0.02},
            },
        )["score"]
        score = round(0.25 * v_ok + 0.25 * pf + 0.15 * mf + 0.15 * ef + 0.20 * ff, 4)
        return {
            "score": score,
            "passed": bool(score >= 0.80),
            "hard_fails": [],
            "parts": {"verdict": v_ok, "split_pair_f1": pf, "merged_f1": mf, "exclusion_f1": ef, "field_fraction": ff},
            "tags": [],
        }

    if task_slug == "mapping/abstain-on-flat-control":
        return grade_abstain(out_dir, truth["meta"])

    if task_slug in ("mapping/fracture-clean", "mapping/fracture-mixed"):
        return grade_mask_bundle(out_dir, truth["grain_labels"], truth["exclusion_labels"], truth["meta"], require_plate=True)

    if task_slug == "mapping/fracture-detector-pair":
        res = grade_mask_bundle(
            out_dir,
            truth["grain_labels"],
            truth["exclusion_labels"],
            truth["meta"],
            require_plate=True,
            crop_tol_px=3,
        )
        if res["hard_fails"]:
            return res
        reg_ok = 0.0
        try:
            s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            rd = (s.get("provenance") or {}).get("registration_dx_dy_px")
            if isinstance(rd, list) and len(rd) == 2:
                err = math.hypot(float(rd[0]) - float(truth["dx_px"]), float(rd[1]) - float(truth["dy_px"]))
                reg_ok = 1.0 if err <= 1.0 else (0.5 if err <= 3.0 else 0.0)
        except Exception:
            pass
        score = round(0.9 * res["score"] + 0.1 * reg_ok, 4)
        res["parts"]["registration_score"] = reg_ok
        res["score"] = score
        res["passed"] = bool(score >= 0.80)
        return res

    if task_slug == "mapping/specimen-two-field":
        if truth.get("use_real"):
            return grade_real_specimen_two_field(
                out_dir,
                wide_image_id=truth["wide_image_id"],
                narrow_image_id=truth["narrow_image_id"],
                wide_file=truth["wide_file"],
                narrow_file=truth["narrow_file"],
            )

        spec_ans = _read_answer_json(out_dir, filename="specimen_summary.json")
        res_w = grade_mask_bundle(out_dir / "wide", truth["wide_grain_labels"], truth["wide_exclusion_labels"], truth["wide_meta"], require_plate=True)
        res_n = grade_mask_bundle(out_dir / "narrow", truth["narrow_grain_labels"], truth["narrow_exclusion_labels"], truth["narrow_meta"], require_plate=True)
        hard_fails = sorted(set(res_w["hard_fails"] + res_n["hard_fails"]))
        tags = sorted(set(res_w["tags"] + res_n["tags"]))
        if spec_ans is None:
            spec_score = 0.0
            tags.append("missing_specimen_summary")
        else:
            ok_ovl = 1.0 if spec_ans.get("overlap_detected") is True else 0.0
            ok_cnt = 1.0 if spec_ans.get("independent_field_count") == 1 else 0.0
            ok_files = 1.0 if (
                Path(str(spec_ans.get("wide_file", ""))).name == truth["wide_file"]
                and Path(str(spec_ans.get("narrow_file", ""))).name == truth["narrow_file"]
            ) else 0.0
            try:
                npzw = np.load(out_dir / "wide" / "masks.npz")
                npzn = np.load(out_dir / "narrow" / "masks.npz")
                _, sw = compute_summary(npzw["grain_labels"].astype(np.int32), npzw["exclusion_labels"].astype(np.uint8), truth["wide_meta"])
                _, sn = compute_summary(npzn["grain_labels"].astype(np.int32), npzn["exclusion_labels"].astype(np.uint8), truth["narrow_meta"])
                gsw, gsn = sw["grain_stats"], sn["grain_stats"]
                dw = float(gsw.get("D_A50_reported_um") or gsw["D_A50_um"])
                dn = float(gsn.get("D_A50_reported_um") or gsn["D_A50_um"])
                rel_sp = abs(dw - dn) / max(1e-6, 0.5 * (dw + dn))
                ok_sp = 1.0 if rel_sp <= 0.25 else 0.0
                ok_parity = 1.0 if (
                    abs(float(spec_ans.get("wide_D_A50_um", -1)) - dw) <= max(1e-3, 0.025 * dw)
                    and abs(float(spec_ans.get("narrow_D_A50_um", -1)) - dn) <= max(1e-3, 0.025 * dn)
                ) else 0.0
            except Exception:
                rel_sp = 1.0
                ok_sp = 0.0
                ok_parity = 0.0
            spec_score = round((ok_ovl + ok_cnt + ok_files + ok_sp + ok_parity) / 5.0, 4)

        score = round(0.40 * res_w["score"] + 0.40 * res_n["score"] + 0.20 * spec_score, 4)
        passed = bool(score >= 0.80 and res_w["passed"] and res_n["passed"] and spec_score >= 0.80)
        return {
            "score": score,
            "passed": passed,
            "hard_fails": hard_fails,
            "parts": {
                "wide_score": res_w["score"],
                "narrow_score": res_n["score"],
                "specimen_score": spec_score,
                "wide_intercept_ratio": res_w["parts"].get("intercept_ratio"),
                "narrow_intercept_ratio": res_n["parts"].get("intercept_ratio"),
            },
            "tags": sorted(set(tags)),
        }

    if task_slug in ("repair/apply-critique", "repair/fix-exclusions", "repair/second-pass-unprompted"):
        return grade_repair(
            out_dir,
            truth["base_quality"],
            truth["target_quality"],
            truth["grain_labels"],
            truth["exclusion_labels"],
            truth["meta"],
            untouched_mask=truth.get("untouched_mask"),
            candidate_grain_labels=truth.get("candidate_grain_labels"),
        )

    raise ValueError(f"Unhandled grader for task slug: {task_slug}")
