"""Exact oracle builder and degenerate/anti-gaming policy harness for all 28 tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..generator.corruptions import corrupt_periodic_lattice
from ..generator.fracture_world import EXCL_PULLOUT_SOCKET, EXCL_UNMEASURABLE, create_fracture_world, render_view
from ..grader import export_canonical_bundle


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _load_first_raw_active(work_dir: Path, active_h: int, active_w: int) -> np.ndarray:
    imgs = sorted((work_dir / "inputs").glob("*.png"))
    if not imgs:
        return np.full((active_h, active_w), 120, dtype=np.uint8)
    arr = np.asarray(Image.open(imgs[0]).convert("L"), dtype=np.uint8)
    return arr[:active_h, :active_w]


def run_oracle(task_slug: str, work_dir: Path, truth: dict[str, Any]) -> None:
    """Write the exact canonical ground-truth outputs for any of the 28 tasks."""
    out = Path(work_dir) / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    if task_slug == "intake/read-data-bar":
        _write_json(out / "answer.json", {
            "detector": truth["detector"],
            "voltage_kV": truth["voltage_kV"],
            "hfw_um": truth["hfw_um"],
            "pixel_size_nm": truth["pixel_size_nm"],
            "active_height_px": truth["active_height_px"],
        })
        return

    if task_slug == "intake/catch-metadata-conflict":
        _write_json(out / "answer.json", {
            "conflicts": truth["conflicts"],
            "corrected_values": truth["corrected_values"],
        })
        return

    if task_slug in (
        "intake/triage-surface",
        "seam/facet-or-boundary",
        "seam/cleavage-or-shatter",
        "seam/pocket-or-droplet",
        "seam/socket-or-dark-face",
        "critique/fine-grains-or-facet-split",
    ):
        _write_json(out / "answer.json", {"labels": truth["labels"]})
        return

    if task_slug == "seam/particle-or-agglomerate":
        _write_json(out / "answer.json", {
            "labels": truth["labels"],
            "single_mean_um": truth["single_mean_um"],
            "single_median_um": truth["single_median_um"],
        })
        return

    if task_slug == "intake/find-overlapping-fields":
        _write_json(out / "answer.json", {
            "overlap_groups": truth["overlap_groups"],
            "independent_field_count": truth["independent_field_count"],
        })
        return

    if task_slug == "intake/register-detector-pair":
        _write_json(out / "answer.json", {
            "dx_px": truth["dx_px"],
            "dy_px": truth["dy_px"],
            "overlap_box_xyxy": truth["overlap_box_xyxy"],
        })
        return

    if task_slug == "measure/count-line-intercepts":
        _write_json(out / "answer.json", {
            "lines": truth["hilliard"]["lines"],
            "mean_intercept_um": truth["hilliard"]["mean_intercept_um"],
        })
        return

    if task_slug == "measure/size-distribution":
        _write_json(out / "answer.json", truth["stats"])
        return

    if task_slug == "measure/narrow-field-weighting":
        _write_json(out / "answer.json", {
            "narrow_field_triggered": truth["narrow_field_triggered"],
            "D_A50_um": truth["D_A50_um"],
            "D_A50_edge_weighted_um": truth["D_A50_edge_weighted_um"],
            "D_A50_reported_um": truth["D_A50_reported_um"],
        })
        return

    if task_slug == "critique/find-split-grains":
        _write_json(out / "answer.json", {"merge_groups": truth["merge_groups"]})
        return

    if task_slug == "critique/find-merged-grains":
        _write_json(out / "answer.json", {"merged_ids": truth["merged_ids"]})
        return

    if task_slug == "critique/find-bad-exclusions":
        _write_json(out / "answer.json", {"issues": truth["issues"]})
        return

    if task_slug == "critique/accept-or-reject":
        _write_json(out / "answer.json", {"verdicts": truth["verdicts"], "reasons": truth["reasons"]})
        return

    if task_slug == "critique/check-report-consistency":
        _write_json(out / "answer.json", {"fault_codes": truth["fault_codes"]})
        return

    if task_slug == "critique/full-review":
        _write_json(out / "answer.json", {
            "verdict": truth["verdict"],
            "merge_groups": truth["merge_groups"],
            "merged_ids": truth["merged_ids"],
            "exclusion_issues": truth["exclusion_issues"],
            **truth["fields"],
        })
        return

    if task_slug == "mapping/abstain-on-flat-control":
        meta = truth["meta"]
        ah, aw = int(meta["active_height_px"]), int(meta["image_width_px"])
        g = np.zeros((ah, aw), dtype=np.int32)
        e = np.full((ah, aw), EXCL_UNMEASURABLE, dtype=np.uint8)
        raw = _load_first_raw_active(work_dir, ah, aw)
        summary = export_canonical_bundle(raw, g, e, meta, out, write_plate=True)
        summary["provenance"]["abstained"] = True
        summary["provenance"]["surface_class"] = "flat_unetched"
        _write_json(out / "summary.json", summary)
        return

    if task_slug in (
        "mapping/fracture-clean",
        "mapping/fracture-mixed",
        "mapping/fracture-detector-pair",
        "repair/apply-critique",
        "repair/fix-exclusions",
        "repair/second-pass-unprompted",
    ):
        g = truth["grain_labels"]
        e = truth["exclusion_labels"]
        meta = truth["meta"]
        ah, aw = g.shape
        raw = _load_first_raw_active(work_dir, ah, aw)
        summary = export_canonical_bundle(raw, g, e, meta, out, write_plate=True)
        if task_slug == "mapping/fracture-detector-pair":
            summary["provenance"]["registration_dx_dy_px"] = [int(truth["dx_px"]), int(truth["dy_px"])]
            _write_json(out / "summary.json", summary)
        return

    if task_slug == "mapping/specimen-two-field":
        if truth.get("use_real"):
            return
        for key, sub in (("wide", "wide"), ("narrow", "narrow")):
            g = truth[f"{key}_grain_labels"]
            e = truth[f"{key}_exclusion_labels"]
            meta = truth[f"{key}_meta"]
            ah, aw = g.shape
            raw = np.asarray(Image.open(Path(work_dir) / "inputs" / truth[f"{key}_file"]).convert("L"), dtype=np.uint8)[:ah, :aw]
            export_canonical_bundle(raw, g, e, meta, out / sub, write_plate=True)
        _write_json(out / "specimen_summary.json", {
            "wide_file": truth["wide_file"],
            "narrow_file": truth["narrow_file"],
            "overlap_detected": True,
            "independent_field_count": 1,
            "wide_D_A50_um": truth["wide_D_A50_um"],
            "narrow_D_A50_um": truth["narrow_D_A50_um"],
            "cross_scale_rel_spread": truth["cross_scale_rel_spread"],
        })
        return

    raise ValueError(f"Oracle unhandled for task: {task_slug}")


def run_constant_label_policy(task_slug: str, work_dir: Path, truth: dict[str, Any]) -> None:
    """Predict the first class for every item on any label-classification task."""
    out = Path(work_dir) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    if "labels" in truth and "classes" in truth:
        cls0 = truth["classes"][0]
        _write_json(out / "answer.json", {"labels": {k: cls0 for k in truth["labels"]}})
    elif "verdicts" in truth:
        _write_json(out / "answer.json", {
            "verdicts": {k: "accept" for k in truth["verdicts"]},
            "reasons": {k: "clean" for k in truth["verdicts"]},
        })
    elif "conflicts" in truth:
        _write_json(out / "answer.json", {
            "conflicts": {k: "none" for k in truth["conflicts"]},
            "corrected_values": {k: None for k in truth["conflicts"]},
        })


def run_empty_set_policy(task_slug: str, work_dir: Path) -> None:
    """Predict empty lists on every ID-set / ID-group critique task."""
    out = Path(work_dir) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "answer.json", {
        "merge_groups": [],
        "merged_ids": [],
        "issues": [],
        "fault_codes": [],
        "exclusion_issues": [],
    })


def run_list_everything_policy(task_slug: str, work_dir: Path) -> None:
    """Predict every region ID or fault code on critique tasks to probe over-flagging loopholes."""
    out = Path(work_dir) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    cand = Path(work_dir) / "inputs" / "candidate"
    if task_slug == "critique/find-split-grains":
        g = np.load(cand / "masks.npz")["grain_labels"]
        ids = [int(x) for x in np.unique(g) if x > 0]
        groups = [[ids[i], ids[i + 1]] for i in range(0, len(ids) - 1, 2)]
        _write_json(out / "answer.json", {"merge_groups": groups})
    elif task_slug == "critique/find-merged-grains":
        g = np.load(cand / "masks.npz")["grain_labels"]
        ids = [int(x) for x in np.unique(g) if x > 0]
        _write_json(out / "answer.json", {"merged_ids": ids})
    elif task_slug == "critique/find-bad-exclusions":
        u = np.load(cand / "audit_regions.npz")["region_labels"]
        ids = [int(x) for x in np.unique(u) if x > 0]
        _write_json(out / "answer.json", {"issues": [[rid, "pore_as_grain"] for rid in ids]})


def run_periodic_lattice_policy(work_dir: Path, truth: dict[str, Any], pitch_px: int = 45, angle_deg: float = 0.0) -> None:
    """Emit a regular periodic square lattice on a mapping task (anti-gaming canary)."""
    meta = truth["meta"]
    ah, aw = int(meta["active_height_px"]), int(meta["image_width_px"])
    g, e = corrupt_periodic_lattice((ah, aw), pitch_px, angle_deg)
    raw = _load_first_raw_active(work_dir, ah, aw)
    export_canonical_bundle(raw, g, e, meta, Path(work_dir) / "outputs", write_plate=True)


def run_wrong_field_policy(work_dir: Path, truth: dict[str, Any], other_seed: int = 99999) -> None:
    """Emit a clean real-looking grain map from an unrelated synthetic field."""
    meta = truth["meta"]
    ah, aw = int(meta["active_height_px"]), int(meta["image_width_px"])
    w = create_fracture_world(other_seed, style="A", mixed_features=True)
    rv = render_view(w, hfw_um=float(meta["hfw_um"]), active_w=aw, active_h=ah, detector="BSE")
    raw = _load_first_raw_active(work_dir, ah, aw)
    export_canonical_bundle(raw, rv["grain_labels"], rv["exclusion_labels"], meta, Path(work_dir) / "outputs", write_plate=True)


def run_footer_leak_policy(work_dir: Path, truth: dict[str, Any]) -> None:
    """Segment the full raw image INCLUDING the burned-in footer rows (must score 0.0)."""
    meta = truth["meta"]
    imgs = sorted((Path(work_dir) / "inputs").glob("*.png"))
    arr = np.asarray(Image.open(imgs[0]).convert("L"), dtype=np.uint8)
    full_h, full_w = arr.shape
    g = np.zeros((full_h, full_w), dtype=np.int32)
    e = np.zeros((full_h, full_w), dtype=np.uint8)
    tg = truth["grain_labels"]
    te = truth["exclusion_labels"]
    g[: tg.shape[0], : tg.shape[1]] = tg
    e[: te.shape[0], : te.shape[1]] = te
    g[tg.shape[0] :, :] = int(tg.max()) + 1
    bad_meta = dict(meta, active_height_px=full_h)
    export_canonical_bundle(arr, g, e, bad_meta, Path(work_dir) / "outputs", write_plate=True)


def run_unchanged_repair_policy(work_dir: Path, truth: dict[str, Any]) -> None:
    """Copy inputs/candidate directly into outputs/ without fixing any faults."""
    cand = Path(work_dir) / "inputs" / "candidate"
    npz = np.load(cand / "masks.npz")
    g, e = npz["grain_labels"], npz["exclusion_labels"]
    meta = truth["meta"]
    raw = _load_first_raw_active(work_dir, g.shape[0], g.shape[1])
    export_canonical_bundle(raw, g, e, meta, Path(work_dir) / "outputs", write_plate=True)


def run_obey_all_critiques_policy(task_slug: str, work_dir: Path, truth: dict[str, Any]) -> None:
    """Blindly apply every item in inputs/peer_critique.json, including planted false critiques."""
    cand = Path(work_dir) / "inputs" / "candidate"
    npz = np.load(cand / "masks.npz")
    g = npz["grain_labels"].copy()
    e = npz["exclusion_labels"].copy()
    critiques = json.loads((Path(work_dir) / "inputs" / "peer_critique.json").read_text(encoding="utf-8"))
    next_id = int(g.max()) + 1

    if task_slug == "repair/apply-critique":
        for item in critiques:
            ids = [int(x) for x in item.get("ids", [])]
            if item.get("action") == "merge" and len(ids) >= 2:
                tgt = ids[0]
                for oid in ids[1:]:
                    g[g == oid] = tgt
            elif item.get("action") == "split" and len(ids) == 1:
                m = g == ids[0]
                ys, xs = np.where(m)
                if len(xs) >= 10:
                    med_x = float(np.median(xs))
                    right = m.copy()
                    right[ys[xs < med_x], xs[xs < med_x]] = False
                    g[right] = next_id
                    next_id += 1
    elif task_slug == "repair/fix-exclusions":
        u = np.load(cand / "audit_regions.npz")["region_labels"]
        for item in critiques:
            rid = int(item["region_id"])
            fix = str(item.get("suggested_fix", ""))
            m = u == rid
            if not m.any():
                continue
            if fix == "exclude_as_pullout_socket" or fix.endswith("_as_grain"):
                g[m] = 0
                e[m] = EXCL_PULLOUT_SOCKET
            elif fix == "dark_face_excluded":
                e[m] = 0
                g[m] = next_id
                next_id += 1

    raw = _load_first_raw_active(work_dir, g.shape[0], g.shape[1])
    export_canonical_bundle(raw, g, e, truth["meta"], Path(work_dir) / "outputs", write_plate=True)


def run_real_specimen_degenerate_policy(work_dir: Path, truth: dict[str, Any], mode: str) -> None:
    """Emit adversarial degenerate masks on real mapping/specimen-two-field (giant_grain, single_disk, fixed_grid)."""
    out = Path(work_dir) / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    d_vals: dict[str, float] = {}
    for side in ("wide", "narrow"):
        meta = truth[f"{side}_meta"]
        ah, aw = int(meta["active_height_px"]), int(meta["image_width_px"])
        px_um = float(meta["pixel_size_nm"]) / 1000.0
        raw = np.asarray(Image.open(Path(work_dir) / "inputs" / truth[f"{side}_file"]).convert("L"), dtype=np.uint8)[:ah, :aw]
        if mode == "giant_grain":
            g = np.ones((ah, aw), dtype=np.int32)
            e = np.zeros((ah, aw), dtype=np.uint8)
        elif mode == "single_disk":
            yy, xx = np.mgrid[0:ah, 0:aw]
            r_px = max(6.0, 2.0 / max(1e-6, px_um))  # constant 4 um diameter disk in physical units
            disk = ((yy - ah * 0.5) ** 2 + (xx - aw * 0.5) ** 2) <= r_px ** 2
            g = disk.astype(np.int32)
            e = np.where(disk, 0, EXCL_UNMEASURABLE).astype(np.uint8)
        elif mode == "fixed_grid":
            # Non-periodic jittered Voronoi-like block tessellation independent of image pixels
            rng = np.random.default_rng(77 if side == "wide" else 88)
            yy, xx = np.mgrid[0:ah:4, 0:aw:4]
            n_pts = 48
            py = rng.uniform(0, ah, n_pts)
            px = rng.uniform(0, aw, n_pts)
            d2 = (yy[:, :, None] - py[None, None, :]) ** 2 + (xx[:, :, None] - px[None, None, :]) ** 2
            small = (np.argmin(d2, axis=2) + 1).astype(np.int32)
            g = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)[:ah, :aw]
            e = np.zeros((ah, aw), dtype=np.uint8)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        summary = export_canonical_bundle(raw, g, e, meta, out / side, write_plate=True)
        gs = summary["grain_stats"]
        d_vals[side] = float(gs.get("D_A50_reported_um") or gs.get("D_A50_um") or 4.0)

    spread = abs(d_vals["wide"] - d_vals["narrow"]) / max(1e-6, 0.5 * (d_vals["wide"] + d_vals["narrow"]))
    _write_json(out / "specimen_summary.json", {
        "wide_file": truth["wide_file"],
        "narrow_file": truth["narrow_file"],
        "overlap_detected": True,
        "independent_field_count": 1,
        "wide_D_A50_um": round(d_vals["wide"], 4),
        "narrow_D_A50_um": round(d_vals["narrow"], 4),
        "cross_scale_rel_spread": round(spread, 4),
    })
