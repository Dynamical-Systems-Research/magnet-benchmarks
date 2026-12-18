"""Deterministic mask, report, and critique corruptions with exact planted defect records."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

from .fracture_world import (
    EXCL_AMBIGUOUS_CLEAVAGE,
    EXCL_DEBRIS_DUST,
    EXCL_NONE,
    EXCL_PULLOUT_SOCKET,
    EXCL_VOID_PORE,
)


def permute_label_ids(
    labels: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[int, int]]:
    """Randomly permute all positive integer IDs to eliminate generation-order side channels."""
    uniq = np.unique(labels[labels > 0])
    if len(uniq) == 0:
        return labels.copy(), {}
    perm = rng.permutation(np.arange(1, len(uniq) + 1, dtype=np.int32))
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lut[uniq] = perm
    mapping = {int(old): int(new) for old, new in zip(uniq.tolist(), perm.tolist())}
    return lut[labels], mapping


def build_adjacency(labels: np.ndarray) -> set[tuple[int, int]]:
    """Return sorted adjacent positive label pairs."""
    pairs: set[tuple[int, int]] = set()
    for a, b in ((labels[:-1, :], labels[1:, :]), (labels[:, :-1], labels[:, 1:])):
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        p1 = np.minimum(a[m], b[m])
        p2 = np.maximum(a[m], b[m])
        codes = np.unique(p1.astype(np.int64) * 100000 + p2.astype(np.int64))
        for c in codes:
            pairs.add((int(c // 100000), int(c % 100000)))
    return pairs


def render_numbered_overlay(
    active_image: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    *,
    exclusion_labels: np.ndarray | None = None,
    highlight_ids: set[int] | None = None,
) -> None:
    """Render crisp grayscale overlay with boundaries and legible region ID numbers."""
    h, w = active_image.shape
    rgb = cv2.cvtColor(active_image, cv2.COLOR_GRAY2RGB)
    if exclusion_labels is not None:
        colors = {
            EXCL_VOID_PORE: (210, 50, 50),
            EXCL_PULLOUT_SOCKET: (60, 120, 230),
            EXCL_DEBRIS_DUST: (230, 190, 40),
            EXCL_AMBIGUOUS_CLEAVAGE: (190, 70, 210),
        }
        for code, col in colors.items():
            m = exclusion_labels == code
            if m.any():
                rgb[m] = (0.55 * rgb[m] + 0.45 * np.array(col)).astype(np.uint8)

    b = np.zeros((h, w), dtype=bool)
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    rgb[b] = (30, 225, 255)

    slices = ndi.find_objects(np.maximum(labels, 0))
    for rid in [int(x) for x in np.unique(labels) if x > 0]:
        sl = slices[rid - 1]
        if sl is None:
            continue
        ys, xs = np.where(labels[sl] == rid)
        if len(xs) < 18:
            continue
        cx = int(round(xs.mean() + sl[1].start))
        cy = int(round(ys.mean() + sl[0].start))
        color = (255, 240, 40) if (highlight_ids and rid in highlight_ids) else (255, 255, 255)
        cv2.putText(rgb, str(rid), (max(2, cx - 10), max(10, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(rgb, str(rid), (max(2, cx - 10), max(10, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def corrupt_split_facets(
    grain_labels: np.ndarray,
    facet_labels: np.ndarray,
    n_crystals: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[list[int]]]:
    """Split n_crystals multi-facet grains into their true sub-facets, returning planted merge groups."""
    out = grain_labels.copy()
    next_id = int(out.max()) + 1
    candidates: list[tuple[int, list[int]]] = []
    for gid in [int(x) for x in np.unique(grain_labels) if x > 0]:
        fids = [int(f) for f in np.unique(facet_labels[grain_labels == gid]) if f > 0]
        valid_f = [f for f in fids if int(np.count_nonzero((grain_labels == gid) & (facet_labels == f))) >= 45]
        if len(valid_f) >= 2:
            candidates.append((gid, valid_f))

    rng.shuffle(candidates)
    planted_groups: list[list[int]] = []
    for gid, fids in candidates[:n_crystals]:
        group_ids = [gid]
        for extra_f in fids[1:]:
            m = (grain_labels == gid) & (facet_labels == extra_f)
            if int(m.sum()) < 45:
                continue
            out[m] = next_id
            group_ids.append(next_id)
            next_id += 1
        if len(group_ids) >= 2:
            planted_groups.append(sorted(group_ids))
    return out, planted_groups


def corrupt_merge_neighbors(
    grain_labels: np.ndarray,
    n_merges: int,
    rng: np.random.Generator,
    *,
    forbidden_ids: set[int] | None = None,
) -> tuple[np.ndarray, list[int], list[tuple[int, int]]]:
    """Merge n_merges adjacent distinct grains across true walls; return mutated IDs and pairs."""
    out = grain_labels.copy()
    adj = sorted(build_adjacency(out))
    rng.shuffle(adj)
    used: set[int] = set(forbidden_ids or set())
    merged_ids: list[int] = []
    merged_pairs: list[tuple[int, int]] = []
    for a, b in adj:
        if a in used or b in used:
            continue
        if int(np.count_nonzero(out == a)) < 80 or int(np.count_nonzero(out == b)) < 80:
            continue
        out[out == b] = a
        used.update({a, b})
        merged_ids.append(a)
        merged_pairs.append((a, b))
        if len(merged_ids) >= n_merges:
            break
    return out, sorted(merged_ids), merged_pairs


def corrupt_carve_thin_moats(
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    n_walls: int,
    rng: np.random.Generator,
    *,
    forbidden_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Carve 2-px thin dark-moat strips along n_walls grain boundaries as fake void exclusions."""
    g = grain_labels.copy()
    e = exclusion_labels.copy()
    adj = sorted(build_adjacency(g))
    rng.shuffle(adj)
    used: set[int] = set(forbidden_ids or set())
    moat_masks: list[np.ndarray] = []
    for a, b in adj:
        if len(moat_masks) >= n_walls:
            break
        if a in used or b in used:
            continue
        ma = (g == a).astype(np.uint8)
        mb = (g == b).astype(np.uint8)
        wall = (cv2.dilate(ma, np.ones((3, 3), np.uint8)) > 0) & (mb > 0)
        if int(wall.sum()) < 22:
            continue
        g[wall] = 0
        e[wall] = EXCL_VOID_PORE
        used.update({a, b})
        moat_masks.append(wall)
    return g, e, moat_masks


def corrupt_periodic_lattice(
    shape: tuple[int, int],
    pitch_px: int,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a rotated periodic square-grid segmentation pattern for anti-gaming checks."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rad = math.radians(angle_deg)
    u = xx * math.cos(rad) + yy * math.sin(rad)
    v = -xx * math.sin(rad) + yy * math.cos(rad)
    ci = np.floor(u / float(pitch_px)).astype(np.int32)
    cj = np.floor(v / float(pitch_px)).astype(np.int32)
    ci -= int(ci.min())
    cj -= int(cj.min())
    raw = ci * (int(cj.max()) + 2) + cj + 1
    uniq = np.unique(raw)
    lut = np.zeros(int(raw.max()) + 1, dtype=np.int32)
    lut[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    g = lut[raw]
    e = np.zeros((h, w), dtype=np.uint8)
    return g, e


def corrupt_exclusions(
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    dark_face_gids: list[int],
    rng: np.random.Generator,
    *,
    forbidden_ids: set[int] | None = None,
    n_per_class: int = 1,
    n_dark_max: int = 2,
    n_moats_range: tuple[int, int] = (1, 2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, str]]]:
    """Plant mixed exclusion faults and return (g, e, unified_region_ids, [(region_id, issue)]).

    unified_region_ids assigns every solid grain AND every macro-exclusion connected component
    (including carved thin moats) a unique positive integer ID so every planted issue points to
    one exact visible region ID.
    """
    g = grain_labels.copy()
    e = exclusion_labels.copy()
    forb = set(forbidden_ids or set())
    next_id = int(g.max()) + 1
    planted: list[tuple[int, str]] = []

    # 1. Relabel 1..n_per_class true exclusions per class (pore, socket, pocket/debris) as fake solid grains
    for code, issue in (
        (EXCL_VOID_PORE, "pore_as_grain"),
        (EXCL_PULLOUT_SOCKET, "socket_as_grain"),
        (EXCL_DEBRIS_DUST, "pocket_or_debris_as_grain"),
    ):
        em = (e == code).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(em, connectivity=4)
        ccs = [c for c in range(1, n_cc) if int(np.count_nonzero(cc == c)) >= 40]
        rng.shuffle(ccs)
        for pick in ccs[: max(1, n_per_class)]:
            m = cc == pick
            e[m] = EXCL_NONE
            g[m] = next_id
            forb.add(next_id)
            planted.append((next_id, issue))
            next_id += 1

    # 2. Wrongly exclude 1..n_dark_max shuffled dark-tilted solid crystal faces as fake pull-out sockets
    wrong_excl_masks: list[tuple[int, np.ndarray]] = []
    cands = [gid for gid in dark_face_gids if gid not in forb and int(np.count_nonzero(g == gid)) >= 60]
    rng.shuffle(cands)
    hi_d = min(n_dark_max, len(cands))
    n_dark = int(rng.integers(1, hi_d + 1)) if hi_d >= 1 else 0
    for gid in cands[:n_dark]:
        m = g == gid
        g[m] = 0
        e[m] = EXCL_PULLOUT_SOCKET
        wrong_excl_masks.append((next_id, m))
        forb.add(gid)
        planted.append((next_id, "dark_face_excluded"))
        next_id += 1

    # 3. Carve thin boundary moats and assign each carved strip its own unified region ID
    lo_m, hi_m = n_moats_range
    n_moats = int(rng.integers(lo_m, hi_m + 1)) if hi_m >= lo_m else lo_m
    g, e, moat_masks = corrupt_carve_thin_moats(g, e, n_walls=n_moats, rng=rng, forbidden_ids=forb)
    for mm in moat_masks:
        wrong_excl_masks.append((next_id, mm))
        planted.append((next_id, "thin_moat"))
        next_id += 1

    # Build unified_region_ids containing all solid grains + numbered exclusion blobs
    unified = g.copy()
    for wid, m in wrong_excl_masks:
        unified[m] = wid
    # Number remaining macro-exclusion blobs cleanly so overlay shows all regions
    rem_excl = (unified == 0) & (e > 0)
    if rem_excl.any():
        n_cc, cc = cv2.connectedComponents(rem_excl.astype(np.uint8), connectivity=4)
        for c in range(1, n_cc):
            m = cc == c
            if int(m.sum()) >= 30:
                unified[m] = next_id
                next_id += 1

    return g, e, unified, planted


REPORT_FAULT_CODES = [
    "missing_schema_key",
    "table_summary_d50_drift",
    "table_summary_count_drift",
    "pixel_accounting_not_100",
    "unassigned_pixels_nonzero",
    "double_assigned_pixels_nonzero",
    "scale_calibration_mismatch",
    "missing_underpowered_flag",
    "false_underpowered_flag",
    "planar_factor_on_fracture",
    "border_grains_in_exclusions",
    "prose_contradicts_failed_check",
]


def corrupt_report_bundle(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    n_faults: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]], str, set[str]]:
    """Inject 0..3 deterministic report consistency faults and return exact fault code set."""
    s = copy.deepcopy(summary)
    r = copy.deepcopy(rows)
    # Neutral default note avoids entailing prose_contradicts_failed_check unless explicitly planted
    note = "Report bundle exported from segmentation pipeline."
    pool = list(REPORT_FAULT_CODES)
    # Respect feasibility of underpowered faults
    n_int = int(s["grain_stats"].get("N_interior") or 0)
    if n_int < 150:
        pool.remove("false_underpowered_flag")
    else:
        pool.remove("missing_underpowered_flag")

    chosen = list(rng.choice(pool, size=min(n_faults, len(pool)), replace=False)) if n_faults > 0 else []
    # Do not combine missing_schema_key (which deletes pixel_accounting) with pixel_accounting sub-faults
    pa_sub = {"pixel_accounting_not_100", "unassigned_pixels_nonzero", "double_assigned_pixels_nonzero", "border_grains_in_exclusions"}
    if "missing_schema_key" in chosen:
        chosen = [c for c in chosen if c not in pa_sub]
    planted: set[str] = set()

    for code in chosen:
        if code == "missing_schema_key":
            s.pop("pixel_accounting", None)
        elif code == "table_summary_d50_drift" and s["grain_stats"].get("D50_um"):
            s["grain_stats"]["D50_um"] = round(float(s["grain_stats"]["D50_um"]) * 1.18, 4)
        elif code == "table_summary_count_drift":
            s["grain_stats"]["N_interior"] = int(s["grain_stats"]["N_interior"]) + 11
        elif code == "pixel_accounting_not_100" and "pixel_accounting" in s:
            s["pixel_accounting"]["sum_pct"] = 96.42
        elif code == "unassigned_pixels_nonzero" and "pixel_accounting" in s:
            s["pixel_accounting"]["unassigned_px"] = 412
        elif code == "double_assigned_pixels_nonzero" and "pixel_accounting" in s:
            s["pixel_accounting"]["double_assigned_px"] = 185
        elif code == "scale_calibration_mismatch":
            s["provenance"]["pixel_size_nm"] = round(float(s["provenance"]["pixel_size_nm"]) * 1.12, 4)
        elif code == "missing_underpowered_flag":
            s["grain_stats"]["distribution_underpowered"] = False
        elif code == "false_underpowered_flag":
            s["grain_stats"]["distribution_underpowered"] = True
        elif code == "planar_factor_on_fracture":
            s["provenance"]["planar_stereology_factor_applied"] = 1.5
            note += " Applied planar 1.5x factor directly to apparent fracture diameters."
        elif code == "border_grains_in_exclusions" and "pixel_accounting" in s:
            s["pixel_accounting"]["excluded_breakdown_px"]["border_cut"] = int(s["pixel_accounting"]["border_grains_px"])
        elif code == "prose_contradicts_failed_check":
            s["checks"] = {"scale_ok": False, "pixel_accounting_ok": True}
            note = "Verification summary: scale calibration passed all checks with zero warnings."
        else:
            continue
        planted.add(code)

    return s, r, note, planted
