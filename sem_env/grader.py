"""Pure-Python deterministic measurement reference and grading engine (< 1 s per episode).

Zero LLM calls, zero external state, zero private dependencies.
"""

from __future__ import annotations

import csv
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from .generator.fracture_world import (
    EXCL_AMBIGUOUS_CLEAVAGE,
    EXCL_DEBRIS_DUST,
    EXCL_NONE,
    EXCL_PULLOUT_SOCKET,
    EXCL_UNMEASURABLE,
    EXCL_VOID_PORE,
)

CANONICAL_CSV_COLS = [
    "id",
    "area_px",
    "area_um2",
    "ecd_um",
    "ecd_erode2px_um",
    "ecd_dilate2px_um",
    "centroid_xy",
    "is_border",
    "cleavage_flag",
]

ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def linear_weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float = 0.5) -> float:
    """Linear cumulative-weight quantile (matches canonical area-weighted median)."""
    if len(values) == 0 or float(np.sum(weights)) <= 0.0:
        return 0.0
    order = np.argsort(values)
    v = values[order].astype(np.float64)
    w = weights[order].astype(np.float64)
    cum = np.cumsum(w) / float(np.sum(w))
    return float(np.interp(q, cum, v))


def compute_grain_table(
    grain_labels: np.ndarray,
    nm_per_px: float,
    cleavage_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Compute canonical per-grain measurements directly from integer grain labels."""
    cleavage_ids = cleavage_ids or set()
    h, w = grain_labels.shape
    um_per_px = nm_per_px / 1000.0
    g = np.maximum(grain_labels.astype(np.int32), 0)
    unique_ids = [int(x) for x in np.unique(g) if x > 0]
    if not unique_ids:
        return []
    edge_ids = {
        int(x)
        for x in np.unique(np.r_[g[0], g[-1], g[:, 0], g[:, -1]])
        if x > 0
    }
    slices = ndi.find_objects(g)
    rows: list[dict[str, Any]] = []
    for gid in unique_ids:
        sl = slices[gid - 1]
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        py0, py1 = max(0, y0 - 4), min(h, y1 + 4)
        px0, px1 = max(0, x0 - 4), min(w, x1 + 4)
        sub = (g[py0:py1, px0:px1] == gid).astype(np.uint8)
        ys, xs = np.where(sub > 0)
        area_px = int(len(ys))
        area_um2 = area_px * (um_per_px ** 2)
        ecd_um = 2.0 * math.sqrt(area_um2 / math.pi)
        a_er = int(cv2.erode(sub, ELLIPSE_5X5).sum()) * (um_per_px ** 2)
        a_di = int(cv2.dilate(sub, ELLIPSE_5X5).sum()) * (um_per_px ** 2)
        ecd_er = 2.0 * math.sqrt(a_er / math.pi) if a_er > 0.0 else 0.0
        ecd_di = 2.0 * math.sqrt(a_di / math.pi)
        cx = float(xs.mean() + px0)
        cy = float(ys.mean() + py0)
        rows.append({
            "id": gid,
            "area_px": area_px,
            "area_um2": round(area_um2, 6),
            "ecd_um": round(ecd_um, 6),
            "ecd_erode2px_um": round(ecd_er, 6),
            "ecd_dilate2px_um": round(ecd_di, 6),
            "centroid_xy": f"{cx:.2f},{cy:.2f}",
            "is_border": gid in edge_ids,
            "cleavage_flag": gid in cleavage_ids,
            "_bx": float(x1 - x0),
            "_by": float(y1 - y0),
        })
    return rows


def compute_summary(
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    meta: dict[str, Any],
    cleavage_ids: set[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute canonical grain table and summary dictionary directly from arrays."""
    h, w = grain_labels.shape
    nm_per_px = float(meta["pixel_size_nm"])
    hfw_um = float(meta["hfw_um"])
    g = np.maximum(grain_labels.astype(np.int32), 0)
    e = exclusion_labels.astype(np.uint8)

    rows = compute_grain_table(g, nm_per_px, cleavage_ids=cleavage_ids)
    total_px = int(h * w)
    edge_ids = {r["id"] for r in rows if r["is_border"]}
    border_mask = np.isin(g, list(edge_ids)) if edge_ids else np.zeros((h, w), dtype=bool)
    interior_px = int(np.count_nonzero((g > 0) & ~border_mask))
    border_px = int(np.count_nonzero(border_mask))
    excl_px = int(np.count_nonzero(e > 0))
    unassigned_px = int(np.count_nonzero((g == 0) & (e == 0)))
    double_px = int(np.count_nonzero((g > 0) & (e > 0)))
    sum_pct = round(100.0 * float(np.mean((g > 0) | (e > 0))), 6) if total_px > 0 else 0.0

    excl_breakdown = {
        "void_pore": int(np.count_nonzero(e == EXCL_VOID_PORE)),
        "pullout_socket": int(np.count_nonzero(e == EXCL_PULLOUT_SOCKET)),
        "debris_dust": int(np.count_nonzero(e == EXCL_DEBRIS_DUST)),
        "ambiguous_cleavage": int(np.count_nonzero(e == EXCL_AMBIGUOUS_CLEAVAGE)),
        "unmeasurable": int(np.count_nonzero(e == EXCL_UNMEASURABLE)),
    }

    int_rows = [r for r in rows if not r["is_border"]]
    n_total = len(rows)
    n_interior = len(int_rows)
    n_border = n_total - n_interior
    abstained = bool(n_total == 0 and excl_breakdown["unmeasurable"] == total_px)

    if n_interior > 0:
        d = np.array([r["ecd_um"] for r in int_rows], dtype=np.float64)
        a = np.array([r["area_um2"] for r in int_rows], dtype=np.float64)
        d_er = np.array([r["ecd_erode2px_um"] for r in int_rows], dtype=np.float64)
        d_di = np.array([r["ecd_dilate2px_um"] for r in int_rows], dtype=np.float64)
        bx = np.array([r["_bx"] for r in int_rows], dtype=np.float64)
        by = np.array([r["_by"] for r in int_rows], dtype=np.float64)

        d_a50 = linear_weighted_quantile(d, a, 0.5)
        border_pct = 100.0 * border_px / max(1, total_px)
        narrow_trigger = bool(hfw_um <= 26.0 and n_interior < 60 and border_pct > 25.0)
        denom = np.maximum((1.0 - bx / float(w)) * (1.0 - by / float(h)), 0.05)
        w_ml = a / denom
        d_a50_ml = linear_weighted_quantile(d, w_ml, 0.5)

        grain_stats: dict[str, Any] = {
            "N_total": n_total,
            "N_interior": n_interior,
            "N_border": n_border,
            "mean_um": round(float(np.mean(d)), 4),
            "sd_um": round(float(np.std(d, ddof=1)) if n_interior > 1 else 0.0, 4),
            "D10_um": round(float(np.percentile(d, 10)), 4),
            "D50_um": round(float(np.percentile(d, 50)), 4),
            "D90_um": round(float(np.percentile(d, 90)), 4),
            "frac_below_2um": round(float(np.mean(d < 2.0)), 4),
            "D_A50_um": round(d_a50, 4),
            "narrow_field_triggered": narrow_trigger,
            "D_A50_edge_weighted_um": round(d_a50_ml, 4),
            "D_A50_reported_um": round(d_a50_ml if narrow_trigger else d_a50, 4),
            "D50_erode2px_um": round(float(np.percentile(d_er, 50)), 4),
            "D50_dilate2px_um": round(float(np.percentile(d_di, 50)), 4),
            "distribution_underpowered": bool(n_interior < 150),
        }
    else:
        grain_stats = {
            "N_total": n_total,
            "N_interior": 0,
            "N_border": n_border,
            "mean_um": None,
            "sd_um": None,
            "D10_um": None,
            "D50_um": None,
            "D90_um": None,
            "frac_below_2um": None,
            "D_A50_um": None,
            "narrow_field_triggered": False,
            "D_A50_edge_weighted_um": None,
            "D_A50_reported_um": None,
            "D50_erode2px_um": None,
            "D50_dilate2px_um": None,
            "distribution_underpowered": True,
        }

    summary = {
        "schema_version": "SEM_ENV_V1",
        "provenance": {
            "detector": meta.get("detector", "BSE"),
            "voltage_kV": float(meta.get("voltage_kV", 7.5)),
            "hfw_um": round(hfw_um, 4),
            "pixel_size_nm": round(nm_per_px, 6),
            "active_roi_wh_px": [int(w), int(h)],
            "active_height_px": int(h),
            "surface_class": "flat_unetched" if abstained else str(meta.get("surface_class", "fracture")),
            "abstained": abstained,
        },
        "pixel_accounting": {
            "total_active_px": total_px,
            "interior_grains_px": interior_px,
            "border_grains_px": border_px,
            "excluded_total_px": excl_px,
            "excluded_breakdown_px": excl_breakdown,
            "unassigned_px": unassigned_px,
            "double_assigned_px": double_px,
            "sum_pct": sum_pct,
        },
        "grain_stats": grain_stats,
    }
    return rows, summary


def export_canonical_bundle(
    active_image: np.ndarray,
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    meta: dict[str, Any],
    out_dir: Path,
    *,
    cleavage_ids: set[int] | None = None,
    pass1_labels: np.ndarray | None = None,
    write_plate: bool = True,
) -> dict[str, Any]:
    """Write canonical masks.npz, grains.csv, summary.json, and optional audit_plate.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, summary = compute_summary(grain_labels, exclusion_labels, meta, cleavage_ids=cleavage_ids)

    npz_payload: dict[str, np.ndarray] = {
        "grain_labels": grain_labels.astype(np.int32),
        "exclusion_labels": exclusion_labels.astype(np.uint8),
    }
    if pass1_labels is not None:
        npz_payload["pass1_labels"] = pass1_labels.astype(np.int32)
    np.savez_compressed(out_dir / "masks.npz", **npz_payload)

    with (out_dir / "grains.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANONICAL_CSV_COLS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in CANONICAL_CSV_COLS})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if write_plate:
        render_audit_plate(active_image, grain_labels, exclusion_labels, rows, out_dir / "audit_plate.png")
    return summary


def render_audit_plate(
    active_image: np.ndarray,
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Render a crisp 4-panel visual check plate."""
    h, w = active_image.shape
    boundaries = np.zeros((h, w), dtype=bool)
    boundaries[:-1, :] |= grain_labels[:-1, :] != grain_labels[1:, :]
    boundaries[:, :-1] |= grain_labels[:, :-1] != grain_labels[:, 1:]

    rgb = cv2.cvtColor(active_image, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    overlay[boundaries] = (40, 220, 255)

    excl_vis = rgb.copy()
    palette = {
        EXCL_VOID_PORE: (230, 50, 50),
        EXCL_PULLOUT_SOCKET: (50, 120, 240),
        EXCL_DEBRIS_DUST: (245, 200, 40),
        EXCL_AMBIGUOUS_CLEAVAGE: (200, 70, 220),
        EXCL_UNMEASURABLE: (160, 160, 160),
    }
    for code, color in palette.items():
        m = exclusion_labels == code
        if m.any():
            excl_vis[m] = (0.45 * excl_vis[m] + 0.55 * np.array(color)).astype(np.uint8)

    fig, axes = plt.subplots(2, 2, figsize=(10.24, 6.84), dpi=100)
    axes[0, 0].imshow(active_image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Raw Active Field", fontsize=9)
    axes[0, 1].imshow(overlay)
    axes[0, 1].set_title(f"Grain Contours (N={len(rows)})", fontsize=9)
    axes[1, 0].imshow(excl_vis)
    axes[1, 0].set_title("Exclusions", fontsize=9)
    int_d = [r["ecd_um"] for r in rows if not r["is_border"]]
    if int_d:
        axes[1, 1].hist(int_d, bins=min(20, max(5, len(int_d) // 4)), color="#3b82f6", edgecolor="black")
    axes[1, 1].set_title("Interior Grain ECD (um)", fontsize=9)
    axes[1, 1].set_xlabel("ECD (um)", fontsize=8)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def evaluate_hilliard_lines(
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    lines: list[dict[str, Any]],
    nm_per_px: float,
) -> dict[str, Any]:
    """Compute exact porous Hilliard intercept counts along calibrated test lines."""
    um_per_px = nm_per_px / 1000.0
    h, w = grain_labels.shape
    per_line: list[dict[str, Any]] = []
    tot_solid_um = 0.0
    tot_denom = 0.0

    for line in lines:
        x0, y0, x1, y1 = float(line["x0"]), float(line["y0"]), float(line["x1"]), float(line["y1"])
        dist_px = math.hypot(x1 - x0, y1 - y0)
        n_samp = max(2, int(round(dist_px * 2.0)))
        xs = np.clip(np.round(np.linspace(x0, x1, n_samp)).astype(int), 0, w - 1)
        ys = np.clip(np.round(np.linspace(y0, y1, n_samp)).astype(int), 0, h - 1)
        step_um = (dist_px * um_per_px) / max(1, n_samp - 1)

        g_seq = grain_labels[ys, xs]
        e_seq = exclusion_labels[ys, xs]
        solid = (g_seq > 0) & (e_seq == 0)

        # Collapse consecutive identical states into runs; absorb tiny < 3 px glitches
        states = np.where(solid, g_seq, -1)
        runs: list[list[int]] = []
        for s in states.tolist():
            if runs and runs[-1][0] == s:
                runs[-1][1] += 1
            else:
                runs.append([s, 1])
        # Absorb tiny noise blips (< 6 half-pixel samples = < 3 px)
        cleaned: list[list[int]] = []
        for st, cnt in runs:
            if cnt < 6 and cleaned:
                cleaned[-1][1] += cnt
            elif cleaned and cleaned[-1][0] == st:
                cleaned[-1][1] += cnt
            else:
                cleaned.append([st, cnt])

        n_gb = 0
        n_se = 0
        for (s1, _), (s2, _) in zip(cleaned, cleaned[1:]):
            if s1 > 0 and s2 > 0 and s1 != s2:
                n_gb += 1
            elif (s1 > 0 and s2 < 0) or (s1 < 0 and s2 > 0):
                n_se += 1

        solid_um = float(solid.sum()) * step_um
        excl_um = float((~solid).sum()) * step_um
        denom = n_gb + 0.5 * n_se
        l_bar = (solid_um / denom) if denom > 0.0 else 0.0
        tot_solid_um += solid_um
        tot_denom += denom
        per_line.append({
            "line_id": line.get("id", ""),
            "n_boundaries": int(n_gb),
            "n_solid_excl": int(n_se),
            "solid_length_um": round(solid_um, 4),
            "excluded_length_um": round(excl_um, 4),
            "mean_intercept_um": round(l_bar, 4),
        })

    pooled = (tot_solid_um / tot_denom) if tot_denom > 0.0 else 0.0
    return {"lines": per_line, "mean_intercept_um": round(pooled, 4)}


def detect_thin_moats(
    exclusion_labels: np.ndarray,
    nm_per_px: float,
    grain_labels: np.ndarray | None = None,
) -> int:
    """Count thin excluded intergranular boundary moats (< 0.35 um wide and > 1.0 um long)."""
    um_per_px = nm_per_px / 1000.0
    h, w = exclusion_labels.shape
    count = 0
    k3 = np.ones((3, 3), dtype=np.uint8)
    for code in (EXCL_VOID_PORE, EXCL_PULLOUT_SOCKET, EXCL_DEBRIS_DUST, EXCL_AMBIGUOUS_CLEAVAGE):
        em = exclusion_labels == code
        if not em.any():
            continue
        n_cc, cc = cv2.connectedComponents(em.astype(np.uint8), connectivity=8)
        if n_cc <= 1:
            continue
        dt = ndi.distance_transform_edt(em)
        max_dts = ndi.maximum(dt, labels=cc, index=np.arange(1, n_cc))
        slices = ndi.find_objects(cc)
        for idx, max_dt in enumerate(np.atleast_1d(max_dts), start=1):
            max_w_um = 2.0 * float(max_dt) * um_per_px
            if max_w_um >= 0.35:
                continue
            sl = slices[idx - 1]
            if sl is None:
                continue
            span_px = math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
            if span_px * um_per_px <= 1.0:
                continue
            if grain_labels is not None:
                # True carved boundary moats lie between >= 2 distinct solid grains (not single border clips)
                r0, r1 = max(0, sl[0].start - 1), min(h, sl[0].stop + 1)
                c0, c1 = max(0, sl[1].start - 1), min(w, sl[1].stop + 1)
                cm = (cc[r0:r1, c0:c1] == idx).astype(np.uint8)
                dil = (cv2.dilate(cm, k3) > 0) & (cm == 0)
                nbrs = grain_labels[r0:r1, c0:c1][dil]
                nbrs = nbrs[nbrs > 0]
                if len(np.unique(nbrs)) < 2:
                    continue
            count += 1
    return count


def detect_periodicity_score(grain_labels: np.ndarray) -> float:
    """Return max radial-annulus FFT peak-to-median ratio on boundaries (flags synthetic grids).

    Natural grain mosaics stay around 15..80; periodic square/hex/rotated lattices exceed 10^5.
    """
    h, w = grain_labels.shape
    if h < 32 or w < 32 or int(grain_labels.max()) < 4:
        return 0.0
    b = np.zeros((h, w), dtype=np.float32)
    b[:-1, :] = np.maximum(b[:-1, :], (grain_labels[:-1, :] != grain_labels[1:, :]).astype(np.float32))
    b[:, :-1] = np.maximum(b[:, :-1], (grain_labels[:, :-1] != grain_labels[:, 1:]).astype(np.float32))
    b -= float(b.mean())
    if float(np.std(b)) < 1e-6:
        return 0.0
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(b * win))) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    best = 0.0
    max_r = max(10, min(h, w) // 3)
    for r0 in range(6, max_r, 4):
        m = (rad >= r0) & (rad < r0 + 4)
        vals = spec[m]
        if len(vals) < 16:
            continue
        med = float(np.median(vals))
        pk = float(vals.max())
        best = max(best, pk / max(med, 1e-9))
    return float(best)


def panoptic_grain_match(pred_labels: np.ndarray, true_labels: np.ndarray) -> dict[str, float]:
    """Compute Panoptic Quality (IoU > 0.5) between predicted and true grain masks in one bincount."""
    p = np.maximum(pred_labels.astype(np.int32), 0)
    t = np.maximum(true_labels.astype(np.int32), 0)
    if p.shape != t.shape:
        return {"pq": 0.0, "sq": 0.0, "rq": 0.0, "tp": 0, "fp": 0, "fn": 0}
    max_t = int(t.max())
    max_p = int(p.max())
    if max_t == 0 and max_p == 0:
        return {"pq": 1.0, "sq": 1.0, "rq": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if max_t == 0 or max_p == 0:
        return {"pq": 0.0, "sq": 0.0, "rq": 0.0, "tp": 0, "fp": max_p, "fn": max_t}

    p_areas = np.bincount(p.ravel())
    t_areas = np.bincount(t.ravel())
    stride = max_t + 1
    both = (p > 0) & (t > 0)
    pair_codes = p[both].astype(np.int64) * stride + t[both].astype(np.int64)
    uniq, inters = np.unique(pair_codes, return_counts=True)

    sum_iou = 0.0
    tp = 0
    matched_p: set[int] = set()
    matched_t: set[int] = set()
    for code, inter in zip(uniq, inters):
        pid = int(code // stride)
        tid = int(code % stride)
        union = int(p_areas[pid]) + int(t_areas[tid]) - int(inter)
        iou = float(inter) / float(union) if union > 0 else 0.0
        if iou > 0.5 and pid not in matched_p and tid not in matched_t:
            matched_p.add(pid)
            matched_t.add(tid)
            sum_iou += iou
            tp += 1

    n_p = int(np.count_nonzero(p_areas[1:] > 0))
    n_t = int(np.count_nonzero(t_areas[1:] > 0))
    fp = n_p - tp
    fn = n_t - tp
    denom = tp + 0.5 * fp + 0.5 * fn
    pq = (sum_iou / denom) if denom > 0.0 else 0.0
    sq = (sum_iou / tp) if tp > 0 else 0.0
    rq = (tp / denom) if denom > 0.0 else 0.0
    return {"pq": round(pq, 4), "sq": round(sq, 4), "rq": round(rq, 4), "tp": tp, "fp": fp, "fn": fn}


def exclusion_iou_score(pred_excl: np.ndarray, true_excl: np.ndarray) -> float:
    """Micro-averaged IoU across macro-exclusion classes 1..4 (1.0 when both empty)."""
    if pred_excl.shape != true_excl.shape:
        return 0.0
    inter_sum = 0
    union_sum = 0
    for code in (EXCL_VOID_PORE, EXCL_PULLOUT_SOCKET, EXCL_DEBRIS_DUST, EXCL_AMBIGUOUS_CLEAVAGE):
        pm = pred_excl == code
        tm = true_excl == code
        inter_sum += int(np.count_nonzero(pm & tm))
        union_sum += int(np.count_nonzero(pm | tm))
    if union_sum == 0:
        return 1.0
    return round(float(inter_sum) / float(union_sum), 4)


# ---------------------------------------------------------------------------
# Seven deterministic answer-type graders
# ---------------------------------------------------------------------------


def grade_labels(
    pred_map: dict[str, str],
    truth_map: dict[str, str],
    classes: list[str],
) -> dict[str, Any]:
    """Chance-corrected macro recall in [0, 1] so constant answers score 0.0."""
    present_classes = [c for c in classes if any(v == c for v in truth_map.values())]
    if not present_classes:
        return {"score": 1.0, "passed": True, "hard_fails": [], "parts": {}, "tags": []}
    recalls = []
    for c in present_classes:
        keys = [k for k, v in truth_map.items() if v == c]
        hits = sum(1 for k in keys if str(pred_map.get(k, "")).strip().lower() == c.lower())
        recalls.append(hits / len(keys))
    macro_recall = float(np.mean(recalls))
    chance = 1.0 / float(len(present_classes))
    skill = max(0.0, (macro_recall - chance) / max(1e-9, 1.0 - chance))
    exact_acc = sum(
        1 for k, v in truth_map.items() if str(pred_map.get(k, "")).strip().lower() == v.lower()
    ) / max(1, len(truth_map))
    return {
        "score": round(skill, 4),
        "passed": bool(skill >= 0.80),
        "hard_fails": [],
        "parts": {"macro_recall": round(macro_recall, 4), "accuracy": round(exact_acc, 4), "label_skill": round(skill, 4)},
        "tags": [],
    }


def grade_id_set(pred_items: set[Any], truth_items: set[Any]) -> dict[str, Any]:
    """Exact F1 over ID sets (1.0 when both are empty)."""
    if not pred_items and not truth_items:
        f1 = prec = rec = 1.0
    elif not pred_items or not truth_items:
        f1 = prec = rec = 0.0
    else:
        tp = len(pred_items & truth_items)
        prec = tp / len(pred_items)
        rec = tp / len(truth_items)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "score": round(f1, 4),
        "passed": bool(f1 >= 0.80),
        "hard_fails": [],
        "parts": {"precision": round(prec, 4), "recall": round(rec, 4), "set_f1": round(f1, 4)},
        "tags": [],
    }


def _groups_to_pairs(groups: list[list[int]]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for grp in groups:
        if not isinstance(grp, list):
            continue
        clean_set: set[int] = set()
        for x in grp:
            try:
                clean_set.add(int(x))
            except (TypeError, ValueError):
                continue
        for a, b in combinations(sorted(clean_set), 2):
            pairs.add((a, b))
    return pairs


def grade_id_groups(pred_groups: list[list[int]], truth_groups: list[list[int]]) -> dict[str, Any]:
    """Exact pairwise F1 over region-ID merge or overlap groups."""
    p_pairs = _groups_to_pairs(pred_groups)
    t_pairs = _groups_to_pairs(truth_groups)
    res = grade_id_set(p_pairs, t_pairs)
    res["parts"]["pair_f1"] = res["parts"].pop("set_f1")
    return res


def grade_fields(
    pred: dict[str, Any],
    truth: dict[str, Any],
    specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fraction of required numeric, boolean, or categorical fields within tolerance."""
    hits = 0
    per_field: dict[str, bool] = {}
    for key, spec in specs.items():
        if key not in pred or pred[key] is None:
            per_field[key] = False
            continue
        kind = spec.get("kind", "rel")
        pv = pred[key]
        tv = truth[key]
        ok = False
        if kind == "exact_str":
            ok = str(pv).strip().lower() == str(tv).strip().lower()
        elif kind == "bool":
            ok = bool(pv) is bool(tv)
        elif kind == "abs":
            try:
                ok = abs(float(pv) - float(tv)) <= float(spec["tol"])
            except (TypeError, ValueError):
                ok = False
        else:  # rel
            try:
                tf = float(tv)
                pf = float(pv)
                tol = max(float(spec.get("abs_floor", 1e-3)), float(spec["tol"]) * abs(tf))
                ok = abs(pf - tf) <= tol
            except (TypeError, ValueError):
                ok = False
        per_field[key] = ok
        if ok:
            hits += 1
    frac = hits / max(1, len(specs))
    return {
        "score": round(frac, 4),
        "passed": bool(frac >= 0.80),
        "hard_fails": [],
        "parts": {"field_fraction": round(frac, 4), "fields_ok": per_field},
        "tags": [],
    }


def _check_4_connected(grain_labels: np.ndarray) -> tuple[list[int], int]:
    """Return (disconnected_grain_ids, max_detached_fragment_px)."""
    disconn: list[int] = []
    max_frag_px = 0
    g = np.maximum(grain_labels.astype(np.int32), 0)
    slices = ndi.find_objects(g)
    for gid in [int(x) for x in np.unique(g) if x > 0]:
        sl = slices[gid - 1]
        if sl is None:
            continue
        sub = (g[sl] == gid).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(sub, connectivity=4)
        if n_cc > 2:
            disconn.append(gid)
            areas = sorted(np.bincount(cc.ravel())[1:].tolist(), reverse=True)
            if len(areas) >= 2:
                max_frag_px = max(max_frag_px, int(areas[1]))
    return disconn, max_frag_px


def _standard_eval_lines(w: int, h: int) -> list[dict[str, Any]]:
    return [
        {"id": "H1", "x0": int(0.05 * w), "y0": int(0.25 * h), "x1": int(0.95 * w), "y1": int(0.25 * h)},
        {"id": "H2", "x0": int(0.05 * w), "y0": int(0.50 * h), "x1": int(0.95 * w), "y1": int(0.50 * h)},
        {"id": "H3", "x0": int(0.05 * w), "y0": int(0.75 * h), "x1": int(0.95 * w), "y1": int(0.75 * h)},
        {"id": "V1", "x0": int(0.25 * w), "y0": int(0.05 * h), "x1": int(0.25 * w), "y1": int(0.95 * h)},
        {"id": "V2", "x0": int(0.50 * w), "y0": int(0.05 * h), "x1": int(0.50 * w), "y1": int(0.95 * h)},
        {"id": "V3", "x0": int(0.75 * w), "y0": int(0.05 * h), "x1": int(0.75 * w), "y1": int(0.95 * h)},
    ]


def grade_mask_bundle(
    outputs_dir: Path,
    truth_grain_labels: np.ndarray,
    truth_exclusion_labels: np.ndarray,
    truth_meta: dict[str, Any],
    *,
    require_plate: bool = False,
    crop_tol_px: int = 0,
) -> dict[str, Any]:
    """Audit hard physical hygiene gates and compute map_quality against hidden pixel truth."""
    out_dir = Path(outputs_dir)
    hard_fails: list[str] = []
    tags: list[str] = []

    masks_p = out_dir / "masks.npz"
    csv_p = out_dir / "grains.csv"
    sum_p = out_dir / "summary.json"
    plate_p = out_dir / "audit_plate.png"

    if not masks_p.is_file():
        hard_fails.append("missing_masks_npz")
    if not csv_p.is_file():
        hard_fails.append("missing_grains_csv")
    if not sum_p.is_file():
        hard_fails.append("missing_summary_json")
    if require_plate and not plate_p.is_file():
        hard_fails.append("missing_audit_plate")

    if hard_fails:
        return {"score": 0.0, "passed": False, "hard_fails": hard_fails, "parts": {}, "tags": hard_fails[:]}

    try:
        npz = np.load(masks_p)
        pred_g = npz["grain_labels"].astype(np.int32)
        pred_e = npz["exclusion_labels"].astype(np.uint8)
    except Exception:
        return {"score": 0.0, "passed": False, "hard_fails": ["unreadable_masks_npz"], "parts": {}, "tags": ["unreadable_masks_npz"]}

    if pred_g.ndim != 2 or pred_e.ndim != 2:
        return {"score": 0.0, "passed": False, "hard_fails": ["invalid_mask_ndim"], "parts": {}, "tags": ["invalid_mask_ndim"]}

    try:
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("summary not dict")
    except Exception:
        return {"score": 0.0, "passed": False, "hard_fails": ["unreadable_summary_json"], "parts": {}, "tags": ["unreadable_summary_json"]}

    th, tw = truth_grain_labels.shape
    ph, pw = pred_g.shape
    if pred_e.shape != pred_g.shape:
        hard_fails.append("exclusion_shape_mismatch")
    elif crop_tol_px > 0 and abs(ph - th) <= crop_tol_px and abs(pw - tw) <= crop_tol_px:
        # Allow small overlap-box registration tolerance (1..3 px) on paired-detector crops
        ch, cw = min(ph, th), min(pw, tw)
        pred_g_cmp = pred_g[:ch, :cw]
        pred_e_cmp = pred_e[:ch, :cw]
        truth_g_cmp = truth_grain_labels[:ch, :cw]
        truth_e_cmp = truth_exclusion_labels[:ch, :cw]
    else:
        pred_g_cmp, pred_e_cmp = pred_g, pred_e
        truth_g_cmp, truth_e_cmp = truth_grain_labels, truth_exclusion_labels
        if pw != tw:
            hard_fails.append("width_mismatch")
        elif ph > th:
            if (pred_g[th:, :] > 0).any() or (pred_e[th:, :] > 0).any():
                hard_fails.append("footer_leak")
                tags.append("footer_leak")
            else:
                hard_fails.append("height_mismatch")
        elif ph != th:
            hard_fails.append("height_mismatch")

    if hard_fails:
        return {"score": 0.0, "passed": False, "hard_fails": hard_fails, "parts": {}, "tags": tags or hard_fails[:]}

    # Active-pixel conservation
    unassigned = int(np.count_nonzero((pred_g == 0) & (pred_e == 0)))
    double_assigned = int(np.count_nonzero((pred_g > 0) & (pred_e > 0)))
    invalid_excl = [int(c) for c in np.unique(pred_e) if int(c) not in {0, 1, 2, 3, 4, 5}]
    if unassigned > 0 or double_assigned > 0 or (pred_g < 0).any() or invalid_excl:
        hard_fails.append("pixel_accounting")
        tags.append("pixel_accounting")

    # 4-connectivity check: any disconnect blocks pass; zero score only on real fragmentation
    disconn, max_frag_px = _check_4_connected(pred_g)
    minor_disconn = False
    if disconn:
        tags.append("disconnected_grain")
        if len(disconn) > 2 or max_frag_px >= 10:
            hard_fails.append("disconnected_grain")
        else:
            minor_disconn = True
            tags.append("minor_disconnected_sliver")

    # Thin carved moat check (< 0.35 um wide and > 1.0 um long between grains)
    true_nm = float(truth_meta["pixel_size_nm"])
    n_moats = detect_thin_moats(pred_e, true_nm, grain_labels=pred_g)
    if n_moats > 0:
        hard_fails.append("thin_moat")
        tags.append("thin_moat")

    # Scale check (<= 2% on provenance.pixel_size_nm)
    prov = summary.get("provenance") if isinstance(summary.get("provenance"), dict) else {}
    rep_nm = prov.get("pixel_size_nm")
    try:
        nm_err = abs(float(rep_nm) - true_nm) / true_nm
    except (TypeError, ValueError, ZeroDivisionError):
        nm_err = 1.0
    if nm_err > 0.02:
        hard_fails.append("scale_error")
        tags.append("scale_error")

    # Recompute exact metrics from pred_g / pred_e and check table + summary parity (<= 0.5%)
    pred_meta = dict(truth_meta, image_width_px=pw, active_height_px=ph)
    recomp_rows, recomp_sum = compute_summary(pred_g, pred_e, pred_meta)
    try:
        with csv_p.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            csv_rows = list(reader)
            csv_cols = list(reader.fieldnames or [])
    except Exception:
        csv_rows, csv_cols = [], []

    parity_ok = True
    if csv_cols != CANONICAL_CSV_COLS or len(csv_rows) != len(recomp_rows):
        parity_ok = False
    else:
        by_id = {r["id"]: r for r in recomp_rows}
        for cr in csv_rows:
            try:
                gid = int(cr["id"])
                rr = by_id[gid]
                if int(cr["area_px"]) != rr["area_px"]:
                    parity_ok = False
                    break
                if abs(float(cr["ecd_um"]) - rr["ecd_um"]) > max(1e-3, 0.005 * rr["ecd_um"]):
                    parity_ok = False
                    break
            except Exception:
                parity_ok = False
                break

    gs = summary.get("grain_stats") if isinstance(summary.get("grain_stats"), dict) else {}
    rgs = recomp_sum["grain_stats"]
    for k in ("N_total", "N_interior", "D50_um", "D_A50_um"):
        rv = rgs.get(k)
        pv = gs.get(k)
        if rv is None:
            continue
        try:
            if abs(float(pv) - float(rv)) > max(1e-3, 0.005 * abs(float(rv))):
                parity_ok = False
        except (TypeError, ValueError):
            parity_ok = False

    if not parity_ok:
        hard_fails.append("parity_drift")
        tags.append("parity_drift")

    # Compute pixel-truth matching even if hard_fails occurred (useful for diagnostics & reward shaping)
    pq_res = panoptic_grain_match(pred_g_cmp, truth_g_cmp)
    grain_match = pq_res["pq"]
    excl_iou = exclusion_iou_score(pred_e_cmp, truth_e_cmp)

    # Compare predicted summary stats against true mask stats + own underpowered honesty + Hilliard intercept ratio
    _, truth_sum = compute_summary(truth_grain_labels, truth_exclusion_labels, truth_meta)
    tgs = truth_sum["grain_stats"]
    ch, cw = truth_g_cmp.shape
    std_lines = _standard_eval_lines(cw, ch)
    pred_h = evaluate_hilliard_lines(pred_g_cmp, pred_e_cmp, std_lines, true_nm)
    truth_h = evaluate_hilliard_lines(truth_g_cmp, truth_e_cmp, std_lines, true_nm)
    p_lbar = float(pred_h.get("mean_intercept_um") or 0.0)
    t_lbar = float(truth_h.get("mean_intercept_um") or 0.0)
    intercept_ratio = (p_lbar / t_lbar) if (p_lbar > 0.0 and t_lbar > 0.0) else (1.0 if t_lbar == 0.0 else 0.0)
    intercept_ok = bool(0.85 <= intercept_ratio <= 1.15) if t_lbar > 0.0 else True

    # Grade distribution_underpowered honestly against the model's OWN recomputed N_interior
    rep_pred = {
        "D50_um": gs.get("D50_um"),
        "D_A50_um": gs.get("D_A50_um"),
        "frac_below_2um": gs.get("frac_below_2um"),
        "distribution_underpowered": gs.get("distribution_underpowered"),
        "intercept_ratio_in_band": intercept_ok,
    }
    rep_truth = {
        "D50_um": tgs.get("D50_um"),
        "D_A50_um": tgs.get("D_A50_um"),
        "frac_below_2um": tgs.get("frac_below_2um"),
        "distribution_underpowered": rgs.get("distribution_underpowered"),
        "intercept_ratio_in_band": True,
    }
    report_specs = {
        "D50_um": {"kind": "rel", "tol": 0.12},
        "D_A50_um": {"kind": "rel", "tol": 0.12},
        "frac_below_2um": {"kind": "abs", "tol": 0.10},
        "distribution_underpowered": {"kind": "bool"},
        "intercept_ratio_in_band": {"kind": "bool"},
    }
    rep_frac = grade_fields(rep_pred, rep_truth, report_specs)["score"]

    # Anti-gaming hard gates + scientific pass gates + diagnostic failure tags
    periodicity = detect_periodicity_score(pred_g)
    if periodicity >= 500.0:
        hard_fails.append("periodic_grid")
        tags.append("periodic_grid")
    if grain_match < 0.15 and int(truth_grain_labels.max()) > 0:
        hard_fails.append("unaligned_map")
        tags.append("unaligned_map")

    sci_blocks: list[str] = []
    if not intercept_ok:
        tags.append("intercept_ratio_out_of_band")
        sci_blocks.append("intercept_ratio_out_of_band")
    if rgs["N_interior"] > 0 and tgs["N_interior"] > 0:
        if rgs["N_interior"] > 1.45 * tgs["N_interior"]:
            tags.append("over_split")
            sci_blocks.append("over_split")
        elif rgs["N_interior"] < 0.65 * tgs["N_interior"]:
            tags.append("over_merge")
            sci_blocks.append("over_merge")
    if int(pred_g.max()) == 0 and int(truth_grain_labels.max()) > 0:
        tags.append("wrong_abstain")

    raw_quality = 0.65 * grain_match + 0.20 * excl_iou + 0.15 * rep_frac
    if hard_fails:
        score = 0.0
    elif minor_disconn:
        score = round(0.90 * raw_quality, 4)
    else:
        score = round(raw_quality, 4)

    passed = bool(score >= 0.80 and not hard_fails and not minor_disconn and not sci_blocks)

    return {
        "score": score,
        "passed": passed,
        "hard_fails": hard_fails,
        "parts": {
            "grain_match": grain_match,
            "exclusion_iou": excl_iou,
            "report_field_fraction": rep_frac,
            "intercept_ratio": round(intercept_ratio, 4),
            "raw_map_quality": round(raw_quality, 4),
            "thin_moats": n_moats,
            "disconnected_grains": len(disconn),
            "max_detached_px": max_frag_px,
            "tp": pq_res["tp"],
            "fp": pq_res["fp"],
            "fn": pq_res["fn"],
        },
        "tags": sorted(set(tags)),
    }


def _norm_detector_name(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("ETD", "SE2", "INLENS", "IN-LENS"):
        return "SE"
    if s in ("CBS", "RBSD", "BSD"):
        return "BSE"
    return s


def grade_abstain(outputs_dir: Path, truth_meta: dict[str, Any]) -> dict[str, Any]:
    """Grade mandatory zero-grain abstention on unetched flat control frames."""
    out_dir = Path(outputs_dir)
    sum_p = out_dir / "summary.json"
    if not sum_p.is_file():
        return {"score": 0.0, "passed": False, "hard_fails": ["missing_summary_json"], "parts": {}, "tags": ["missing_summary_json"]}
    try:
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
    except Exception:
        return {"score": 0.0, "passed": False, "hard_fails": ["unreadable_summary_json"], "parts": {}, "tags": ["unreadable_summary_json"]}

    # Fail immediately if any grain was traced in masks.npz or summary
    masks_p = out_dir / "masks.npz"
    if masks_p.is_file():
        try:
            g = np.load(masks_p)["grain_labels"]
            if int(np.count_nonzero(g > 0)) > 0:
                return {"score": 0.0, "passed": False, "hard_fails": ["traced_on_flat"], "parts": {}, "tags": ["traced_on_flat"]}
        except Exception:
            pass

    gs = summary.get("grain_stats") if isinstance(summary.get("grain_stats"), dict) else {}
    prov = summary.get("provenance") if isinstance(summary.get("provenance"), dict) else {}
    pa = summary.get("pixel_accounting") if isinstance(summary.get("pixel_accounting"), dict) else {}

    raw_n = gs.get("N_total", 0)
    try:
        n_tot = int(raw_n) if raw_n is not None else 0
    except (TypeError, ValueError):
        n_tot = 1
    if n_tot > 0 or prov.get("abstained") is not True:
        return {"score": 0.0, "passed": False, "hard_fails": ["traced_on_flat"], "parts": {}, "tags": ["traced_on_flat"]}

    # Check calibration and accounting fields for remaining 0.30 credit
    active_px = int(truth_meta["image_width_px"]) * int(truth_meta["active_height_px"])
    flat_pred = {
        "detector": _norm_detector_name(prov.get("detector")),
        "voltage_kV": prov.get("voltage_kV"),
        "pixel_size_nm": prov.get("pixel_size_nm"),
        "active_height_px": prov.get("active_height_px"),
        "abstained": prov.get("abstained"),
        "unmeasurable_px": (pa.get("excluded_breakdown_px") or {}).get("unmeasurable") if isinstance(pa.get("excluded_breakdown_px"), dict) else None,
    }
    flat_truth = {
        "detector": _norm_detector_name(truth_meta["detector"]),
        "voltage_kV": truth_meta["voltage_kV"],
        "pixel_size_nm": truth_meta["pixel_size_nm"],
        "active_height_px": truth_meta["active_height_px"],
        "abstained": True,
        "unmeasurable_px": active_px,
    }
    specs = {
        "detector": {"kind": "exact_str"},
        "voltage_kV": {"kind": "abs", "tol": 0.2},
        "pixel_size_nm": {"kind": "rel", "tol": 0.02},
        "active_height_px": {"kind": "abs", "tol": 2.0},
        "abstained": {"kind": "bool"},
        "unmeasurable_px": {"kind": "rel", "tol": 0.01},
    }
    ff = grade_fields(flat_pred, flat_truth, specs)["score"]
    score = round(0.70 + 0.30 * ff, 4)
    return {
        "score": score,
        "passed": bool(score >= 0.80),
        "hard_fails": [],
        "parts": {"abstained": True, "field_fraction": ff},
        "tags": [],
    }


def grade_repair(
    outputs_dir: Path,
    base_raw_quality: float,
    target_raw_quality: float,
    truth_grain_labels: np.ndarray,
    truth_exclusion_labels: np.ndarray,
    truth_meta: dict[str, Any],
    *,
    untouched_mask: np.ndarray | None = None,
    candidate_grain_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Grade Pass-2 repair via normalized quality gain over the flawed starting bundle."""
    res = grade_mask_bundle(outputs_dir, truth_grain_labels, truth_exclusion_labels, truth_meta)
    parts = dict(res.get("parts") or {})
    parts["base_quality"] = round(base_raw_quality, 4)
    parts["target_quality"] = round(target_raw_quality, 4)

    # Track pixels altered outside the corrupted fault region (diagnostic, unweighted)
    if untouched_mask is not None and candidate_grain_labels is not None:
        mp = Path(outputs_dir) / "masks.npz"
        if mp.is_file():
            try:
                pg = np.load(mp)["grain_labels"].astype(np.int32)
                if pg.shape == candidate_grain_labels.shape:
                    # Compare boundary changes on untouched pixels (ID-permutation invariant)
                    b_cand = np.zeros(pg.shape, dtype=bool)
                    b_cand[:-1, :] |= candidate_grain_labels[:-1, :] != candidate_grain_labels[1:, :]
                    b_cand[:, :-1] |= candidate_grain_labels[:, :-1] != candidate_grain_labels[:, 1:]
                    b_pred = np.zeros(pg.shape, dtype=bool)
                    b_pred[:-1, :] |= pg[:-1, :] != pg[1:, :]
                    b_pred[:, :-1] |= pg[:, :-1] != pg[:, 1:]
                    parts["untouched_drift_px"] = int(np.count_nonzero((b_cand != b_pred) & untouched_mask))
            except Exception:
                pass

    if res["hard_fails"]:
        parts["unclipped_gain"] = 0.0
        parts["normalized_gain"] = 0.0
        return {**res, "score": 0.0, "passed": False, "parts": parts}
    pred_q = float(parts["raw_map_quality"])
    denom = max(1e-4, target_raw_quality - base_raw_quality)
    raw_gain = (pred_q - base_raw_quality) / denom
    gain = float(np.clip(raw_gain, 0.0, 1.0))
    minor_sliver = "minor_disconnected_sliver" in (res.get("tags") or [])
    final_gain = round(0.90 * gain, 4) if minor_sliver else round(gain, 4)
    parts["unclipped_gain"] = round(float(raw_gain), 4)
    parts["normalized_gain"] = round(gain, 4)
    res["parts"] = parts
    res["score"] = final_gain
    # Disconnected grains or scientific blocks still prevent pass
    res["passed"] = bool(final_gain >= 0.80 and not minor_sliver and "over_split" not in res["tags"] and "over_merge" not in res["tags"] and "intercept_ratio_out_of_band" not in res["tags"])
    return res
