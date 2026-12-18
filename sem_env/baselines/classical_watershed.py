"""Classical CV floor baselines and the published perpendicular seam-profile classifier."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def _remove_small_slivers(labels: np.ndarray, min_px: int = 35) -> np.ndarray:
    """Reassign tiny slivers to their nearest larger neighbor via Voronoi dilation."""
    out = labels.copy()
    uniq, counts = np.unique(out, return_counts=True)
    small = uniq[(uniq > 0) & (counts < min_px)]
    if len(small) == 0:
        return out
    bad = np.isin(out, small)
    keep = (out > 0) & (~bad)
    if not keep.any():
        return out
    _, idx = ndi.distance_transform_edt(~keep, return_indices=True)
    out[bad] = out[idx[0, bad], idx[1, bad]]
    # Relabel compactly 1..N
    u2 = np.unique(out[out > 0])
    lut = np.zeros(int(out.max()) + 1, dtype=np.int32)
    lut[u2] = np.arange(1, len(u2) + 1, dtype=np.int32)
    return lut[out]


def run_gradient_watershed(active_img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 1: Sobel gradient watershed over smoothed micrograph (classical floor)."""
    h, w = active_img.shape
    px_nm = float(meta.get("pixel_size_nm", 60.0))
    min_dist = max(8, int(round(1200.0 / max(10.0, px_nm))))
    blur = cv2.GaussianBlur(active_img.astype(np.float32), (0, 0), sigmaX=1.6)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    inv_grad = grad.max() - grad
    coords = peak_local_max(inv_grad, min_distance=min_dist, labels=np.ones((h, w), dtype=np.int32))
    markers = np.zeros((h, w), dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    if markers.max() == 0:
        markers[h // 2, w // 2] = 1
    labels = watershed(grad, markers=markers).astype(np.int32)
    labels = _remove_small_slivers(labels, min_px=45)
    excl = np.zeros((h, w), dtype=np.uint8)
    return labels, excl


def run_otsu_kmeans(active_img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 2: Multi-level intensity K-means clustering + connected components."""
    h, w = active_img.shape
    blur = cv2.GaussianBlur(active_img, (5, 5), 1.2)
    samples = blur.reshape(-1, 1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, k_labels, _ = cv2.kmeans(samples, 4, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    q = k_labels.reshape(h, w)
    out = np.zeros((h, w), dtype=np.int32)
    nxt = 1
    for cid in range(4):
        n_cc, cc = cv2.connectedComponents((q == cid).astype(np.uint8), connectivity=4)
        for c in range(1, n_cc):
            m = cc == c
            if int(m.sum()) >= 50:
                out[m] = nxt
                nxt += 1
    # Fill unassigned pixels via Voronoi so pixel accounting is 100%
    if (out == 0).any() and (out > 0).any():
        _, idx = ndi.distance_transform_edt(out == 0, return_indices=True)
        z = out == 0
        out[z] = out[idx[0, z], idx[1, z]]
    elif (out == 0).all():
        out[:] = 1
    out = _remove_small_slivers(out, min_px=50)
    return out, np.zeros((h, w), dtype=np.uint8)


def run_edge_seeded_watershed(active_img: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Baseline 3: Canny edges + distance transform markers + watershed."""
    h, w = active_img.shape
    px_nm = float(meta.get("pixel_size_nm", 60.0))
    min_dist = max(8, int(round(1300.0 / max(10.0, px_nm))))
    blur = cv2.GaussianBlur(active_img, (5, 5), 1.3)
    med = float(np.median(blur))
    lo = max(10, int(0.55 * med))
    hi = min(240, int(1.35 * med))
    edges = cv2.Canny(blur, lo, hi)
    dist = ndi.distance_transform_edt(edges == 0)
    coords = peak_local_max(dist, min_distance=min_dist)
    markers = np.zeros((h, w), dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    if markers.max() == 0:
        markers[h // 2, w // 2] = 1
    labels = watershed(-dist, markers=markers).astype(np.int32)
    labels = _remove_small_slivers(labels, min_px=45)
    return labels, np.zeros((h, w), dtype=np.uint8)


def classify_seam_profile(
    active_img: np.ndarray,
    region_labels: np.ndarray,
    id_a: int,
    id_b: int,
) -> str:
    """Published perpendicular +-8 px luminance-profile rule from GUIDE.md.

    Returns 'keep' if the shared seam sits in a recessed dark trough or bright intergranular vein,
    otherwise 'merge' if it is a clean monotonic brightness step between angled facets.
    """
    h, w = active_img.shape
    ma = region_labels == id_a
    mb = region_labels == id_b
    if not ma.any() or not mb.any():
        return "keep"

    # Shared boundary pixels on the A side touching B
    b_dil = cv2.dilate(mb.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seam_y, seam_x = np.where(ma & b_dil)
    if len(seam_x) < 4:
        return "keep"

    # Smooth distance fields of A and B to get robust outward unit normals perpendicular to the seam
    da = ndi.distance_transform_edt(~mb).astype(np.float32) - ndi.distance_transform_edt(~ma).astype(np.float32)
    gy, gx = np.gradient(cv2.GaussianBlur(da, (5, 5), 1.0))
    img_f = active_img.astype(np.float32)

    trough_depths: list[float] = []
    vein_heights: list[float] = []

    step = max(1, len(seam_x) // 24)
    offsets = np.arange(-8, 9, dtype=np.float32)
    for k in range(0, len(seam_x), step):
        y0, x0 = float(seam_y[k]), float(seam_x[k])
        nx, ny = float(gx[int(y0), int(x0)]), float(gy[int(y0), int(x0)])
        norm = math.hypot(nx, ny)
        if norm < 1e-4:
            continue
        nx /= norm
        ny /= norm
        xs = np.clip(np.round(x0 + offsets * nx).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(y0 + offsets * ny).astype(np.int32), 0, h - 1)
        prof = img_f[ys, xs]

        left = float(np.median(prof[:5]))      # -8..-4 px
        right = float(np.median(prof[12:]))    # +4..+8 px
        mid_min = float(np.min(prof[6:11]))    # -2..+2 px
        mid_max = float(np.max(prof[6:11]))    # -2..+2 px

        side_min = min(left, right)
        side_max = max(left, right)
        # Depth below BOTH flanks (dark recessed trough) or peak above BOTH flanks (bright vein)
        trough_depths.append(side_min - mid_min)
        vein_heights.append(mid_max - side_max)

    if not trough_depths:
        return "keep"

    med_trough = float(np.median(trough_depths))
    med_vein = float(np.median(vein_heights))
    if med_trough >= 12.0 or med_vein >= 14.0:
        return "keep"
    return "merge"
