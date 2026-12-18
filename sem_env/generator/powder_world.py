"""Minimal dispersed-powder SEM generator for single-particle vs agglomerate tasks."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .fracture_world import _draw_data_bar, get_style_config


def render_powder_view(
    seed: int,
    *,
    style: str = "A",
    hfw_um: float | None = None,
    detector: str | None = None,
    voltage_kv: float | None = None,
    active_w: int = 768,
    active_h: int = 512,
    n_singles: int = 10,
    n_agglomerates: int = 6,
) -> dict[str, Any]:
    """Render dispersed ball-milled powder particles and touching agglomerates with exact truth."""
    cfg = get_style_config(style)
    rng = np.random.default_rng(seed)
    if hfw_um is None:
        hfw_um = round(float(rng.uniform(14.0, 42.0)), 2)
    if detector is None:
        detector = str(rng.choice(["SE", "InLens", "BSE"]))
    if voltage_kv is None:
        voltage_kv = float(rng.choice([2.5, 5.0, 7.5, 10.0]))
    um_per_px = hfw_um / float(active_w)
    nm_per_px = um_per_px * 1000.0
    vfw_um = um_per_px * float(active_h)

    img = np.full((active_h, active_w), 42.0, dtype=np.float32)
    # Subtle carbon-tape background grain
    bg = cv2.GaussianBlur(rng.normal(0.0, 12.0, size=(active_h, active_w)).astype(np.float32), (0, 0), 3.0)
    img += bg

    xs = (np.arange(active_w, dtype=np.float64) + 0.5) * um_per_px
    ys = (np.arange(active_h, dtype=np.float64) + 0.5) * um_per_px
    gx, gy = np.meshgrid(xs, ys)

    body_labels = np.zeros((active_h, active_w), dtype=np.int32)
    bodies: list[dict[str, Any]] = []
    placed_centers: list[tuple[float, float, float]] = []

    def _draw_lobe(cx: float, cy: float, rx: float, ry: float, ang: float, mask_acc: np.ndarray) -> None:
        dx = gx - cx
        dy = gy - cy
        c, s = math.cos(ang), math.sin(ang)
        u = (c * dx + s * dy) / rx
        v = (-s * dx + c * dy) / ry
        r2 = u * u + v * v
        m = r2 <= 1.0
        if not m.any():
            return
        mask_acc |= m
        # 3D-like domed secondary-electron bright rim + shaded interior
        rim = np.sqrt(np.clip(1.0 - r2[m], 0.0, 1.0))
        shade = 135.0 + 75.0 * (1.0 - 0.55 * rim) + 32.0 * (u[m] * 0.6 - v[m] * 0.5)
        img[m] = np.maximum(img[m], shade.astype(np.float32))

    bid = 1
    specs = [("single",)] * n_singles + [("agglomerate",)] * n_agglomerates
    rng.shuffle(specs)

    scale_f = hfw_um / 15.0
    for (kind,) in specs:
        for _ in range(80):
            # Overlap single vs agglomerate areas so size alone cannot classify bodies
            if kind == "single":
                base_r = float(rng.uniform(0.34, 0.85)) * scale_f
                pad = base_r * 1.45
            else:
                base_r = float(rng.uniform(0.24, 0.56)) * scale_f
                pad = base_r * 2.35
            cx = float(rng.uniform(pad + 0.4 * scale_f, hfw_um - pad - 0.4 * scale_f))
            cy = float(rng.uniform(pad + 0.4 * scale_f, vfw_um - pad - 0.4 * scale_f))
            if all(math.hypot(cx - px, cy - py) > (pad + pr + 0.25 * scale_f) for px, py, pr in placed_centers):
                break
        else:
            continue

        mask = np.zeros((active_h, active_w), dtype=bool)
        if kind == "single":
            ar = float(rng.uniform(0.75, 1.32))
            rx, ry = base_r * math.sqrt(ar), base_r / math.sqrt(ar)
            _draw_lobe(cx, cy, rx, ry, float(rng.uniform(0.0, math.pi)), mask)
            placed_centers.append((cx, cy, max(rx, ry)))
        else:
            # 2 to 4 overlapping/fused lobes with concave necks
            n_lobes = int(rng.integers(2, 5))
            max_span = base_r
            for li in range(n_lobes):
                off_a = 2.0 * math.pi * li / n_lobes + float(rng.uniform(-0.35, 0.35))
                off_r = base_r * float(rng.uniform(0.65, 1.05))
                lr = base_r * float(rng.uniform(0.62, 0.95))
                _draw_lobe(
                    cx + off_r * math.cos(off_a),
                    cy + off_r * math.sin(off_a),
                    lr * float(rng.uniform(0.85, 1.15)),
                    lr * float(rng.uniform(0.85, 1.15)),
                    float(rng.uniform(0.0, math.pi)),
                    mask,
                )
                max_span = max(max_span, off_r + lr)
            placed_centers.append((cx, cy, max_span))

        area_px = int(mask.sum())
        if area_px < 20:
            continue
        body_labels[mask] = bid
        area_um2 = area_px * (um_per_px ** 2)
        ecd_um = 2.0 * math.sqrt(area_um2 / math.pi)
        ys_m, xs_m = np.where(mask)
        bodies.append({
            "id": bid,
            "label": kind,
            "area_px": area_px,
            "ecd_um": round(float(ecd_um), 4),
            "cx_px": round(float(xs_m.mean()), 1),
            "cy_px": round(float(ys_m.mean()), 1),
        })
        bid += 1

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(cfg["blur_sigma_px"]))
    img += rng.normal(0.0, float(cfg["noise_sigma"]), size=img.shape).astype(np.float32)
    active_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    lo, hi = cfg["footer_height_range"]
    footer_h = int(rng.integers(lo, hi + 1))
    full_u8 = _draw_data_bar(
        active_u8,
        detector=detector,
        voltage_kv=voltage_kv,
        hfw_um=hfw_um,
        nm_per_px=nm_per_px,
        layout=str(cfg["footer_layout"]),
        footer_h=footer_h,
    )
    single_ecds = [b["ecd_um"] for b in bodies if b["label"] == "single"]
    return {
        "image": full_u8,
        "active_image": active_u8,
        "body_labels": body_labels,
        "bodies": bodies,
        "meta": {
            "style": style,
            "seed": seed,
            "surface_class": "powder_dispersed",
            "detector": detector,
            "voltage_kV": voltage_kv,
            "hfw_um": round(float(hfw_um), 4),
            "pixel_size_nm": round(float(nm_per_px), 6),
            "image_width_px": int(active_w),
            "image_height_px": int(full_u8.shape[0]),
            "active_height_px": int(active_h),
            "footer_height_px": int(footer_h),
            "has_data_bar": True,
            "single_mean_um": round(float(np.mean(single_ecds)), 4) if single_ecds else 0.0,
            "single_median_um": round(float(np.median(single_ecds)), 4) if single_ecds else 0.0,
        },
    }
