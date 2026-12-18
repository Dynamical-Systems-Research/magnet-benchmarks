"""2.5D faceted height-field generator for synthetic SEM fracture micrographs.

Defines an analytic polycrystalline surface in micrometers with exact whole-grain
integer labels, multi-facet crystal caps, variable intergranular troughs and bright
boundary films, realistic microstructure features (triple-junction pockets,
intragranular droplets, pores, rubble, interior/edge pull-out sockets, cleavage
grains, shatter patches, and dark tilted faces), plus unetched flat controls.

Open styles "A" and "B" ship publicly. An optional sealed style "C" can be loaded
at runtime via the SEM_ENV_SEALED_STYLE_MODULE environment variable without storing
its parameters in this repository.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# Canonical exclusion codes (shared across generator, corruptions, and grader)
EXCL_NONE = 0
EXCL_VOID_PORE = 1
EXCL_PULLOUT_SOCKET = 2
EXCL_DEBRIS_DUST = 3
EXCL_AMBIGUOUS_CLEAVAGE = 4
EXCL_UNMEASURABLE = 5

EXCL_NAMES = {
    EXCL_VOID_PORE: "void_pore",
    EXCL_PULLOUT_SOCKET: "pullout_socket",
    EXCL_DEBRIS_DUST: "debris_dust",
    EXCL_AMBIGUOUS_CLEAVAGE: "ambiguous_cleavage",
    EXCL_UNMEASURABLE: "unmeasurable",
}

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "A",
        "grain_sigma": 0.34,
        "warp_amp_um": 0.42,
        "warp_freq": 0.11,
        "light_az_deg": 38.0,
        "light_el_deg": 48.0,
        "bse_tilt_gain": 92.0,
        "bse_black_clip": 0.08,
        "bse_base_level": 134.0,
        "se_edge_gain": 72.0,
        "noise_sigma": 6.5,
        "scanline_sigma": 2.2,
        "blur_sigma_px": 0.65,
        "footer_layout": "dark_bar",
        "footer_height_range": (68, 86),
    },
    "B": {
        "name": "B",
        "grain_sigma": 0.42,
        "warp_amp_um": 0.55,
        "warp_freq": 0.085,
        "light_az_deg": 142.0,
        "light_el_deg": 40.0,
        "bse_tilt_gain": 108.0,
        "bse_black_clip": 0.14,
        "bse_base_level": 122.0,
        "se_edge_gain": 84.0,
        "noise_sigma": 9.0,
        "scanline_sigma": 3.5,
        "blur_sigma_px": 0.85,
        "footer_layout": "split_strip",
        "footer_height_range": (72, 96),
    },
}


def get_style_config(style: str) -> dict[str, Any]:
    """Return preset parameters for style A, B, or externally configured sealed C."""
    if style in STYLE_PRESETS:
        return dict(STYLE_PRESETS[style])
    if style == "C":
        mod_ref = os.environ.get("SEM_ENV_SEALED_STYLE_MODULE", "").strip()
        if not mod_ref:
            raise ValueError(
                "Style 'C' is sealed outside this repository. "
                "Set SEM_ENV_SEALED_STYLE_MODULE to a local module path or import name."
            )
        p = Path(mod_ref)
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_sealed_style_c", p)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(mod_ref)
        return dict(mod.get_sealed_style_config())
    raise ValueError(f"Unknown generator style: {style!r}")


@dataclass
class FractureWorld:
    """Analytic polycrystalline fracture (or flat control) world in micrometers."""

    seed: int
    style: str
    width_um: float
    height_um: float
    mean_grain_um: float
    flat_control: bool = False
    mixed_features: bool = True
    # Grain geometry (power diagram)
    centers_um: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    radii_um: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    grain_z0: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    grain_albedo: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    grain_facets: list[np.ndarray] = field(default_factory=list)  # per grain: (k, 3) [nx, ny, c]
    # Per-wall trough / vein attributes keyed by sorted (g1, g2)
    wall_props: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    # World-space feature stamps
    cleavage_grain_ids: set[int] = field(default_factory=set)
    shatter_grain_ids: set[int] = field(default_factory=set)
    socket_grain_ids: set[int] = field(default_factory=set)
    dark_face_grain_ids: set[int] = field(default_factory=set)
    stamps: list[dict[str, Any]] = field(default_factory=list)
    warp_phase: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


def create_fracture_world(
    seed: int,
    *,
    style: str = "A",
    width_um: float = 120.0,
    height_um: float = 90.0,
    mean_grain_um: float = 3.4,
    flat_control: bool = False,
    mixed_features: bool = True,
) -> FractureWorld:
    """Construct a deterministic micrometer-scale synthetic microstructure world."""
    cfg = get_style_config(style)
    rng = np.random.default_rng(seed)

    if flat_control:
        stamps: list[dict[str, Any]] = []
        n_pores = int(rng.integers(18, 36))
        for _ in range(n_pores):
            stamps.append({
                "kind": "flat_pore",
                "x_um": float(rng.uniform(2.0, width_um - 2.0)),
                "y_um": float(rng.uniform(2.0, height_um - 2.0)),
                "r_um": float(rng.uniform(0.25, 0.85)),
            })
        n_phase = int(rng.integers(25, 55))
        for _ in range(n_phase):
            stamps.append({
                "kind": "flat_phase",
                "x_um": float(rng.uniform(1.0, width_um - 1.0)),
                "y_um": float(rng.uniform(1.0, height_um - 1.0)),
                "rx_um": float(rng.uniform(0.3, 1.4)),
                "ry_um": float(rng.uniform(0.2, 0.9)),
                "angle": float(rng.uniform(0.0, math.pi)),
            })
        n_scratches = int(rng.integers(8, 18))
        for _ in range(n_scratches):
            stamps.append({
                "kind": "scratch",
                "x0_um": float(rng.uniform(0.0, width_um)),
                "y0_um": float(rng.uniform(0.0, height_um)),
                "angle": float(rng.uniform(-0.35, 0.35) + rng.choice([0.0, 0.6, -0.5])),
                "length_um": float(rng.uniform(18.0, 75.0)),
                "depth": float(rng.uniform(8.0, 22.0)),
            })
        return FractureWorld(
            seed=seed,
            style=style,
            width_um=width_um,
            height_um=height_um,
            mean_grain_um=mean_grain_um,
            flat_control=True,
            mixed_features=False,
            stamps=stamps,
            warp_phase=rng.uniform(0, 2 * math.pi, size=4),
        )

    # Jittered hex-like grid of grain centers to avoid degenerate tiny slivers
    spacing = mean_grain_um * 0.94
    xs = np.arange(0.5 * spacing, width_um, spacing)
    ys = np.arange(0.5 * spacing, height_um, spacing * 0.866)
    pts = []
    for row_i, y in enumerate(ys):
        offset = 0.5 * spacing if (row_i % 2 == 1) else 0.0
        for x in xs:
            jx = x + offset + rng.uniform(-0.36 * spacing, 0.36 * spacing)
            jy = y + rng.uniform(-0.36 * spacing, 0.36 * spacing)
            if 0.0 <= jx <= width_um and 0.0 <= jy <= height_um:
                pts.append((jx, jy))
    centers = np.asarray(pts, dtype=np.float64)
    n_grains = len(centers)

    sigma = float(cfg["grain_sigma"])
    # Power-diagram weights control grain-size dispersion smoothly
    size_mult = np.clip(rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=n_grains), 0.48, 2.3)
    radii = (0.5 * mean_grain_um) * size_mult
    grain_z0 = rng.uniform(-0.45, 0.45, size=n_grains)
    grain_albedo = rng.normal(0.0, 12.0, size=n_grains)

    # Multi-facet convex crystal caps: lower envelope of 2..5 tilted planes per grain
    grain_facets: list[np.ndarray] = []
    for g in range(n_grains):
        k = int(rng.integers(2, 6))
        planes = np.zeros((k, 3), dtype=np.float64)
        base_az = rng.uniform(0.0, 2.0 * math.pi)
        for j in range(k):
            az = base_az + (2.0 * math.pi * j / k) + rng.uniform(-0.45, 0.45)
            slope = rng.uniform(0.28, 0.92)
            # Plane z = c - sx*(x-cx) - sy*(y-cy) where lower envelope forms convex roof cap
            planes[j, 0] = slope * math.cos(az)
            planes[j, 1] = slope * math.sin(az)
            planes[j, 2] = rng.uniform(-0.18, 0.25)
        grain_facets.append(planes)

    # Assign special grain classes for mixed_features worlds
    cleavage_ids: set[int] = set()
    shatter_ids: set[int] = set()
    socket_ids: set[int] = set()
    dark_face_ids: set[int] = set()
    stamps_list: list[dict[str, Any]] = []

    if mixed_features and n_grains >= 30:
        order = rng.permutation(n_grains)
        # Keep special grains spatially distributed
        n_cleave = max(2, int(0.04 * n_grains))
        n_socket = max(3, int(0.045 * n_grains))
        n_dark = max(4, int(0.06 * n_grains))
        idx = 0
        for g in order[idx : idx + n_cleave]:
            gid = int(g) + 1
            cleavage_ids.add(gid)
            # Replace with one smooth cleavage plane + river-line azimuth
            az = float(rng.uniform(0.0, math.pi))
            grain_facets[int(g)] = np.array([[0.12 * math.cos(az), 0.12 * math.sin(az), 0.15]])
            stamps_list.append({"kind": "cleavage_meta", "gid": gid, "angle": az})
        idx += n_cleave

        for g in order[idx : idx + n_socket]:
            socket_ids.add(int(g) + 1)
        idx += n_socket

        for g in order[idx : idx + n_dark]:
            gid = int(g) + 1
            dark_face_ids.add(gid)
            # Steeply tilted away from backscatter detector so one facet clips near black
            az = math.radians(cfg["light_az_deg"] + 180.0 + rng.uniform(-22.0, 22.0))
            grain_facets[int(g)][0] = np.array([1.28 * math.cos(az), 1.28 * math.sin(az), -0.05])
        idx += n_dark

        # 1 to 2 small multi-grain shatter clusters (3..5 adjacent grains)
        tree = cKDTree(centers)
        n_shatter_seeds = max(1, min(3, n_grains // 140))
        for _ in range(n_shatter_seeds):
            if idx >= n_grains:
                break
            seed_g = int(order[idx])
            idx += 1
            _, nbrs = tree.query(centers[seed_g], k=min(4, n_grains))
            for nb in np.atleast_1d(nbrs):
                gid = int(nb) + 1
                if gid not in cleavage_ids and gid not in socket_ids and gid not in dark_face_ids:
                    shatter_ids.add(gid)

        # Stamp bright triple-junction pockets (1.0..1.9 um), intragranular droplets (0.25..0.72 um),
        # intergranular pores (0.65..1.6 um), and loose debris rubble clusters
        n_pockets = max(6, int(0.07 * n_grains))
        n_droplets = max(10, int(0.11 * n_grains))
        n_pores = max(5, int(0.055 * n_grains))
        n_debris = max(3, int(0.03 * n_grains))

        for _ in range(n_pockets):
            g = int(rng.integers(0, n_grains))
            _, nbrs = tree.query(centers[g], k=3)
            tri_xy = centers[nbrs].mean(axis=0) + rng.normal(0.0, 0.15, size=2)
            stamps_list.append({
                "kind": "junction_pocket",
                "x_um": float(np.clip(tri_xy[0], 1.5, width_um - 1.5)),
                "y_um": float(np.clip(tri_xy[1], 1.5, height_um - 1.5)),
                "r_um": float(rng.uniform(0.55, 0.92)),  # diameter 1.1..1.84 um
            })

        for _ in range(n_droplets):
            g = int(rng.integers(0, n_grains))
            if (g + 1) in socket_ids or (g + 1) in shatter_ids:
                continue
            xy = centers[g] + rng.normal(0.0, 0.25 * radii[g], size=2)
            stamps_list.append({
                "kind": "droplet",
                "gid": g + 1,
                "x_um": float(np.clip(xy[0], 1.0, width_um - 1.0)),
                "y_um": float(np.clip(xy[1], 1.0, height_um - 1.0)),
                "r_um": float(rng.uniform(0.14, 0.36)),  # diameter 0.28..0.72 um
            })

        for _ in range(n_pores):
            g = int(rng.integers(0, n_grains))
            _, nbrs = tree.query(centers[g], k=2)
            mid_xy = centers[nbrs].mean(axis=0) + rng.normal(0.0, 0.18, size=2)
            stamps_list.append({
                "kind": "pore",
                "x_um": float(np.clip(mid_xy[0], 1.5, width_um - 1.5)),
                "y_um": float(np.clip(mid_xy[1], 1.5, height_um - 1.5)),
                "rx_um": float(rng.uniform(0.35, 0.85)),
                "ry_um": float(rng.uniform(0.30, 0.72)),
                "angle": float(rng.uniform(0.0, math.pi)),
            })

        for _ in range(n_debris):
            g = int(rng.integers(0, n_grains))
            xy = centers[g] + rng.normal(0.0, 0.35, size=2)
            stamps_list.append({
                "kind": "debris",
                "x_um": float(np.clip(xy[0], 2.0, width_um - 2.0)),
                "y_um": float(np.clip(xy[1], 2.0, height_um - 2.0)),
                "r_um": float(rng.uniform(0.85, 1.55)),
            })

    # Pre-assign per-wall trough width/depth and bright-vein flags for nearby pairs
    wall_props: dict[tuple[int, int], dict[str, float]] = {}
    tree = cKDTree(centers)
    for g1, g2 in tree.query_pairs(r=mean_grain_um * 2.4):
        pair = (int(min(g1, g2)) + 1, int(max(g1, g2)) + 1)
        roll = float(rng.random())
        if mixed_features and roll < 0.14:
            # Bright Nd-rich intergranular film
            wall_props[pair] = {
                "kind": 1.0,  # bright vein
                "width_um": float(rng.uniform(0.14, 0.34)),
                "strength": float(rng.uniform(42.0, 88.0)),
            }
        elif roll < 0.22:
            # Weak/subtle boundary (prevents trivial fixed-threshold shortcuts)
            wall_props[pair] = {
                "kind": 0.0,
                "width_um": float(rng.uniform(0.10, 0.22)),
                "strength": float(rng.uniform(10.0, 24.0)),
            }
        else:
            # Standard recessed dark intergranular trough
            wall_props[pair] = {
                "kind": 0.0,
                "width_um": float(rng.uniform(0.14, 0.34)),
                "strength": float(rng.uniform(34.0, 85.0)),
            }

    return FractureWorld(
        seed=seed,
        style=style,
        width_um=width_um,
        height_um=height_um,
        mean_grain_um=mean_grain_um,
        flat_control=False,
        mixed_features=mixed_features,
        centers_um=centers,
        radii_um=radii,
        grain_z0=grain_z0,
        grain_albedo=grain_albedo,
        grain_facets=grain_facets,
        wall_props=wall_props,
        cleavage_grain_ids=cleavage_ids,
        shatter_grain_ids=shatter_ids,
        socket_grain_ids=socket_ids,
        dark_face_grain_ids=dark_face_ids,
        stamps=stamps_list,
        warp_phase=rng.uniform(0, 2 * math.pi, size=4),
    )


def _draw_data_bar(
    active_gray: np.ndarray,
    *,
    detector: str,
    voltage_kv: float,
    hfw_um: float,
    nm_per_px: float,
    layout: str,
    footer_h: int,
) -> np.ndarray:
    """Append a realistic burned-in SEM data bar with exact ticked scale bar."""
    h, w = active_gray.shape
    bar = np.zeros((footer_h, w), dtype=np.uint8)
    if layout == "split_strip":
        bar[:] = 24
        bar[:2, :] = 230
    else:
        bar[:] = 12
        bar[:1, :] = 190

    pil_bar = Image.fromarray(bar, mode="L")
    draw = ImageDraw.Draw(pil_bar)
    # Use matplotlib's bundled DejaVuSansMono for host-independent data-bar rendering
    font_path: Path | None = None
    try:
        import matplotlib

        cand = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf"
        if cand.is_file():
            font_path = cand
    except Exception:
        pass
    if font_path is None:
        sys_cand = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
        if sys_cand.is_file():
            font_path = sys_cand
    if font_path is not None:
        font_lg = ImageFont.truetype(str(font_path), 14)
        font_sm = ImageFont.truetype(str(font_path), 12)
    else:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    # Choose a clean round scale bar length spanning ~14% to 28% of image width
    target_um = hfw_um * 0.20
    candidates = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    bar_um = min(candidates, key=lambda c: abs(c - target_um))
    bar_px = int(round(bar_um * 1000.0 / nm_per_px))
    bar_px = max(24, min(bar_px, w // 3))

    # Nominal display magnification intentionally differs by layout (mirrors real microscope trap)
    polaroid_mm = 114.0 if layout == "dark_bar" else 127.0
    mag_x = int(round((polaroid_mm * 1000.0) / hfw_um))

    text_color = 235
    if layout == "light_bar":
        # Light Zeiss/Supra-style telemetry strip with dark ink and bracketed scale bar
        pil_bar = Image.new("L", (w, footer_h), color=242)
        draw = ImageDraw.Draw(pil_bar)
        ink = 18
        draw.line([(0, 0), (w - 1, 0)], fill=80, width=1)
        x0 = 20
        y_line = footer_h // 2 + 2
        draw.line([(x0, y_line), (x0 + bar_px, y_line)], fill=ink, width=2)
        draw.line([(x0, y_line - 6), (x0, y_line + 6)], fill=ink, width=2)
        draw.line([(x0 + bar_px, y_line - 6), (x0 + bar_px, y_line + 6)], fill=ink, width=2)
        draw.text((x0, max(4, y_line - 22)), f"{bar_um:g} um", fill=ink, font=font_lg)
        draw.text((x0, min(footer_h - 16, y_line + 10)), f"Image Pixel Size = {nm_per_px:.2f} nm", fill=ink, font=font_sm)
        col1 = max(x0 + bar_px + 48, int(w * 0.36))
        col2 = int(w * 0.58)
        col3 = int(w * 0.79)
        draw.text((col1, 12), f"EHT = {voltage_kv:.2f} kV", fill=ink, font=font_sm)
        draw.text((col1, 36), "WD = 8.0 mm", fill=ink, font=font_sm)
        draw.text((col2, 12), f"Signal A = {detector}", fill=ink, font=font_sm)
        draw.text((col2, 36), f"Mag = {mag_x:,}x", fill=ink, font=font_sm)
        draw.text((col3, 12), f"Width = {hfw_um:.2f} um", fill=ink, font=font_sm)
        draw.text((col3, 36), "Spot = 4.0", fill=ink, font=font_sm)
    elif layout == "dark_bar":
        # Left: scale bar with crisp end ticks
        x0 = 28
        y_line = footer_h // 2 + 8
        draw.line([(x0, y_line), (x0 + bar_px, y_line)], fill=250, width=3)
        draw.line([(x0, y_line - 6), (x0, y_line + 6)], fill=250, width=2)
        draw.line([(x0 + bar_px, y_line - 6), (x0 + bar_px, y_line + 6)], fill=250, width=2)
        bar_lbl = f"{bar_um:g} um"
        draw.text((x0 + max(0, bar_px // 2 - 18), y_line - 24), bar_lbl, fill=text_color, font=font_lg)

        col1 = max(x0 + bar_px + 42, int(w * 0.34))
        col2 = int(w * 0.60)
        col3 = int(w * 0.80)
        draw.text((col1, 14), f"EHT = {voltage_kv:.1f} kV", fill=text_color, font=font_sm)
        draw.text((col1, 38), f"DET = {detector}", fill=text_color, font=font_sm)
        draw.text((col2, 14), f"HFW = {hfw_um:.2f} um", fill=text_color, font=font_sm)
        draw.text((col2, 38), f"MAG = {mag_x:,}x", fill=text_color, font=font_sm)
        draw.text((col3, 14), f"PX = {nm_per_px:.2f} nm", fill=text_color, font=font_sm)
        draw.text((col3, 38), "WD = 8.0 mm", fill=text_color, font=font_sm)
    else:
        # Right: scale bar; Left/center: instrument telemetry columns
        x1 = w - 28
        x0 = x1 - bar_px
        y_line = footer_h // 2 + 10
        draw.rectangle([x0, y_line - 3, x1, y_line + 3], fill=250)
        draw.line([(x0, y_line - 8), (x0, y_line + 8)], fill=250, width=2)
        draw.line([(x1, y_line - 8), (x1, y_line + 8)], fill=250, width=2)
        draw.text((x0 + max(0, bar_px // 2 - 18), y_line - 26), f"{bar_um:g} um", fill=text_color, font=font_lg)

        draw.text((20, 14), f"HV {voltage_kv:.1f} kV", fill=text_color, font=font_sm)
        draw.text((20, 40), f"Det {detector}", fill=text_color, font=font_sm)
        draw.text((int(w * 0.24), 14), f"HFW {hfw_um:.2f} um", fill=text_color, font=font_sm)
        draw.text((int(w * 0.24), 40), f"Mag {mag_x:,}x", fill=text_color, font=font_sm)
        draw.text((int(w * 0.48), 14), f"Scale {nm_per_px:.2f} nm/px", fill=text_color, font=font_sm)
        draw.text((int(w * 0.48), 40), f"WD 8.0 mm", fill=text_color, font=font_sm)

    bar_arr = np.asarray(pil_bar, dtype=np.uint8)
    return np.vstack([active_gray, bar_arr])


def clean_cropped_masks(
    grain_labels: np.ndarray,
    exclusion_labels: np.ndarray,
    nm_per_px: float,
    *,
    reindex: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Close accidental thin exclusion slivers (< 0.35 um wide) via Voronoi and enforce 4-connectivity."""
    g = grain_labels.copy().astype(np.int32)
    e = exclusion_labels.copy().astype(np.uint8)
    um_per_px = nm_per_px / 1000.0

    # Absorb any thin exclusion component (< 0.35 um wide, > 0.8 um long) back into nearest solid grain
    if (g > 0).any():
        thin_mask = np.zeros_like(e, dtype=bool)
        for code in (EXCL_VOID_PORE, EXCL_PULLOUT_SOCKET, EXCL_DEBRIS_DUST, EXCL_AMBIGUOUS_CLEAVAGE):
            em = e == code
            if not em.any():
                continue
            n_cc, cc = cv2.connectedComponents(em.astype(np.uint8), connectivity=8)
            if n_cc <= 1:
                continue
            dt = ndi.distance_transform_edt(em)
            max_dts = ndi.maximum(dt, labels=cc, index=np.arange(1, n_cc))
            slices = ndi.find_objects(cc)
            for idx, max_dt in enumerate(np.atleast_1d(max_dts), start=1):
                if 2.0 * float(max_dt) * um_per_px >= 0.35:
                    continue
                sl = slices[idx - 1]
                if sl is None:
                    continue
                span_px = math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
                if span_px * um_per_px > 0.8:
                    thin_mask |= cc == idx
        if thin_mask.any():
            e[thin_mask] = EXCL_NONE
            _, near = ndi.distance_transform_edt(g == 0, return_indices=True)
            g[thin_mask] = g[near[0][thin_mask], near[1][thin_mask]]

    # Enforce strict 4-connectivity on every solid grain (without jumping across exclusions)
    g, e = _enforce_4_connected(g, e)
    # Guarantee mutual exclusivity and 100% accounting
    e[g > 0] = EXCL_NONE
    unassigned = (g == 0) & (e == 0)
    if unassigned.any():
        if (g > 0).any():
            # Assign any residual unassigned pixel to adjacent exclusion if surrounded, else nearest grain then re-enforce 4-conn
            e[unassigned] = EXCL_DEBRIS_DUST
        else:
            e[unassigned] = EXCL_UNMEASURABLE

    if reindex:
        u = np.unique(g[g > 0])
        if len(u) > 0:
            lut = np.zeros(int(g.max()) + 1, dtype=np.int32)
            lut[u] = np.arange(1, len(u) + 1, dtype=np.int32)
            g = lut[g]
    return g, e


def _enforce_4_connected(
    labels: np.ndarray,
    exclusion: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Keep largest 4-connected piece per grain ID and absorb orphan fragments strictly into 4-neighbors."""
    out = labels.copy()
    excl = exclusion.copy() if exclusion is not None else None
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    for _pass in range(4):
        changed = False
        ids = [int(x) for x in np.unique(out) if x > 0]
        slices = ndi.find_objects(out)
        h, w = out.shape
        for gid in ids:
            sl = slices[gid - 1]
            if sl is None:
                continue
            sub = out[sl]
            mask = (sub == gid).astype(np.uint8)
            n_cc, cc = cv2.connectedComponents(mask, connectivity=4)
            if n_cc <= 2:
                continue
            areas = np.bincount(cc.ravel())[1:]
            keep_cc = int(np.argmax(areas)) + 1
            r0, r1 = max(0, sl[0].start - 1), min(h, sl[0].stop + 1)
            c0, c1 = max(0, sl[1].start - 1), min(w, sl[1].stop + 1)
            for comp_id in range(1, n_cc):
                if comp_id == keep_cc:
                    continue
                comp_local = cc == comp_id
                # Coordinates in expanded window
                full_m = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
                dr = sl[0].start - r0
                dc = sl[1].start - c0
                full_m[dr : dr + sub.shape[0], dc : dc + sub.shape[1]] = comp_local.astype(np.uint8)
                nbr_ring = (cv2.dilate(full_m, cross) > 0) & (full_m == 0)
                win_g = out[r0:r1, c0:c1]
                nbr_g = win_g[nbr_ring]
                nbr_g = nbr_g[(nbr_g > 0) & (nbr_g != gid)]
                if len(nbr_g) > 0:
                    sub[comp_local] = int(np.bincount(nbr_g).argmax())
                else:
                    sub[comp_local] = 0
                    if excl is not None:
                        win_e = excl[r0:r1, c0:c1]
                        nbr_e = win_e[nbr_ring]
                        nbr_e = nbr_e[nbr_e > 0]
                        excl[sl][comp_local] = int(np.bincount(nbr_e).argmax()) if len(nbr_e) > 0 else EXCL_DEBRIS_DUST
                changed = True
        if not changed:
            break
    return out, excl


def render_view(
    world: FractureWorld,
    *,
    center_um: tuple[float, float] | None = None,
    hfw_um: float = 48.0,
    active_w: int = 768,
    active_h: int = 512,
    detector: str = "BSE",
    voltage_kv: float | None = None,
    shift_px: tuple[int, int] = (0, 0),
    add_footer: bool = True,
    footer_h: int | None = None,
    low_voltage_shadow: bool = False,
    render_seed: int | None = None,
) -> dict[str, Any]:
    """Render a calibrated camera view from a FractureWorld with exact ground-truth masks."""
    cfg = get_style_config(world.style)
    rng = np.random.default_rng(world.seed * 31 + (render_seed or 0) + (17 if detector == "SE" else 3))

    if center_um is None:
        center_um = (world.width_um * 0.5, world.height_um * 0.5)
    if voltage_kv is None:
        if low_voltage_shadow:
            voltage_kv = 5.0
        else:
            voltage_kv = 7.5 if detector == "BSE" else 10.0

    um_per_px = hfw_um / float(active_w)
    nm_per_px = um_per_px * 1000.0
    vfw_um = um_per_px * float(active_h)

    dx_px, dy_px = shift_px
    x_min = center_um[0] - 0.5 * hfw_um + dx_px * um_per_px
    y_min = center_um[1] - 0.5 * vfw_um + dy_px * um_per_px

    xs = x_min + (np.arange(active_w, dtype=np.float64) + 0.5) * um_per_px
    ys = y_min + (np.arange(active_h, dtype=np.float64) + 0.5) * um_per_px
    gx, gy = np.meshgrid(xs, ys)

    if footer_h is None:
        lo, hi = cfg["footer_height_range"]
        footer_h = int(rng.integers(lo, hi + 1)) if add_footer else 0

    if world.flat_control:
        img_f = np.full((active_h, active_w), 132.0, dtype=np.float32)
        # Subtle polishing gradient + vertical scan stripes
        img_f += (4.0 * np.sin(2.0 * math.pi * gx / 25.0)).astype(np.float32)
        col_stripes = rng.normal(0.0, 2.2, size=(1, active_w)).astype(np.float32)
        img_f += col_stripes
        for st in world.stamps:
            if st["kind"] == "flat_phase":
                dx = gx - st["x_um"]
                dy = gy - st["y_um"]
                c, s = math.cos(st["angle"]), math.sin(st["angle"])
                u = (c * dx + s * dy) / st["rx_um"]
                v = (-s * dx + c * dy) / st["ry_um"]
                m = (u * u + v * v) <= 1.0
                img_f[m] += 55.0
            elif st["kind"] == "flat_pore":
                m = ((gx - st["x_um"]) ** 2 + (gy - st["y_um"]) ** 2) <= (st["r_um"] ** 2)
                img_f[m] -= 95.0
            elif st["kind"] == "scratch":
                dx = gx - st["x0_um"]
                dy = gy - st["y0_um"]
                c, s = math.cos(st["angle"]), math.sin(st["angle"])
                along = c * dx + s * dy
                perp = np.abs(-s * dx + c * dy)
                m = (along >= 0.0) & (along <= st["length_um"]) & (perp <= max(0.08, 1.1 * um_per_px))
                img_f[m] -= st["depth"]
        img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=float(cfg["blur_sigma_px"]))
        img_f += rng.normal(0.0, float(cfg["noise_sigma"]), size=img_f.shape).astype(np.float32)
        active_u8 = np.clip(np.round(img_f), 0, 255).astype(np.uint8)
        full_u8 = (
            _draw_data_bar(
                active_u8,
                detector=detector,
                voltage_kv=voltage_kv,
                hfw_um=hfw_um,
                nm_per_px=nm_per_px,
                layout=str(cfg["footer_layout"]),
                footer_h=footer_h,
            )
            if add_footer
            else active_u8.copy()
        )
        return {
            "image": full_u8,
            "active_image": active_u8,
            "grain_labels": np.zeros((active_h, active_w), dtype=np.int32),
            "facet_labels": np.zeros((active_h, active_w), dtype=np.int32),
            "exclusion_labels": np.full((active_h, active_w), EXCL_UNMEASURABLE, dtype=np.uint8),
            "cleavage_ids": set(),
            "meta": {
                "style": world.style,
                "seed": world.seed,
                "flat_control": True,
                "surface_class": "flat_unetched",
                "detector": detector,
                "voltage_kV": float(voltage_kv),
                "hfw_um": round(float(hfw_um), 4),
                "pixel_size_nm": round(float(nm_per_px), 6),
                "image_width_px": int(active_w),
                "image_height_px": int(full_u8.shape[0]),
                "active_height_px": int(active_h),
                "footer_height_px": int(footer_h),
                "has_data_bar": bool(add_footer),
                "center_um": [round(float(center_um[0]), 4), round(float(center_um[1]), 4)],
                "shift_px": [int(dx_px), int(dy_px)],
                "mean_grain_um": float(world.mean_grain_um),
                "features": [],
            },
        }

    # Smooth spatial coordinate warp bends straight Voronoi walls into realistic curved boundaries
    wf = float(cfg["warp_freq"])
    wa = float(cfg["warp_amp_um"])
    ph = world.warp_phase
    wx = gx + wa * np.sin(wf * gy * 2.0 * math.pi + ph[0]) * np.cos(0.5 * wf * gx * 2.0 * math.pi + ph[1])
    wy = gy + wa * np.sin(wf * gx * 2.0 * math.pi + ph[2]) * np.cos(0.5 * wf * gy * 2.0 * math.pi + ph[3])

    # Restrict candidate grains to view bounding box + margin for speed
    margin = world.mean_grain_um * 3.0 + wa
    cand_mask = (
        (world.centers_um[:, 0] >= x_min - margin)
        & (world.centers_um[:, 0] <= x_min + hfw_um + margin)
        & (world.centers_um[:, 1] >= y_min - margin)
        & (world.centers_um[:, 1] <= y_min + vfw_um + margin)
    )
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) < 4:
        cand_idx = np.arange(len(world.centers_um))

    # Power diagram distance: d_power = ||p - c||^2 - r^2
    # Compute top-2 nearest grains per pixel in chunks to stay memory-light
    best_d = np.full((active_h, active_w), np.inf, dtype=np.float64)
    second_d = np.full((active_h, active_w), np.inf, dtype=np.float64)
    best_idx = np.zeros((active_h, active_w), dtype=np.int32)
    second_idx = np.zeros((active_h, active_w), dtype=np.int32)

    for ci in cand_idx:
        cx, cy = world.centers_um[ci]
        r2 = world.radii_um[ci] ** 2
        dp = (wx - cx) ** 2 + (wy - cy) ** 2 - r2
        m1 = dp < best_d
        m2 = (~m1) & (dp < second_d)
        # Demote previous best to second where new best wins
        second_d[m1] = best_d[m1]
        second_idx[m1] = best_idx[m1]
        best_d[m1] = dp[m1]
        best_idx[m1] = int(ci)
        second_d[m2] = dp[m2]
        second_idx[m2] = int(ci)

    raw_gid = best_idx + 1
    second_gid = second_idx + 1

    # Approximate signed distance to nearest power-diagram grain wall in micrometers
    c1 = world.centers_um[best_idx]
    c2 = world.centers_um[second_idx]
    sep = np.maximum(np.linalg.norm(c2 - c1, axis=-1), 1e-4)
    wall_dist_um = np.maximum(0.0, (second_d - best_d) / (2.0 * sep))

    # Build 2.5D faceted crystal cap elevation and exact sub-facet label map
    height = np.zeros((active_h, active_w), dtype=np.float64)
    facet_raw = np.zeros((active_h, active_w), dtype=np.int32)
    albedo_map = world.grain_albedo[best_idx]

    present_idx = np.unique(best_idx)
    facet_offset = 1
    for ci in present_idx:
        m = best_idx == ci
        cx, cy = world.centers_um[ci]
        dx = wx[m] - cx
        dy = wy[m] - cy
        planes = world.grain_facets[ci]
        # Evaluate each facet plane: z_j = z0 + c_j - sx_j*dx - sy_j*dy
        zs = world.grain_z0[ci] + planes[:, 2:3] - planes[:, 0:1] * dx[None, :] - planes[:, 1:2] * dy[None, :]
        win = np.argmin(zs, axis=0)
        z_cap = zs[win, np.arange(len(dx))]

        gid = int(ci) + 1
        if gid in world.socket_grain_ids:
            # Inverted concave cavity bowl
            z_cap = -0.95 - 0.55 * z_cap
            win = np.zeros_like(win)
        elif gid in world.shatter_grain_ids:
            z_cap = 0.05 * z_cap - 0.15
            win = np.zeros_like(win)

        height[m] = z_cap
        facet_raw[m] = facet_offset + win
        facet_offset += int(planes.shape[0])

    # Add parallel river-mark cleavage steps on cleavage grains
    cleavage_angles = {st["gid"]: st["angle"] for st in world.stamps if st["kind"] == "cleavage_meta"}
    for gid in world.cleavage_grain_ids:
        m = raw_gid == gid
        if not m.any():
            continue
        ang = cleavage_angles.get(gid, 0.4)
        coord = gx[m] * math.cos(ang) + gy[m] * math.sin(ang)
        height[m] += 0.035 * np.sin(2.0 * math.pi * coord / 0.48)

    # Apply per-wall dark recessed troughs and bright intergranular veins
    vein_boost = np.zeros((active_h, active_w), dtype=np.float32)
    trough_dark = np.zeros((active_h, active_w), dtype=np.float32)

    near_wall = wall_dist_um <= 0.48
    if near_wall.any():
        p1 = np.minimum(raw_gid[near_wall], second_gid[near_wall])
        p2 = np.maximum(raw_gid[near_wall], second_gid[near_wall])
        d_sub = wall_dist_um[near_wall]
        t_sub = np.zeros_like(d_sub, dtype=np.float32)
        v_sub = np.zeros_like(d_sub, dtype=np.float32)
        # Vectorize by unique pairs near walls
        pair_codes = p1.astype(np.int64) * 100000 + p2.astype(np.int64)
        uniq_codes, inv = np.unique(pair_codes, return_inverse=True)
        for u_i, code in enumerate(uniq_codes):
            a, b = int(code // 100000), int(code % 100000)
            if a in world.shatter_grain_ids and b in world.shatter_grain_ids:
                continue  # erased internal walls inside shatter patch
            props = world.wall_props.get((a, b), {"kind": 0.0, "width_um": 0.22, "strength": 55.0})
            pm = inv == u_i
            w_um = props["width_um"]
            prof = np.exp(-0.5 * (d_sub[pm] / max(0.06, 0.55 * w_um)) ** 2)
            if props["kind"] > 0.5:
                v_sub[pm] = props["strength"] * prof
            else:
                t_sub[pm] = props["strength"] * prof
        trough_dark[near_wall] = t_sub
        vein_boost[near_wall] = v_sub
        height[near_wall] -= (0.008 * t_sub)

    # Surface normals from height field gradient
    dz_dy, dz_dx = np.gradient(height, um_per_px)
    norm_mag = np.sqrt(dz_dx ** 2 + dz_dy ** 2 + 1.0)
    nx = -dz_dx / norm_mag
    ny = -dz_dy / norm_mag
    nz = 1.0 / norm_mag

    # Ambient occlusion proxy from local elevation relative to neighborhood mean
    sigma_ao = max(2.0, 0.85 / um_per_px)
    local_mean_z = ndi.gaussian_filter(height, sigma=sigma_ao)
    ao = np.clip(0.55 + 0.65 * (height - local_mean_z), 0.12, 1.25)

    az = math.radians(float(cfg["light_az_deg"]))
    el = math.radians(float(cfg["light_el_deg"]))
    lx, ly, lz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
    ndotl = nx * lx + ny * ly + nz * lz

    if detector == "SE":
        # Secondary electron topography: secant edge brightening + soft directional relief + AO
        secant = np.clip(1.0 / np.maximum(nz, 0.35) - 1.0, 0.0, 1.4)
        img_f = (
            106.0
            + 56.0 * ndotl
            + float(cfg["se_edge_gain"]) * secant * 0.45
            + 26.0 * (ao - 0.6)
            + 0.35 * albedo_map
            - 0.88 * trough_dark
            + 0.28 * vein_boost
        ).astype(np.float32)
    else:
        # Backscatter relief (BSE/RBSD): strong facet-tilt brightness steps + phase veins + dark crush
        tilt_gain = float(cfg["bse_tilt_gain"]) * (1.22 if low_voltage_shadow else 1.0)
        base = float(cfg["bse_base_level"]) - (18.0 if low_voltage_shadow else 0.0)
        img_f = (
            base
            + tilt_gain * (ndotl - 0.55)
            + 30.0 * (ao - 0.6)
            + albedo_map
            - 0.92 * trough_dark
            + 1.05 * vein_boost
        ).astype(np.float32)

    # Build exclusion masks & paint stamped microstructure features with exact truth
    exclusion = np.zeros((active_h, active_w), dtype=np.uint8)
    features_meta: list[dict[str, Any]] = []

    # Edge-vs-interior check for socket grains
    edge_raw_ids = set(
        int(x)
        for x in np.unique(np.r_[raw_gid[0], raw_gid[-1], raw_gid[:, 0], raw_gid[:, -1]])
    )

    k3 = np.ones((3, 3), dtype=np.uint8)
    for gid in world.socket_grain_ids:
        m = raw_gid == gid
        if int(m.sum()) < 25:
            continue
        exclusion[m] = EXCL_PULLOUT_SOCKET
        # Concave cavity bowl above black-clip floor with a bright polygonal cavity lip
        dt = ndi.distance_transform_edt(m)
        dt_norm = dt / max(1.0, float(dt.max()))
        bowl = 68.0 - 34.0 * dt_norm + 0.18 * (img_f - 100.0)
        img_f[m] = np.clip(bowl[m], 26.0, 96.0)
        eroded = cv2.erode(m.astype(np.uint8), k3) > 0
        lip = m & (~eroded)
        img_f[lip] = np.clip(img_f[lip] + 58.0, 95.0, 195.0)
        ys_m, xs_m = np.where(m)
        is_edge = gid in edge_raw_ids
        features_meta.append({
            "kind": "edge_socket" if is_edge else "interior_socket",
            "cx_px": round(float(xs_m.mean()), 1),
            "cy_px": round(float(ys_m.mean()), 1),
            "area_px": int(m.sum()),
            "raw_gid": gid,
        })

    for gid in world.shatter_grain_ids:
        m = raw_gid == gid
        if int(m.sum()) < 25:
            continue
        exclusion[m] = EXCL_AMBIGUOUS_CLEAVAGE
        img_f[m] = 148.0 + rng.normal(0.0, 5.0, size=int(m.sum()))

    for gid in world.dark_face_grain_ids:
        m = raw_gid == gid
        if int(m.sum()) < 25:
            continue
        if detector != "SE":
            # Dark-tilted solid crystal facet remains a solid grain (not excluded)
            img_f[m] = np.clip(img_f[m] - 32.0, 38.0, 132.0)
        ys_m, xs_m = np.where(m)
        features_meta.append({
            "kind": "dark_tilted_face",
            "cx_px": round(float(xs_m.mean()), 1),
            "cy_px": round(float(ys_m.mean()), 1),
            "area_px": int(m.sum()),
            "raw_gid": gid,
        })

    for st_i, st in enumerate(world.stamps):
        kind = st["kind"]
        if kind == "junction_pocket":
            dx = gx - st["x_um"]
            dy = gy - st["y_um"]
            ang = np.arctan2(dy, dx)
            ph = float(st_i) * 1.7 + 0.4
            r_mod = st["r_um"] * (1.0 + 0.22 * np.cos(2.0 * ang + ph) + 0.14 * np.cos(3.0 * ang - 1.3 * ph))
            m = (dx * dx + dy * dy) <= (r_mod * r_mod)
            if int(m.sum()) < 16:
                continue
            exclusion[m] = EXCL_DEBRIS_DUST
            base_v = 236.0 if detector != "SE" else 202.0
            img_f[m] = base_v + rng.normal(0.0, 7.5, size=int(m.sum()))
            ys_m, xs_m = np.where(m)
            features_meta.append({
                "kind": "junction_pocket",
                "cx_px": round(float(xs_m.mean()), 1),
                "cy_px": round(float(ys_m.mean()), 1),
                "diam_um": round(2.0 * st["r_um"], 3),
                "area_px": int(m.sum()),
            })
        elif kind == "droplet":
            m = ((gx - st["x_um"]) ** 2 + (gy - st["y_um"]) ** 2) <= (st["r_um"] ** 2)
            if int(m.sum()) < 5:
                continue
            # Stays inside its host grain (NOT excluded!)
            img_f[m] = (232.0 if detector != "SE" else 196.0) + rng.normal(0.0, 6.0, size=int(m.sum()))
            ys_m, xs_m = np.where(m)
            features_meta.append({
                "kind": "droplet",
                "cx_px": round(float(xs_m.mean()), 1),
                "cy_px": round(float(ys_m.mean()), 1),
                "diam_um": round(2.0 * st["r_um"], 3),
                "area_px": int(m.sum()),
            })
        elif kind == "pore":
            dx = gx - st["x_um"]
            dy = gy - st["y_um"]
            c, s = math.cos(st["angle"]), math.sin(st["angle"])
            u = (c * dx + s * dy) / st["rx_um"]
            v = (-s * dx + c * dy) / st["ry_um"]
            ang = np.arctan2(v, u)
            ph = float(st_i) * 2.1
            lim = 1.0 + 0.16 * np.cos(3.0 * ang + ph)
            m = (u * u + v * v) <= (lim * lim)
            if int(m.sum()) < 16:
                continue
            exclusion[m] = EXCL_VOID_PORE
            img_f[m] = rng.uniform(0.0, 14.0, size=int(m.sum()))
            ys_m, xs_m = np.where(m)
            features_meta.append({
                "kind": "pore",
                "cx_px": round(float(xs_m.mean()), 1),
                "cy_px": round(float(ys_m.mean()), 1),
                "area_px": int(m.sum()),
            })
        elif kind == "debris":
            dx = gx - st["x_um"]
            dy = gy - st["y_um"]
            ang = np.arctan2(dy, dx)
            ph = float(st_i) * 1.3 + 0.9
            r_mod = st["r_um"] * (1.0 + 0.24 * np.cos(2.0 * ang + ph) + 0.18 * np.cos(4.0 * ang - ph))
            m = (dx * dx + dy * dy) <= (r_mod * r_mod)
            if int(m.sum()) < 25:
                continue
            exclusion[m] = EXCL_DEBRIS_DUST
            # Speckled bright/dark crumbled rubble texture
            img_f[m] = 152.0 + rng.normal(0.0, 44.0, size=int(m.sum()))
            ys_m, xs_m = np.where(m)
            features_meta.append({
                "kind": "debris",
                "cx_px": round(float(xs_m.mean()), 1),
                "cy_px": round(float(ys_m.mean()), 1),
                "area_px": int(m.sum()),
            })

    # Clean up solid grain labels where exclusions sit, enforce 4-connectivity and consecutive IDs
    grain_labels = np.where(exclusion == 0, raw_gid, 0).astype(np.int32)
    grain_labels, exclusion = _enforce_4_connected(grain_labels, exclusion)
    # Remove tiny exclusion-rim slivers (< 0.45 um ECD) by absorbing into adjacent exclusion or neighbor
    min_sliver_px = max(8, int(round(math.pi * (0.225 / um_per_px) ** 2)))
    uniq_g, counts_g = np.unique(grain_labels, return_counts=True)
    for gid, cnt in zip(uniq_g, counts_g):
        if gid > 0 and cnt < min_sliver_px:
            m = grain_labels == gid
            grain_labels[m] = 0
            dil = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            nbr_g = grain_labels[dil & ~m]
            nbr_g = nbr_g[nbr_g > 0]
            if len(nbr_g) > 0:
                grain_labels[m] = int(np.bincount(nbr_g).argmax())
            else:
                nbr_e = exclusion[dil & ~m]
                nbr_e = nbr_e[nbr_e > 0]
                exclusion[m] = int(np.bincount(nbr_e).argmax()) if len(nbr_e) > 0 else EXCL_DEBRIS_DUST

    # Final cleanup pass: absorb any accidental thin exclusion sliver and enforce strict 4-connectivity
    grain_labels, exclusion = clean_cropped_masks(grain_labels, exclusion, nm_per_px, reindex=False)

    # Re-index surviving grain IDs cleanly 1..N while tracking cleavage_ids
    old_to_new: dict[int, int] = {}
    new_grain = np.zeros_like(grain_labels)
    new_cleavage: set[int] = set()
    next_id = 1
    for old_id in [int(x) for x in np.unique(grain_labels) if x > 0]:
        old_to_new[old_id] = next_id
        new_grain[grain_labels == old_id] = next_id
        if old_id in world.cleavage_grain_ids:
            new_cleavage.add(next_id)
        next_id += 1
    grain_labels = new_grain

    # Mask facet_labels cleanly to solid grains and reindex consecutively
    facet_labels = np.where(grain_labels > 0, facet_raw, 0).astype(np.int32)
    # Ensure each facet label belongs strictly to one grain
    combined_key = grain_labels.astype(np.int64) * 100000 + facet_labels.astype(np.int64)
    uniq_f = np.unique(combined_key[grain_labels > 0])
    facet_re = np.zeros_like(facet_labels)
    f_to_g: dict[int, int] = {}
    for fi, key in enumerate(uniq_f, start=1):
        m = combined_key == key
        if int(m.sum()) < 10:
            continue
        facet_re[m] = fi
        f_to_g[fi] = int(key // 100000)
    # Fill tiny dropped facet specks from nearest facet inside same grain
    dropped_f = (grain_labels > 0) & (facet_re == 0)
    if dropped_f.any() and (facet_re > 0).any():
        _, near = ndi.distance_transform_edt(facet_re == 0, return_indices=True)
        facet_re[dropped_f] = facet_re[near[0][dropped_f], near[1][dropped_f]]
    facet_labels = facet_re

    # Final instrument PSF blur, shot noise, scan-line noise, and clipping
    img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=float(cfg["blur_sigma_px"]))
    if detector != "SE":
        clip_lo = float(cfg["bse_black_clip"]) * 255.0
        img_f = (img_f - clip_lo) * (255.0 / max(1.0, 255.0 - clip_lo))
    img_f += rng.normal(0.0, float(cfg["noise_sigma"]), size=img_f.shape).astype(np.float32)
    img_f += rng.normal(0.0, float(cfg["scanline_sigma"]), size=(active_h, 1)).astype(np.float32)
    active_u8 = np.clip(np.round(img_f), 0, 255).astype(np.uint8)

    full_u8 = (
        _draw_data_bar(
            active_u8,
            detector=detector,
            voltage_kv=voltage_kv,
            hfw_um=hfw_um,
            nm_per_px=nm_per_px,
            layout=str(cfg["footer_layout"]),
            footer_h=footer_h,
        )
        if add_footer
        else active_u8.copy()
    )

    # Guarantee exact 100% active pixel accounting
    unassigned = (grain_labels == 0) & (exclusion == 0)
    if unassigned.any():
        exclusion[unassigned] = EXCL_DEBRIS_DUST

    return {
        "image": full_u8,
        "active_image": active_u8,
        "grain_labels": grain_labels,
        "facet_labels": facet_labels,
        "facet_to_grain": f_to_g,
        "exclusion_labels": exclusion,
        "cleavage_ids": new_cleavage,
        "meta": {
            "style": world.style,
            "seed": world.seed,
            "flat_control": False,
            "surface_class": "fracture",
            "detector": detector,
            "voltage_kV": float(voltage_kv),
            "hfw_um": round(float(hfw_um), 4),
            "pixel_size_nm": round(float(nm_per_px), 6),
            "image_width_px": int(active_w),
            "image_height_px": int(full_u8.shape[0]),
            "active_height_px": int(active_h),
            "footer_height_px": int(footer_h),
            "has_data_bar": bool(add_footer),
            "center_um": [round(float(center_um[0]), 4), round(float(center_um[1]), 4)],
            "shift_px": [int(dx_px), int(dy_px)],
            "mean_grain_um": float(world.mean_grain_um),
            "n_grains": int(grain_labels.max()),
            "features": features_meta,
            "dark_face_new_gids": sorted(old_to_new[g] for g in world.dark_face_grain_ids if g in old_to_new),
            "vein_mask": (vein_boost > 20.0).astype(np.uint8),
        },
    }
