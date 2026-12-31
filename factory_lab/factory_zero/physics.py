"""Coupled multi-domain physics engine for Factory Zero.

Unifies:
- Geometry file ingestion (.json, .stl ASCII/binary, .obj, or parametric specs)
- Polymer FDM extrusion, welding, warp, moisture, nozzle wear (via factory_lab.physics_models)
- Energy-conserving 1D FV thermal evolution with optional Memmert UF30 PI oven control
- Coupled material transformations: polymer annealing/creep, thermoset cure, magnet demag
- Multi-layer thermal stack transient response (clamping force, TIMs, debonds, DC heating)
- Wound soft-magnetic core impedance (N87, Kool Mu, mutual coupling, DC bias, skin/core loss)
- Exact 3D cuboid magnetostatics and flux-shaping perturbation
- Dielectric / capacitive gap & debond physics (FDC1004)
- Optional NdFeB SPS sintering/annealing coupling for virtual furnace transfer studies
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, replace
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate

from factory_lab import thermocouple
from factory_lab.physics_models import (
    PartGeometry,
    default_feedstocks,
    evaluate_regime,
)
from factory_lab.schemas import MachineConfig, ProcessRecipe

# The original public names delegate to the same converter as Factory Lab.
type_k_C = thermocouple.type_k_C
type_k_mV = thermocouple.type_k_mV

MU_0 = 4.0 * math.pi * 1e-7
EPS_0 = 8.854187817e-12
R_GAS = 8.314462618

NOMINAL_CELL_PARAMS: dict[str, float] = {
    "h_bench": 9.5,
    "h_oven": 21.0,
    "oven_gradient": 0.022,
    "oven_power_W": 1600.0,
    "oven_capacity_J_K": 16000.0,
    "oven_loss_W_K": 4.0,
    "oven_sensor_lag_s": 45.0,
    "oven_kp": 0.08,
    "oven_ki": 0.0002,
    "door_loss": 0.16,
    "probe_bias_surface": 0.05,
    "probe_bias_interior": 0.02,
    "debond_k_loss": 0.45,
    "oven_temp_offset_C": 0.0,
}

# ---------------------------------------------------------------------------
# 1. Geometry ingestion (.json, .stl ASCII/binary, .obj, or parametric dict)
# ---------------------------------------------------------------------------
def _mesh_properties(triangles: np.ndarray) -> dict[str, Any]:
    """Compute exact bounding box, surface area, and signed volume from (N, 3, 3) triangles (mm)."""
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError("mesh must contain at least one triangle")
    pts = triangles.reshape(-1, 3)
    if not np.isfinite(pts).all():
        raise ValueError("Mesh coordinates must be finite")
    # A volume integral needs a closed surface. Every edge must occur twice
    # in opposite directions, even in STL files with duplicated vertices.
    _, ids = np.unique(pts, axis=0, return_inverse=True)
    vertices = ids.reshape(-1, 3)
    edges = np.stack((vertices.ravel(), np.roll(vertices, -1, axis=1).ravel()), axis=1)
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    forward = edges[edges[:, 0] < edges[:, 1]]
    if np.any(counts != 2) or len(forward) != len(pairs) or not np.array_equal(
        np.unique(forward, axis=0), pairs
    ):
        raise ValueError("Expected a closed mesh with consistent face winding")
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    dims = np.maximum(hi - lo, 1e-6)
    # Reference the mesh itself so a distant CAD origin cannot dominate the sum.
    v0, v1, v2 = (triangles - lo).transpose(1, 0, 2)
    cross = np.cross(v1 - v0, v2 - v0)
    area_mm2 = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
    vol_mm3 = float(abs(np.sum(np.einsum("ij,ij->i", v0, cross))) / 6.0)
    if vol_mm3 <= 1e-9 or np.any(np.linalg.norm(cross, axis=1) == 0):
        raise ValueError("Mesh has zero volume or degenerate faces")
    # Characteristic wall/plate thickness from 2*V/A bounded by minimum dimension
    char_thick = min(float(dims[2]), max(0.5, 2.0 * vol_mm3 / max(1e-6, area_mm2)))
    return {
        "length_mm": round(float(dims[0]), 4),
        "width_mm": round(float(dims[1]), 4),
        "height_mm": round(float(dims[2]), 4),
        "wall_thickness_mm": round(float(char_thick), 4),
        "volume_mm3": round(vol_mm3, 4),
        "surface_area_mm2": round(area_mm2, 4),
        "triangle_count": len(triangles),
    }


def _parse_stl(raw: bytes) -> np.ndarray:
    """Parse binary or ASCII STL into (N, 3, 3) float64 triangle array."""
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if 84 + 50 * n_tri == len(raw) and n_tri > 0:
            tris = np.empty((n_tri, 3, 3), dtype=float)
            offset = 84
            for i in range(n_tri):
                vals = struct.unpack("<12fH", raw[offset : offset + 50])
                tris[i, 0] = vals[3:6]
                tris[i, 1] = vals[6:9]
                tris[i, 2] = vals[9:12]
                offset += 50
            return tris
    # ASCII STL
    text = raw.decode("utf-8", errors="strict")
    verts: list[list[float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError("Invalid STL geometry file")
    return np.asarray(verts, dtype=float).reshape(-1, 3, 3)


def _parse_obj(raw: bytes) -> np.ndarray:
    text = raw.decode("utf-8", errors="strict")
    verts: list[list[float]] = []
    tris: list[list[list[float]]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            refs = [int(p.split("/")[0]) for p in parts[1:]]
            if any(i == 0 or abs(i) > len(verts) for i in refs):
                raise ValueError("Invalid OBJ vertex reference")
            idxs = [i - 1 if i > 0 else i for i in refs]
            for k in range(1, len(idxs) - 1):
                tris.append([verts[idxs[0]], verts[idxs[k]], verts[idxs[k + 1]]])
    if not tris:
        raise ValueError("OBJ file contains no faces")
    return np.asarray(tris, dtype=float)


def load_geometry(
    spec: dict[str, Any] | None = None,
    *,
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Normalize geometry from a workspace design file (.stl/.obj/.json) or parametric dict."""
    if file_path is not None:
        if not file_path.is_file():
            raise FileNotFoundError(f"Geometry file not found: {file_path}")
        suffix = file_path.suffix.lower()
        raw = file_path.read_bytes()
        if suffix == ".stl":
            props = _mesh_properties(_parse_stl(raw))
            base = {"geometry_id": file_path.stem, "source_file": file_path.name, "format": "stl", **props}
        elif suffix == ".obj":
            props = _mesh_properties(_parse_obj(raw))
            base = {"geometry_id": file_path.stem, "source_file": file_path.name, "format": "obj", **props}
        elif suffix == ".json":
            loaded = json.loads(raw.decode("utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Geometry JSON must be an object")
            base = {"source_file": file_path.name, "format": "json", **loaded}
        else:
            raise ValueError(f"Unsupported geometry file format: {suffix}")
        if suffix in (".stl", ".obj") and spec:
            # A mesh fixes the physical envelope. Metadata and a more accurate
            # wall thickness are useful, but scaling requires a new mesh.
            bounds = {**base, "thickness_mm": base["height_mm"]}
            for key in ("length_mm", "width_mm", "height_mm", "thickness_mm",
                        "volume_mm3", "surface_area_mm2", "format", "source_file", "triangle_count"):
                if key in spec and spec[key] != bounds[key]:
                    raise ValueError(f"{key} conflicts with mesh geometry")
            if "side_mm" in spec and not spec["side_mm"] == base["length_mm"] == base["width_mm"]:
                raise ValueError("side_mm conflicts with mesh geometry")
        merged = {**base, **(spec or {})}
    else:
        merged = dict(spec or {})

    lx = float(merged.get("length_mm", merged.get("side_mm", 80.0)))
    ly = float(merged.get("width_mm", merged.get("side_mm", lx)))
    lz = float(merged.get("height_mm", merged.get("thickness_mm", 12.0)))
    wall = float(merged.get("wall_thickness_mm", min(lz, 4.0)))
    if not all(math.isfinite(x) and x > 0 for x in (lx, ly, lz, wall)):
        raise ValueError("Geometry dimensions must be strictly positive")
    vol = float(merged.get("volume_mm3", lx * ly * lz))
    area = float(merged.get("surface_area_mm2", 2.0 * (lx * ly + lx * lz + ly * lz)))
    if not all(math.isfinite(x) and x > 0 for x in (vol, area)) or vol > lx*ly*lz*1.00001:
        raise ValueError("Invalid area or volume for geometry bounds")
    out = {
        **merged,
        "geometry_id": str(merged.get("geometry_id") or "custom_part"),
        "length_mm": round(lx, 4),
        "width_mm": round(ly, 4),
        "height_mm": round(lz, 4),
        "thickness_mm": round(lz, 4),
        "wall_thickness_mm": round(wall, 4),
        "volume_mm3": round(vol, 4),
        "surface_area_mm2": round(area, 4),
    }
    return out


# ---------------------------------------------------------------------------
# 2. Polymer FDM printing (coupled to factory_lab.physics_models)
# ---------------------------------------------------------------------------
def fdm_build_extent_mm(geometry: dict[str, Any], rotation_deg: float) -> list[float]:
    """Rotate the design bounding box in the bed plane. Z defines the layer direction."""
    if not math.isfinite(rotation_deg):
        raise ValueError("rotation_deg must be finite")
    angle = math.radians(rotation_deg % 180)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    x, y = geometry["length_mm"], geometry["width_mm"]
    return [x * c + y * s, x * s + y * c, geometry["height_mm"]]


def simulate_fdm_print(
    *,
    machine_cfg: MachineConfig,
    material_id: str,
    recipe_dict: dict[str, Any],
    geometry: dict[str, Any],
    ambient_temp_C: float,
    ambient_rh_pct: float,
    co_located_load_W: float = 250.0,
    nozzle_wear_um: float = 0.0,
    lot_modifiers: dict[str, float] | None = None,
    machine_modifiers: dict[str, float] | None = None,
    drying_geometry: str = "loose_coil",
    lot_moisture_wt_pct: float | None = None,
) -> dict[str, Any]:
    """Simulate a full FDM print step, returning internal structure, wear increment, and initial T profile."""
    feedstocks = default_feedstocks()
    if drying_geometry not in ("loose_coil", "wound_spool"):
        raise ValueError(f"Unsupported drying_geometry {drying_geometry!r}")
    if material_id not in feedstocks:
        raise ValueError(f"Unsupported FDM feedstock: {material_id!r}")
    base_fs = feedstocks[material_id]
    lmod = lot_modifiers or {}
    mmod = machine_modifiers or {}

    fs = replace(
        base_fs,
        k_th_W_mK=base_fs.k_th_W_mK * float(lmod.get("k_factor", 1.0)),
        Tg_C=base_fs.Tg_C + float(lmod.get("Tg_shift_C", 0.0)),
        power_law_K_Pa_sn=base_fs.power_law_K_Pa_sn * float(lmod.get("viscosity_factor", 1.0)),
        cte_xy_ppm_K=base_fs.cte_xy_ppm_K * float(lmod.get("cte_factor", 1.0)),
        rh_saturation_wt_pct=base_fs.rh_saturation_wt_pct * float(lmod.get("moisture_factor", 1.0)),
    )

    # Effective nozzle diameter increases with abrasive wear
    eff_nozzle_mm = machine_cfg.nozzle_diameter_mm + max(0.0, nozzle_wear_um) * 1e-3
    mach = replace(
        machine_cfg,
        nozzle_diameter_mm=eff_nozzle_mm,
        z_offset_mm=machine_cfg.z_offset_mm + float(mmod.get("z_offset_drift_mm", 0.0)),
        bed_mesh_ptp_mm=machine_cfg.bed_mesh_ptp_mm * float(mmod.get("mesh_scale", 1.0)),
    )

    layer_h = float(recipe_dict.get("layer_height_mm", 0.28))
    line_w = float(recipe_dict.get("line_width_mm", max(0.45, 1.08 * machine_cfg.nozzle_diameter_mm)))
    speed = float(recipe_dict.get("print_speed_mm_s", 80.0))
    vol_flow = float(recipe_dict.get("volumetric_flow_mm3_s", speed * layer_h * line_w))

    recipe = ProcessRecipe(
        nozzle_temp_C=float(recipe_dict.get("nozzle_temp_C", 270.0)),
        bed_temp_C=float(recipe_dict.get("bed_temp_C", min(100.0, mach.max_bed_temp_C))),
        chamber_temp_C=float(recipe_dict.get("chamber_temp_C", 55.0 if mach.has_active_chamber else 0.0)),
        volumetric_flow_mm3_s=vol_flow,
        print_speed_mm_s=speed,
        accel_mm_s2=float(recipe_dict.get("accel_mm_s2", 8000.0)),
        layer_height_mm=layer_h,
        first_layer_height_mm=float(recipe_dict.get("first_layer_height_mm", 0.25)),
        line_width_mm=line_w,
        part_cooling_fan_frac=float(recipe_dict.get("part_cooling_fan_frac", 0.1)),
        aux_fan_frac=float(recipe_dict.get("aux_fan_frac", 0.0)),
        chamber_circ_fan_frac=float(recipe_dict.get("chamber_circ_fan_frac", 0.0)),
        pressure_advance_s=float(recipe_dict.get("pressure_advance_s", 0.032)),
        adhesion_aid=recipe_dict.get("adhesion_aid", "none"),
        feed_path=recipe_dict.get("feed_path", "external"),
        pre_dry_hours=float(recipe_dict.get("pre_dry_hours", 0.0)),
        pre_dry_temp_C=float(recipe_dict.get("pre_dry_temp_C", 25.0)),
    )

    # Invalid commands cannot start a job. Process failures during a possible
    # print (stall, warp, poor weld, etc.) still consume material and time.
    if not mach.has_active_chamber:
        # Preserve legacy ambient/no-heat settings using evaluate_regime's
        # active-heating threshold. An open machine cannot control room air.
        if recipe.chamber_temp_C > 26.0 or recipe.chamber_circ_fan_frac:
            raise ValueError(f"{mach.machine_id} has no heated chamber or chamber fan")
        recipe = replace(recipe, chamber_temp_C=ambient_temp_C)
    for name in ("nozzle_temp_C", "bed_temp_C", "chamber_temp_C"):
        limit = min(getattr(mach, "max_" + name), getattr(mach, "firmware_scaled_max_" + name))
        if getattr(recipe, name) > limit:
            raise ValueError(f"{mach.machine_id} {name} exceeds {limit:g} C")
    if recipe.print_speed_mm_s > mach.max_vel_mm_s or recipe.accel_mm_s2 > mach.max_accel_mm_s2:
        raise ValueError(f"{mach.machine_id} speed or acceleration exceeds the kinematic limits")
    if recipe.feed_path == "box" and not mach.has_box_feed:
        raise ValueError(f"{mach.machine_id} has no connected Box feed")

    lx, ly, lz = geometry["length_mm"], geometry["width_mm"], geometry["height_mm"]
    wall = geometry["wall_thickness_mm"]
    n_layers = max(1, round(lz / layer_h))
    part_geom = PartGeometry(
        geometry_id=geometry["geometry_id"],
        length_mm=lx,
        width_mm=ly,
        height_mm=lz,
        wall_thickness_mm=wall,
        layer_count=n_layers,
    )

    duty = float(mmod.get("print_duty", 0.85))
    vol_mm3 = float(geometry["volume_mm3"])
    print_s = vol_mm3 / (vol_flow * duty)
    print_hours = print_s / 3600.0

    # Pass continuous feedstock lot moisture directly into radial Fickian cylinder transport
    outcome = evaluate_regime(
        mach,
        fs,
        recipe,
        geometry=part_geom,
        ambient_rh_pct=ambient_rh_pct,
        ambient_temp_C=ambient_temp_C,
        co_located_load_W=co_located_load_W,
        print_hours_exposed=max(0.1, print_hours),
        drying_geometry=drying_geometry,
        initial_moisture_wt_pct=lot_moisture_wt_pct,
    )

    # Nozzle wear degrades dimensional accuracy & slightly raises void fraction beyond 40 um
    wear_void_penalty = max(0.0, (nozzle_wear_um - 35.0) * 0.0005)
    wear_dim_error_mm = 0.0012 * nozzle_wear_um
    void_frac = min(0.45, outcome.void_fraction + wear_void_penalty)
    debond_frac = float(outcome.metadata["interface_debond_fraction"])
    debond_k_loss = float(mmod.get("debond_k_loss", 0.45))

    k_eff = fs.k_th_W_mK * (1.0 - 1.5 * void_frac) * (1.0 - debond_k_loss * debond_frac)
    rho_eff = fs.rho_solid_kg_m3 * (1.0 - void_frac)
    mass_g = vol_mm3 * 1e-9 * rho_eff * 1e3

    # Build 1D through-thickness initial temperature profile after print completion
    n_cells = max(6, 2 * round(lz / 1.0 / 2))
    n_cells = min(64, n_cells)
    t_ch_eff = float(outcome.metadata["effective_chamber_temp_C"])
    t_bottom = min(recipe.bed_temp_C, 0.85 * recipe.bed_temp_C + 0.15 * t_ch_eff)
    t_top = min(
        recipe.nozzle_temp_C,
        t_ch_eff + 0.35 * max(0.0, recipe.bed_temp_C - t_ch_eff) + 12.0 * (speed / 80.0),
    )
    z_norm = np.linspace(0.0, 1.0, n_cells)
    t_profile = t_bottom * (1.0 - z_norm) + t_top * z_norm
    if not outcome.feasible:
        # Print aborted at ~5% progress
        print_s *= 0.05
        mass_g *= 0.05

    wear_delta_um = float(outcome.metadata["orifice_wear_um"])
    # Dimensional accuracy: shrinkage + wear error
    shrink_frac = fs.cte_xy_ppm_K * 1e-6 * max(0.0, fs.Tg_C - ambient_temp_C) * 0.35
    actual_length_mm = lx * (1.0 - shrink_frac) + wear_dim_error_mm
    actual_width_mm = ly * (1.0 - shrink_frac) + wear_dim_error_mm
    actual_height_mm = lz * (1.0 - 0.5 * shrink_frac) + 0.5 * wear_dim_error_mm

    return {
        "feasible": outcome.feasible,
        "resolved_recipe": asdict(recipe),
        "failure_modes": list(outcome.failure_modes),
        "print_min": round(print_s / 60.0, 3),
        "material_g": round(mass_g, 3),
        "nominal_feed_g": round(vol_mm3 * 1e-6 * fs.rho_solid_kg_m3 * (1 if outcome.feasible else 0.05), 3),
        "volumetric_flow_mm3_s": vol_flow,
        "void_fraction": round(void_frac, 6),
        "bulk_void_fraction": round(float(outcome.metadata["bulk_void_fraction"]), 6),
        "steam_void_fraction": round(float(outcome.metadata["steam_void_fraction"]), 6),
        "interlayer_weld_strength_frac": round(outcome.interlayer_weld_strength_frac, 5),
        "interface_debond_fraction": round(debond_frac, 5),
        "warp_deflection_mm": round(outcome.warp_deflection_mm, 5),
        "residual_stress_frac": round(min(1.0, 0.35 + 0.45 * (outcome.warp_deflection_mm / 1.5)), 4),
        "adhesion_margin_ratio": round(outcome.adhesion_margin_ratio, 4),
        "moisture_wt_pct": round(outcome.moisture_wt_pct_printed, 5),
        "k_eff_W_mK": round(k_eff, 5),
        "rho_eff_kg_m3": round(rho_eff, 3),
        "cp_J_kgK": fs.cp_J_kgK,
        "Tg_C": fs.Tg_C,
        "T_profile_C": [round(float(x), 3) for x in t_profile],
        "actual_dims_mm": [
            round(actual_length_mm, 4),
            round(actual_width_mm, 4),
            round(actual_height_mm, 4),
        ],
        "eff_line_width_mm": round(line_w + 0.0008 * max(0.0, nozzle_wear_um), 4),
        "wear_delta_um": round(wear_delta_um, 4),
        "peak_power_W": round(outcome.peak_power_W, 2),
        "ringing_overshoot_frac": round(outcome.ringing_overshoot_frac, 5),
        "dimensionless_groups": dict(outcome.dimensionless_groups),
        "effective_chamber_temp_C": round(t_ch_eff, 2),
    }


# ---------------------------------------------------------------------------
# 3. Energy-conserving 1D FV thermal evolution + Oven PI + Transformations
# ---------------------------------------------------------------------------
def thermal_thickness_mm(material_id, geometry):
    """Represent all exposed faces for the low-Biot reference. Polymers retain the slab model."""
    if material_id == "MIC6_Al":
        return 2 * geometry["volume_mm3"] / geometry["surface_area_mm2"]
    return geometry["thickness_mm"]


def cool_oven(ov, ambient_C, seconds, p):
    """Exact idle cooling with a first-order sensor following the changing air."""
    k = p["oven_loss_W_K"] / p["oven_capacity_J_K"]
    b = 1 / p["oven_sensor_lag_s"]
    a = math.exp(-k * seconds)
    lag = math.exp(-b * seconds)
    coupling = b * (a-lag) / (b-k) if not math.isclose(b,k) else b * seconds * a
    initial = ov["air"] - ambient_C
    ov["sensor"] = ambient_C + (ov["sensor"]-ambient_C)*lag + initial*coupling
    ov["air"] = ambient_C + initial*a


def oven_intervals(ov, ambient_C, p, oven_steps, preheat_min=0., flap_pct=0., duration_min=0.,
                   *, empty_chamber=False):
    """Advance the same one-way controller for a specimen, a drying lot or public-history replay."""
    first = True
    # A pre-step capture can already include a seated specimen and closed door.
    was_in_oven = ov.pop("initially_loaded", False)
    dt = .5
    ov_loss_eff = p["oven_loss_W_K"] * (1. + .65 * flap_pct/100.)
    # Build timeline of (t_end_s, in_oven, setpoint_C) segments
    segments: list[tuple[float, bool, float | None]] = []
    if not oven_steps:
        segments.append((max(0.0, duration_min) * 60.0, False, None))
    else:
        # Step schedule: preheat happens before specimen enters oven; door opens on load & unload
        t_cursor = 0.0
        pre_s = max(0.0, preheat_min) * 60.0
        for st in oven_steps:
            sp = float(st["setpoint_C"])
            step_s = max(0.0, float(st["minutes"]) * 60.0)
            seg_end = t_cursor + step_s
            if t_cursor < pre_s < seg_end:
                segments.append((pre_s - t_cursor, False, sp))
                segments.append((seg_end - pre_s, True, sp))
            elif seg_end <= pre_s:
                segments.append((step_s, False, sp))
            else:
                segments.append((step_s, True, sp))
            t_cursor = seg_end

    for seg_dur_s, in_oven, sp in segments:
        if in_oven and not was_in_oven and not empty_chamber:
            ov["air"] -= p["door_loss"] * (ov["air"] - ambient_C)
        was_in_oven = in_oven
        if sp is not None:
            ov["setpoint"] = sp
            ov["mode"] = "Manual"
        n_steps = math.ceil(seg_dur_s / dt) if seg_dur_s > 0 else 0
        h_step = seg_dur_s / n_steps if n_steps else 0.0
        if first:
            air_at_part = ambient_C + (ov["air"] - ambient_C) * (1 - p["oven_gradient"])
            yield 0., in_oven, air_at_part
            first = False
        for _ in range(n_steps):
            # Oven dynamics: oven_temp_offset_C shifts true air relative to displayed setpoint
            ov_off = float(p.get("oven_temp_offset_C", 0.0))
            if ov["mode"] == "Manual":
                err = (ov["setpoint"] + ov_off) - ov["sensor"]
                drive = p["oven_kp"] * err + ov["integral"]
                pwr = min(1.0, max(0.0, drive))
                if pwr == drive:
                    ov["integral"] += p["oven_ki"] * err * h_step
                loss = ov_loss_eff * (ov["air"] - ambient_C)
                ov["heat_J"] += pwr * p["oven_power_W"] * h_step
                ov["air"] += (pwr * p["oven_power_W"] - loss) / p["oven_capacity_J_K"] * h_step
            else:
                ov["air"] -= ov_loss_eff * (ov["air"] - ambient_C) / p["oven_capacity_J_K"] * h_step
            ov["sensor"] += (ov["air"] - ov["sensor"]) / p["oven_sensor_lag_s"] * h_step

            air_at_part = ambient_C + (ov["air"] - ambient_C) * (1.0 - p["oven_gradient"])
            yield h_step, in_oven, air_at_part
    if was_in_oven:
        # Unload door opening drops chamber air; timed program ends so heater returns to Idle and cools passively
        if not empty_chamber:
            ov["air"] -= p["door_loss"] * (ov["air"] - ambient_C)
        ov["mode"] = "Idle"
        ov["setpoint"] = ambient_C
        ov["integral"] = 0.0


def _thermal_recorder(period, duration_s, sample_times_s=None):
    """Sample the fixed integration grid without changing its physics.

    Off-grid indications interpolate between adjacent solver states. Include
    the final state on a regular grid. An explicit acquisition clock supplies
    exactly its own timestamps, without extra observations at either end.
    """
    if not math.isfinite(period) or period <= 0:
        raise ValueError("Sampling interval must be finite and positive")
    trace = []
    previous = None
    if sample_times_s is not None:
        if (not isinstance(sample_times_s, list) or not sample_times_s
                or any(type(t) not in (int, float) or not 0 <= t <= duration_s for t in sample_times_s)
                or any(round(a, 9) >= round(b, 9) for a, b in pairwise(sample_times_s))):
            raise ValueError("sample_times_s must strictly increase within the program (seconds)")
        clock = iter(sample_times_s)
        next_s = next(clock)
    else:
        clock = None
        next_s = 0.

    def record(elapsed, loaded, air, display, **specimen):
        nonlocal previous, next_s
        current = dict(chamber_air_C=air, oven_display_C=display, **specimen)
        while next_s <= elapsed + 1e-7:
            point = {"t_s": round(next_s, 9), "t_min": round(next_s / 60, 9), "in_oven": float(loaded)}
            if previous is None or abs(next_s - elapsed) < 1e-7:
                sampled = current
            else:
                t0, before = previous
                fraction = (next_s - t0) / (elapsed - t0)
                sampled = {k: before[k] + fraction * (v - before[k]) for k, v in current.items()}
            trace.append(point | {k: round(float(v), 4 if k == "cure_fraction" else 3)
                                  for k, v in sampled.items()})
            if clock is not None:
                next_s = next(clock, math.inf)
                continue
            if next_s >= duration_s - 1e-7:
                next_s = math.inf
                break
            next_s = min(len(trace) * period, duration_s)
        previous = elapsed, current

    return trace, record


def simulate_empty_oven(oven_state, ambient_C, cell_params, steps, flap_pct, sample_interval_s,
                        sample_times_s=None):
    """Closed-door run. There is no material, load transfer law or dummy coupon."""
    ov = dict(oven_state)
    minutes = sum(float(step["minutes"]) for step in steps)
    trace, record = _thermal_recorder(sample_interval_s, minutes * 60, sample_times_s)
    elapsed = 0.
    for dt, _, air in oven_intervals(ov, ambient_C, cell_params, steps, flap_pct=flap_pct,
                                     empty_chamber=True):
        elapsed += dt
        record(elapsed, False, air, ov["sensor"] - cell_params["oven_temp_offset_C"])
    return {"trace": trace, "oven_state": ov, "oven_min": minutes}


def _material_response(material_state):
    """One set of irreversible transformations for both slab and RC trajectories."""
    mstate = dict(material_state or {})
    cure_frac = float(mstate.get("cure_fraction") or 0.0)
    cure_A = float(mstate.get("cure_A_per_s") or 0.0)
    cure_Ea = float(mstate.get("cure_Ea_J_mol") or 56000.0)
    cure_n = float(mstate.get("cure_order_n") or 1.5)
    residual_stress = float(mstate.get("residual_stress_frac") or 0.0)
    warp_mm = float(mstate.get("warp_deflection_mm") or 0.0)
    Tg_C = float(mstate.get("Tg_C") or 102.0)
    magnet_T_max = mstate.get("magnet_T_max_C")
    irrev_br_loss = float(mstate.get("irreversible_br_loss_frac") or 0.0)

    if mstate.get("magnets") and magnet_T_max is None:
        magnet_T_max = min(float(m.get("T_max_C", 80.)) for m in mstate["magnets"])
    effects = {"cure_fraction": cure_frac, "residual_stress_frac": residual_stress,
                   "warp_deflection_mm": warp_mm, "irreversible_br_loss_frac": irrev_br_loss}

    def advance(h_step, t_bulk, t_surf):
        nonlocal cure_frac, residual_stress, warp_mm, irrev_br_loss
        if cure_A > 0.0 and cure_frac < 0.999:
            t_k = max(273.15, t_bulk + 273.15)
            rate = cure_A * math.exp(-cure_Ea / (R_GAS * t_k)) * max(0.0, 1.0 - cure_frac) ** cure_n
            cure_frac = min(1.0, cure_frac + rate * h_step)

        if residual_stress > 0.0 and t_bulk > 0.75 * Tg_C:
            # Arrhenius thermal stress relaxation during annealing
            relax_rate = 0.0005 * math.exp(min(6.0, 0.14 * (t_bulk - 0.85 * Tg_C)))
            d_stress = residual_stress * min(0.5, relax_rate * h_step)
            residual_stress = max(0.02, residual_stress - d_stress)
            warp_mm = max(0.01, warp_mm * (1.0 - 0.55 * (d_stress / max(0.05, residual_stress + d_stress))))

        if Tg_C < 400.0 and t_surf > Tg_C + 2.0:
            # Irreversible polymer creep / thermal sag above Tg + 2 C (bounded against numerical blowup)
            excess_creep = min(200.0, t_surf - (Tg_C + 2.0))
            creep_rate = 0.00018 * (excess_creep ** 1.4)
            warp_mm += creep_rate * h_step

        if magnet_T_max is not None and t_bulk > float(magnet_T_max):
            excess = t_bulk - float(magnet_T_max)
            # Irreversible demag increases steeply above grade knee temperature
            target_loss = min(0.65, 0.012 * excess + 0.0008 * (excess**2))
            irrev_br_loss = max(irrev_br_loss, target_loss)

        effects.update(cure_fraction=cure_frac, residual_stress_frac=residual_stress,
                       warp_deflection_mm=warp_mm, irreversible_br_loss_frac=irrev_br_loss)

    return effects, advance


SETTLED_C = 1e-6


def _only_cures_at(state, temp_C):
    """At this temperature no stress relaxes, no polymer creeps and no magnet weakens."""
    limits = [state["magnet_T_max_C"]] if state.get("magnet_T_max_C") is not None else [
        m.get("T_max_C", 80.) for m in state.get("magnets") or []]
    return temp_C <= min([.75 * float(state.get("Tg_C") or 102.), *map(float, limits)])


def _rest(effects, advance_material, temp_C, start_s, end_s):
    """Finish a wait for a part that already matches the room.

    Its temperature is constant, so only resin can still change, and slowly. Long
    waits then cost no more than short ones.
    """
    t, step = start_s, max(12., end_s / 7200)
    while end_s - t > 1e-6:
        before, h = effects["cure_fraction"], min(end_s - t, step)
        advance_material(h, temp_C, temp_C)
        t = end_s if effects["cure_fraction"] == before else t + h
        yield t


def simulate_thermal_step(
    *,
    T_profile_C: list[float],
    thickness_mm: float,
    k_W_mK: float,
    rho_kg_m3: float,
    cp_J_kgK: float,
    ambient_C: float,
    mode: str,  # "bench" or "oven"
    duration_min: float,
    oven_steps: list[dict[str, float]] | None = None,
    preheat_min: float = 0.0,
    fan_pct: float = 100.0,
    flap_pct: float = 0.0,
    oven_state: dict[str, float] | None = None,
    cell_params: dict[str, float] | None = None,
    sample_interval_s: float = 12.0,
    sample_times_s: list[float] | None = None,
    material_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance 1D through-thickness conduction + oven PI + coupled material transformations.

    Works seamlessly for bench waiting (mode='bench' or empty oven_steps) AND multi-step
    forced-air oven programs, conserving thermal energy exactly.
    """
    p = NOMINAL_CELL_PARAMS | (cell_params or {})
    if not all(math.isfinite(x) and x > 0 for x in (thickness_mm, rho_kg_m3, cp_J_kgK, k_W_mK, sample_interval_s)):
        raise ValueError("Positive finite material, geometry and sampling parameters required")
    if mode not in ("bench", "oven") or not T_profile_C:
        raise ValueError("Expected bench or oven mode and a nonempty temperature profile")
    T = np.asarray(T_profile_C, dtype=float).copy()
    T_initial_sum = float(np.sum(T))
    n_cells = len(T)
    L_m = thickness_mm * 1e-3
    dx = L_m / n_cells
    rho_cp = rho_kg_m3 * cp_J_kgK

    # Unconditionally stable implicit Backward Euler 1D finite volumes (handles polymers AND high-k Al/Cu cleanly)
    rho_cp_dx = rho_cp * dx
    g_in = k_W_mK / dx
    half_r = dx / (2.0 * k_W_mK)
    boundary_heat_J_m2 = 0.0

    def _solve_implicit_fv(t_old: np.ndarray, h_step_s: float, h_conv_val: float, env_temp: float) -> np.ndarray:
        n = len(t_old)
        c_dt = rho_cp_dx / max(1e-9, h_step_s)
        g_bc = 1.0 / (1.0 / max(1e-6, h_conv_val) + half_r)
        if n == 1:
            return np.array([(c_dt * t_old[0] + 2.0 * g_bc * env_temp) / (c_dt + 2.0 * g_bc)], dtype=float)
        # Tridiagonal Thomas algorithm: lower=-g_in, upper=-g_in, main=c_dt + (g_bc+g_in at ends, 2*g_in interior)
        main = np.full(n, c_dt + 2.0 * g_in, dtype=float)
        main[0] = c_dt + g_bc + g_in
        main[-1] = c_dt + g_bc + g_in
        rhs = c_dt * t_old
        rhs[0] += g_bc * env_temp
        rhs[-1] += g_bc * env_temp
        # Forward elimination
        c_prime = np.empty(n, dtype=float)
        d_prime = np.empty(n, dtype=float)
        c_prime[0] = -g_in / main[0]
        d_prime[0] = rhs[0] / main[0]
        for idx_i in range(1, n):
            denom = main[idx_i] + g_in * c_prime[idx_i - 1]
            c_prime[idx_i] = (-g_in / denom) if idx_i < n - 1 else 0.0
            d_prime[idx_i] = (rhs[idx_i] + g_in * d_prime[idx_i - 1]) / denom
        # Back substitution
        t_new = np.empty(n, dtype=float)
        t_new[-1] = d_prime[-1]
        for idx_i in range(n - 2, -1, -1):
            t_new[idx_i] = d_prime[idx_i] - c_prime[idx_i] * t_new[idx_i + 1]
        return t_new

    ov = {
        "air": ambient_C,
        "sensor": ambient_C,
        "integral": 0.0,
        "setpoint": ambient_C,
        "mode": "Idle",
        "heat_J": 0.0,
    } | (oven_state or {})

    fan_scale = 0.45 + 0.55 * max(0.0, min(100.0, fan_pct)) / 100.0
    h_oven_eff = p["h_oven"] * fan_scale

    effects, advance_material = _material_response(material_state)

    program = oven_steps if mode == "oven" else None
    can_rest = not program and _only_cures_at(material_state or {}, ambient_C)
    oven_active_s = sum(float(step["minutes"])*60 for step in program or [])
    trace, record = _thermal_recorder(
        sample_interval_s, oven_active_s if program else duration_min * 60., sample_times_s
    )
    t_total = 0.0
    peak_surface_C = float(T[-1])
    peak_center_C = float(0.5 * (T[n_cells // 2 - 1] + T[n_cells // 2]))

    def _surface_T(h_val: float, env_T: float) -> float:
        r_half = dx / (2.0 * k_W_mK)
        return float((T[-1] / r_half + h_val * env_T) / (1.0 / r_half + h_val))

    def _center_T() -> float:
        return float(np.mean(T[(n_cells - 1) // 2:n_cells // 2 + 1]))

    def sample():
        record(t_total, in_oven, air_at_part, ov["sensor"] - p["oven_temp_offset_C"],
               specimen_surface_C=t_surf, specimen_interior_C=t_cent,
               cure_fraction=effects["cure_fraction"])

    t_surf = float(T[-1])
    for h_step, in_oven, air_at_part in oven_intervals(ov, ambient_C, p, program, preheat_min, flap_pct, duration_min):
        if h_step == 0:
            t_cent = _center_T()
            sample()
            continue
        h_conv, env_T = (h_oven_eff, air_at_part) if in_oven else (p["h_bench"], ambient_C)

        # 1D unconditionally stable implicit finite volumes
        T = _solve_implicit_fv(T, h_step, h_conv, env_T)
        g_bc = 1.0 / (1.0 / max(1e-6, h_conv) + half_r)
        boundary_heat_J_m2 += g_bc * ((env_T - float(T[0])) + (env_T - float(T[-1]))) * h_step

        t_surf = _surface_T(h_conv, env_T)
        t_cent = _center_T()
        t_bulk = float(np.mean(T))
        peak_surface_C = max(peak_surface_C, t_surf)
        peak_center_C = max(peak_center_C, t_cent)

        advance_material(h_step, t_bulk, t_surf)

        t_total += h_step
        sample()
        if can_rest and all(abs(x - ambient_C) < SETTLED_C for x in (float(T[0]), t_cent, t_surf)):
            for elapsed in _rest(effects, advance_material, ambient_C, t_total, duration_min * 60.):
                t_total = elapsed
                sample()
            break

    slab_stored_J_m2 = rho_cp_dx * (float(np.sum(T)) - T_initial_sum)
    eb_denom = max(1.0, abs(slab_stored_J_m2), abs(boundary_heat_J_m2))
    eb_rel_err = abs(slab_stored_J_m2 - boundary_heat_J_m2) / eb_denom

    return {
        "T_profile_C": [round(float(x), 3) for x in T],
        "surface_C": round(t_surf, 3),
        "interior_C": round(_center_T(), 3),
        "peak_surface_C": round(peak_surface_C, 3),
        "peak_interior_C": round(peak_center_C, 3),
        "oven_min": round(oven_active_s / 60.0, 3),
        "elapsed_min": round(t_total / 60.0, 3),
        "oven_state": {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in ov.items()},
        **{k: round(v, 5) for k, v in effects.items()},
        "energy_balance": {
            "slab_stored_J_m2": round(slab_stored_J_m2, 4),
            "slab_boundary_heat_J_m2": round(boundary_heat_J_m2, 4),
            "rel_err": float(f"{eb_rel_err:.3e}"),
        },
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# 4. Multi-Layer Thermal Stack & Active DC Excitation (P1 / Interface Physics)
# ---------------------------------------------------------------------------
def _compressed_thickness_m(layer, clamp_force_N, default_mm):
    thickness = float(layer.get("thickness_mm", default_mm))
    compliance = float(layer.get("compliance_mm_per_100N", 0.0))
    if not math.isfinite(thickness) or thickness <= 0 or not math.isfinite(compliance) or compliance < 0:
        raise ValueError("Layer thickness must be positive and compliance nonnegative")
    # The assumed 20 micron compression stop must never thicken an initially thinner film.
    return 1e-3 * max(min(thickness, 0.02), thickness - compliance * clamp_force_N / 100)


THERMAL_LAYER_DEFAULTS = {"k_W_mK": 1.0, "rho_kg_m3": 2000.0, "cp_J_kgK": 900.0}

# HS25 nominal 14 g (Ohmite HS datasheet p. 2) × assumed effective 700 J/(kg K).
# Rounded engineering estimate. Keep the same package when plates are installed.
HEATER_CAPACITY_J_K = 10.0


def _contact_scale(clamp_force_N, contact_multiplier):
    if not 0 <= clamp_force_N <= 400 or not math.isfinite(contact_multiplier) or contact_multiplier <= 0:
        raise ValueError("Invalid clamp force or contact multiplier")
    return contact_multiplier * (100.0 / max(5.0, clamp_force_N)) ** 0.65


def simulate_thermal_stack_transient(
    *,
    layers: list[dict[str, Any]],
    power_W: float,
    ambient_C: float,
    duration_s: float = 120.0,
    sample_dt_s: float = 1.0,
    clamp_force_N: float = 100.0,
    heatsink_R_th_K_W: float = 3.5,
    fan_on: bool = False,
    initial_temps_C: dict[str, float] | None = None,
    cutoff_C: float | None = None,
    material_state: dict[str, Any] | None = None,
    heater_capacity_J_K: float | None = HEATER_CAPACITY_J_K,
    contact_multiplier: float = 1.0,
    load: str = "heater",
) -> dict[str, Any]:
    """Solve multi-node thermal RC stack under active DC step power P(t).

    Each layer has thermal capacitance C_i (J/K) and interface resistance R_i (K/W)
    dependent on clamping force, layer thickness/k, surface roughness, epoxy cure,
    and any continuous air debond gap (delta_gap / k_air).

    A separate resistive package exchanges heat with the first solid. If the
    first solid itself is the heater, or no heater is fitted (capacity None),
    power enters the first solid directly. The final dry contact in series with
    the sink and the other contacts share the same mounting quality estimate.
    """
    names, capacities, links, package, half_bulk = stack_network(
        layers, heater_capacity_J_K, clamp_force_N, heatsink_R_th_K_W, fan_on, contact_multiplier,
    )
    return _solve_stack_rc(
        names, capacities, links, initial_temps_C or {}, power_W, ambient_C, duration_s,
        sample_dt_s, clamp_force_N, cutoff_C, material_state, package=package, load=load, half_bulk=half_bulk,
    )


def stack_network(layers, heater_capacity_J_K, clamp_force_N, heatsink_R_th_K_W,
                  fan_on=False, contact_multiplier=1.):
    """Check each mount before consuming parts and use these same links during operation."""
    if not layers:
        raise ValueError("Thermal stack requires at least one layer")

    k_air = 0.028
    default_area_mm2 = float(layers[0].get("area_mm2", 50.8 * 50.8))
    r_ext = heatsink_R_th_K_W * (0.45 if fan_on else 1.0)
    if not math.isfinite(r_ext) or r_ext < 0:
        raise ValueError("Invalid heatsink resistance")
    contact_scale = _contact_scale(clamp_force_N, contact_multiplier)

    # Collapse stack into thermal-mass nodes separated by interface resistances
    mass_nodes: list[dict[str, Any]] = []
    pending_R = 0.0
    for index, lyr in enumerate(layers):
        kind = str(lyr.get("kind", "solid"))
        if not isinstance(lyr.get("is_heater", False), bool) or (lyr.get("is_heater") and (index or kind != "solid")):
            raise ValueError("Only the first solid layer may be marked is_heater=true")
        area_m2 = float(lyr.get("area_mm2", default_area_mm2)) * 1e-6
        k_val = float(lyr.get("k_W_mK", THERMAL_LAYER_DEFAULTS["k_W_mK"]))
        rho = float(lyr.get("rho_kg_m3", THERMAL_LAYER_DEFAULTS["rho_kg_m3"]))
        cp = float(lyr.get("cp_J_kgK", THERMAL_LAYER_DEFAULTS["cp_J_kgK"]))
        debond_um = float(lyr.get("debond_gap_um", 0.0))
        # Linked printed components already carry the FDM effective conductivity.
        void_frac = 0. if lyr.get("specimen_id") else float(lyr.get("void_fraction", 0.0))
        roughness_factor = float(lyr.get("roughness_factor", 1.0))
        if not all(math.isfinite(x) and x > 0 for x in (area_m2, k_val, rho, cp)):
            raise ValueError("Stack layers require positive area, conductivity, density and heat capacity")
        if not 0 <= void_frac <= 1 or not all(math.isfinite(x) and x >= 0 for x in (debond_um, roughness_factor)):
            raise ValueError("Invalid void fraction, debond gap or surface roughness")

        # Compress soft pad under clamp load
        eff_thick_m = _compressed_thickness_m(lyr, clamp_force_N, 1.)
        # Maxwell dispersed-void conductivity knockdown
        k_eff = k_val * (2.0 * k_val + k_air - 2.0 * void_frac * (k_val - k_air)) / max(
            1e-9, 2.0 * k_val + k_air + void_frac * (k_val - k_air)
        )
        r_bulk = eff_thick_m / (k_eff * area_m2)
        # Contact resistance scales inversely with clamp force
        r_contact_base = float(lyr.get("base_contact_R_K_W", 0.18 if kind == "interface" else 0.08))
        r_contact = r_contact_base * roughness_factor * contact_scale
        r_debond = (debond_um * 1e-6) / (k_air * area_m2)
        if not math.isfinite(r_contact) or r_contact < 0:
            raise ValueError("Invalid contact resistance")

        if kind == "interface":
            pending_R += r_bulk + r_contact + r_debond
        else:
            # Compression changes distance, not mass.
            c_th = rho * cp * area_m2 * float(lyr.get("thickness_mm", 1.)) * 1e-3
            mass_nodes.append(
                {
                    "name": str(lyr.get("name", f"node_{len(mass_nodes)}")),
                    "C_J_K": c_th,
                    "half_bulk": 0.5 * r_bulk,
                    "R_above_K_W": pending_R + 0.5 * r_bulk + r_contact + r_debond,
                }
            )
            pending_R = 0.5 * r_bulk

    if not mass_nodes:
        raise ValueError("Thermal stack must contain at least one solid thermal mass node")

    package = heater_capacity_J_K is not None and not layers[0].get("is_heater")
    if package:
        mass_nodes.insert(0, {"name": "heater", "C_J_K": heater_capacity_J_K})
    # Each face now participates. The first plate sees the heater across its
    # first contact and half-thickness, the last sees a dry fixture contact.
    links = [m["R_above_K_W"] for m in mass_nodes[1:]] + [pending_R + 0.08 * contact_scale + r_ext]
    names = [m["name"] for m in mass_nodes]
    capacities = [m["C_J_K"] for m in mass_nodes]
    columns = [name + suffix for name in names for suffix in ("", "_V", "_ok", "_cjc_C", "_raw_C")]
    if len(columns) != len(set(columns)) or "t_s" in names or not all(names):
        raise ValueError("Stack node names must give unique columns distinct from t_s")
    if not all(math.isfinite(v) and v > 0 for v in (*links, *capacities)):
        raise ValueError("Positive finite resistance and heat capacity required")
    return names, capacities, links, package, [m.get("half_bulk", 0.) for m in mass_nodes]


def face_weight(side, index, package, links, half_bulk):
    """Fraction of the link drop between the mass center and the solid boundary.

    Only the outer surfaces of solids mounted between heater and sink have a
    supported geometric interpretation. No internal sensor pockets are implied.
    """
    if side == "node":
        return 0.
    if package and index == 1 and side == "heater_side":
        return half_bulk[index] / links[0]
    if package and index == len(links) - 1 and side == "sink_side":
        return half_bulk[index] / links[-1]
    raise ValueError("Choose node, heater_side of the first plate or sink_side of the last plate "
                     "in a stack with a separate heater")


def _solve_stack_rc(names, capacities, links, initial, power_W, ambient_C, duration_s,
                    sample_dt_s, clamp_force_N, cutoff_C, material_state, *, package=False, load="heater", half_bulk=None):
    if load not in ("heater", "winding"):
        raise ValueError(f"Unknown heat source {load!r}")
    if not all(math.isfinite(v) and v > 0 for v in (duration_s, sample_dt_s, *links, *capacities)):
        raise ValueError("Positive finite step duration, sample period, resistance and heat capacity required")
    if not math.isfinite(power_W) or power_W < 0:
        raise ValueError("Step power must be nonnegative and finite")
    n = len(names)
    C = np.asarray(capacities)
    R_links = np.asarray(links)
    G = 1.0 / R_links
    face = int(package)
    source = face if load == "winding" else 0
    # A mounted probe tracks its node even while the drive is disconnected.
    # Its thermal loading on the apparatus is neglected.
    probe = (material_state or {}).get("tmp117")
    attached = probe is not None and probe["node"] in names
    if attached:
        pickup = names.index(probe["node"])
        side = probe.get("contact_side", "node")
        weight = face_weight(side, pickup, package, links, half_bulk)
        shunt, tau = probe["shunt"], probe["tau_s"]
        if not 0 <= shunt <= 1 or not math.isfinite(tau) or tau <= 0:
            raise ValueError("Invalid TMP117 shunt or response time")

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y)
        dy[source] += power_W
        for i in range(n - 1):
            q = G[i] * (y[i] - y[i + 1])
            dy[i] -= q
            dy[i + 1] += q
        dy[n - 1] -= G[n - 1] * (y[n - 1] - ambient_C)
        dy[:n] /= C
        if attached:
            contact = y[pickup]
            if weight:
                boundary = y[0] if side == "heater_side" else ambient_C
                contact += weight * (boundary - contact)
            dy[n] = ((1. - shunt)*contact + shunt*ambient_C - y[n]) / tau
        return dy

    # The physical endpoint is independent of the sensor sampling grid.
    t_eval = np.arange(0., duration_s, sample_dt_s)
    t_eval = np.append(t_eval[t_eval < duration_s], duration_s)
    y0 = np.array([initial.get(name, ambient_C) for name in names], dtype=float)
    if attached:
        y0 = np.append(y0, probe["temp_C"])

    def cutoff(_t, y):
        return cutoff_C - max(y[:n])

    cutoff.terminal = True
    cutoff.direction = -1
    step_power = power_W
    tripped = bool(cutoff_C is not None and max(y0[:n]) >= cutoff_C and power_W > 0)
    powered_s = 0. if tripped or power_W == 0. else duration_s
    if tripped:
        power_W = 0.
    # Apply the slab's material kinetics independently of the requested sampling
    # grid. Resistances are fixed during each pulse and updated on handoff.
    transform = bool(material_state and (material_state.get("magnets")
                     or material_state.get("cure_A_per_s") or material_state.get("residual_stress_frac")
                     or float(material_state.get("Tg_C", 660.)) < 400))
    options = {"method": "Radau", "rtol": 1e-7, "atol": 1e-8, "dense_output": transform}
    sol = integrate.solve_ivp(rhs, (0., duration_s), y0, t_eval=t_eval,
                              events=cutoff if cutoff_C is not None and power_W > 0 else None, **options)
    if not sol.success:
        raise ValueError(sol.message)
    temps = sol.y
    segments = [sol]
    if sol.status == 1:
        # An open G14 interrupts power at the threshold, then the stack cools passively.
        tripped = True
        powered_s = float(sol.t_events[0][0])
        power_W = 0.
        if len(sol.t) < len(t_eval):
            tail = integrate.solve_ivp(rhs, (sol.t_events[0][0], duration_s), sol.y_events[0][0],
                                       t_eval=t_eval[len(sol.t):], **options)
            if not tail.success:
                raise ValueError(tail.message)
            temps = np.hstack((temps, tail.y))
            segments.append(tail)

    effects = {}
    if transform:
        effects, advance_material = _material_response(material_state)
        for segment in segments:
            # Include the actual cutoff instant even if it was never sampled.
            start, end = segment.sol.t_min, segment.sol.t_max
            if end <= start:
                continue
            stop = end
            if power_W == 0 and _only_cures_at(material_state, ambient_C):
                warm = np.abs(segment.sol(segment.sol.ts)[:n] - ambient_C).max(axis=0) >= SETTLED_C
                last = np.flatnonzero(warm)[-1] + 1 if warm.any() else 0
                end = float(segment.sol.ts[min(max(last, 1), len(warm) - 1)])
            count = math.ceil((end - start) / .5)
            h = (end - start) / count
            field = segment.sol(np.linspace(start, end, count + 1)[1:])[face:n]
            for bulk, surface in zip(np.average(field, axis=0, weights=C[face:n]), field[0]):
                advance_material(h, float(bulk), float(surface))
            for _ in _rest(effects, advance_material, ambient_C, end, stop):
                pass

    # A disconnected heater above a powered winding stores energy transiently
    # but carries no heat in the steady path to ambient.
    r_total_steady = float(np.sum(R_links[source:]))
    r_internal = float(np.sum(R_links[source:-1]))
    final_T = {name: round(float(temps[i, -1]), 6) for i, name in enumerate(names)}
    traces = {
        "t_s": t_eval.tolist(),
        **{name: temps[i].round(4).tolist() for i, name in enumerate(names)},
    }
    return {
        "material_effects": effects,
        # Keep the original plate order for default connected channels.
        "node_names": names[face:] + names[:face],
        "specimen_nodes": names[face:],
        "network_order": names,
        "capacities_J_K": list(capacities),
        "energy_in_J": step_power * powered_s,
        **({"tmp117_C": float(temps[n, -1])} if attached else {}),
        "R_links_K_W": [round(float(r), 5) for r in R_links],
        "R_internal_K_W": round(r_internal, 5),
        "R_total_K_W": round(r_total_steady, 5),
        "power_W": round(step_power, 4),
        "thermal_cutoff_G14_tripped": tripped,
        "clamp_force_N": round(clamp_force_N, 3),
        "final_temps_C": final_T,
        "traces": traces,
    }


def step_stack(state, ambient_C, power_W, duration_s, sample_dt_s, fan_on=False, *, load="heater"):
    """Both powered and passive steps start at the current specimen temperatures."""
    cutoff = 107. if state.get("has_thermal_cutoff_G14") else None
    surface = float(state.get("surface_C", ambient_C))
    layers = state.get("layers")
    force = float(state.get("clamp_force_N", 100.))
    contact = float(state.get("contact_multiplier", 1.))
    heater = float(state.get("heater_capacity_J_K", HEATER_CAPACITY_J_K)) if state.get("heater_R_ohm") else None
    sink = float(state.get("heatsink_R_th_K_W", 3.5))
    if not layers:
        # A bare heater sits directly on the sink. Standalone windings retain
        # their separate single-node approximation.
        if heater is not None:
            c, r = heater, sink + 0.08 * _contact_scale(force, contact)
        else:
            c, r = float(state.get("C_total_J_K", 80.)), float(state.get("R_total_K_W", 5.))
        return _solve_stack_rc(
            ["surface"], [c], [r], {"surface": surface}, power_W, ambient_C, duration_s, sample_dt_s,
            force, cutoff, state,
        )
    initial = dict(state.get("node_temps_C", {}))
    for i, layer in enumerate(l for l in layers if l.get("kind") != "interface"):
        name = layer.get("name", f"node_{i}")
        initial.setdefault(name, surface if i == 0 else float(state.get("interior_C", surface)))
    return simulate_thermal_stack_transient(
        layers=layers, power_W=power_W, ambient_C=ambient_C, duration_s=duration_s,
        sample_dt_s=sample_dt_s, clamp_force_N=force, heatsink_R_th_K_W=sink,
        heater_capacity_J_K=heater, contact_multiplier=contact, load=load,
        fan_on=fan_on, initial_temps_C=initial, cutoff_C=cutoff, material_state=state,
    )


def apply_stack_temperatures(state, sim):
    """Hand the hot face and node field back to the specimen and slab approximation."""
    if effects := sim.get("material_effects"):
        state.update(effects)
        for layer in state.get("layers", []):
            if "cure_fraction" in layer:
                layer["cure_fraction"] = effects["cure_fraction"]
                if "k_cured_W_mK" in layer:
                    layer["k_W_mK"] = layer["k_cured_W_mK"] * (.55 + .45 * effects["cure_fraction"])
        for magnet in state.get("magnets", []):
            magnet["irreversible_br_loss_frac"] = max(
                float(magnet.get("irreversible_br_loss_frac", 0.)), effects["irreversible_br_loss_frac"]
            )
    state["node_temps_C"] = dict(sim["final_temps_C"])
    if "tmp117_C" in sim:
        state["tmp117"]["temp_C"] = sim["tmp117_C"]
    values = [sim["final_temps_C"][name] for name in sim.get("specimen_nodes", sim["node_names"])]
    state["surface_C"] = values[0]
    state["interior_C"] = values[len(values) // 2]
    if state.get("T_profile_C"):
        # FV uses the last cell as the observed face. The node-to-slab map is approximate.
        x = np.linspace(0, len(values) - 1, len(state["T_profile_C"]))
        state["T_profile_C"] = np.interp(x, np.arange(len(values)), values[::-1]).tolist()


def stack_bench_trace(sim, ambient_C):
    """Use the same cooling trajectory for G03's bench channels as for the specimen."""
    names = sim["specimen_nodes"]
    trace = sim["traces"]
    return [
        {"t_min": t / 60., "in_oven": 0., "chamber_air_C": ambient_C,
             "specimen_surface_C": trace[names[0]][i], "specimen_interior_C": trace[names[len(names)//2]][i]}
        for i, t in enumerate(trace["t_s"])
    ]


# ---------------------------------------------------------------------------
# 5. Wound Magnetic Core & Coupled Inductor Impedance Physics (AD3)
# ---------------------------------------------------------------------------
def winding_length_m(core_props, turns):
    """Nominal square-section path with a 1.45 winding build allowance."""
    return turns * 4. * math.sqrt(float(core_props.get("A_e_mm2", 31.)) * 1e-6) * 1.45


def winding_resistance_ohm(core_props, wire_props, turns, temp_C, solder_contact_ohm):
    r_per_m = float(wire_props.get("resistance_ohm_per_m", 0.0842))
    alpha = float(wire_props.get("alpha_R_per_K", 0.00393))
    return winding_length_m(core_props, turns) * r_per_m * (1 + alpha * (temp_C - 20.)) + solder_contact_ohm


def simulate_wound_inductor(
    *,
    core_props: dict[str, Any],
    wire_props: dict[str, Any],
    turns_primary: int,
    turns_secondary: int = 0,
    coupling_k: float = 0.95,
    air_gap_mm: float = 0.0,
    temp_C: float = 22.0,
    dc_bias_A: float = 0.0,
    frequencies_Hz: list[float] | None = None,
    mode: str = "primary",  # primary, secondary, series_aiding, series_opposing
    lot_mu_factor: float = 1.0,
    solder_contact_ohm: float = 0.015,
    section_defects: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute complex impedance Z(f), L(f), R(f), Q(f), tan_delta, and segmented R."""
    freqs = frequencies_Hz or [100.0, 1000.0, 10_000.0, 100_000.0, 500_000.0]
    mu_i = float(core_props.get("mu_i", 1.0)) * lot_mu_factor
    a_e = float(core_props.get("A_e_mm2", 31.0)) * 1e-6
    l_e = float(core_props.get("l_e_mm", 54.0)) * 1e-3
    h_sat = float(core_props.get("H_sat_A_m", 1000.0))
    tc_C = float(core_props.get("Tc_C", 210.0))
    base_tan_d = float(core_props.get("loss_tan_delta_10kHz", 0.005))

    # Temperature permeability shift (falls sharply approaching Curie temperature)
    if mu_i > 1.5:
        if temp_C >= tc_C:
            mu_T = 1.0
        else:
            # Gentle rise then steep Curie drop
            frac = max(0.0, (temp_C - 25.0) / max(1.0, tc_C - 25.0))
            mu_T = mu_i * (1.0 + 0.15 * frac) * max(0.01, 1.0 - frac**4)
    else:
        mu_T = 1.0

    # Air gap reluctance knockdown
    gap_m = max(0.0, air_gap_mm) * 1e-3
    mu_gap = mu_T / (1.0 + mu_T * (gap_m / max(1e-6, l_e)))

    # DC bias permeability rolloff
    n_ref = max(1, turns_primary)
    h_dc = n_ref * abs(dc_bias_A) / max(1e-6, l_e)
    rolloff_exp = float(core_props.get("rolloff_exp", 2.6 if mu_i > 300 else 1.5))
    mu_eff = 1.0 + (mu_gap - 1.0) / (1.0 + (h_dc / max(1.0, h_sat)) ** rolloff_exp)

    l1_H = MU_0 * mu_eff * (turns_primary**2) * a_e / max(1e-6, l_e)
    l2_H = MU_0 * mu_eff * (turns_secondary**2) * a_e / max(1e-6, l_e) if turns_secondary > 0 else 0.0
    m_H = coupling_k * math.sqrt(max(0.0, l1_H * l2_H))

    if mode == "primary":
        l_dc_H = l1_H
        n_active = turns_primary
    elif mode == "secondary":
        if turns_secondary <= 0:
            raise ValueError("No secondary winding present on specimen")
        l_dc_H = l2_H
        n_active = turns_secondary
    elif mode == "series_aiding":
        if turns_secondary <= 0:
            raise ValueError("Series aiding requires both primary and secondary windings")
        l_dc_H = l1_H + l2_H + 2.0 * m_H
        n_active = turns_primary + turns_secondary
    elif mode == "series_opposing":
        if turns_secondary <= 0:
            raise ValueError("Series opposing requires both primary and secondary windings")
        l_dc_H = max(1e-9, l1_H + l2_H - 2.0 * m_H)
        n_active = turns_primary + turns_secondary
    else:
        raise ValueError(f"Unsupported winding measurement mode: {mode!r}")

    # Winding DC resistance (including temperature coefficient + solder joints)
    alpha_r = float(wire_props.get("alpha_R_per_K", 0.00393))
    r_dc = winding_resistance_ohm(core_props, wire_props, n_active, temp_C, solder_contact_ohm)
    d_wire_m = float(wire_props.get("diameter_mm", 0.511)) * 1e-3
    c_stray_F = max(1.5e-12, 0.35e-12 * n_active)

    # Segmented 4-section winding resistances (for A4_split_R self-observing diagnostics)
    sec_def = section_defects or {}
    sections = {}
    for idx in range(1, 5):
        key = f"S{idx}"
        dt_sec = float(sec_def.get(key, 0.0))
        sections[key] = round((r_dc / 4.0) * (1.0 + alpha_r * dt_sec), 5)

    sweep: list[dict[str, float]] = []
    rho_cu = 1.68e-8 * (1.0 + alpha_r * (temp_C - 20.0))
    for f in freqs:
        omega = 2.0 * math.pi * f
        delta_skin = math.sqrt(rho_cu / (math.pi * f * MU_0))
        x_skin = d_wire_m / (2.0 * max(1e-9, delta_skin))
        f_ac = 1.0 + 0.08 * (x_skin**3) / (1.0 + 0.08 * (x_skin**2))
        r_wire_ac = r_dc * f_ac

        # Core loss increases with frequency
        tan_d_f = base_tan_d * ((f / 10_000.0) ** 0.35) if mu_i > 1.5 else 0.0005
        r_core = omega * l_dc_H * tan_d_f
        z_series = complex(r_wire_ac + r_core, omega * l_dc_H)
        y_total = (1.0 / z_series) + complex(0.0, omega * c_stray_F)
        z_eff = 1.0 / y_total

        l_app_uH = (z_eff.imag / max(1e-9, omega)) * 1e6
        r_app = max(1e-6, z_eff.real)
        q_val = abs(z_eff.imag) / r_app
        phase_deg = math.degrees(math.atan2(z_eff.imag, z_eff.real))
        sweep.append(
            {
                "freq_Hz": float(f),
                "Z_mag_ohm": round(abs(z_eff), 5),
                "phase_deg": round(phase_deg, 4),
                "L_uH": round(l_app_uH, 4),
                "R_ohm": round(r_app, 5),
                "Q_factor": round(q_val, 3),
                "tan_delta": round(r_app / max(1e-9, abs(z_eff.imag)), 6),
            }
        )

    return {
        "mode": mode,
        "mu_eff": round(mu_eff, 3),
        "L_dc_uH": round(l_dc_H * 1e6, 4),
        "L1_uH": round(l1_H * 1e6, 4),
        "L2_uH": round(l2_H * 1e6, 4),
        "M_uH": round(m_H * 1e6, 4),
        "R_dc_ohm": round(r_dc, 5),
        "section_R_ohm": sections,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# 6. Exact 3D Cuboid Magnetostatics & Flux Shaping (matching field.py kernel)
# ---------------------------------------------------------------------------
def cuboid_demag_kernel(q_mm: np.ndarray, half_mm: np.ndarray) -> np.ndarray:
    """Exact field mu0*H per unit magnetization J for a uniformly magnetized cuboid at origin."""
    A = np.zeros(q_mm.shape[:-1] + (3, 3), dtype=float)
    for s in product((-1.0, 1.0), repeat=3):
        p = q_mm + half_mm * np.asarray(s, dtype=float)
        f = -float(s[0] * s[1] * s[2]) / (4.0 * math.pi)
        r = np.sqrt(np.sum(p * p, axis=-1))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            x, y, z = p[..., i], p[..., j], p[..., k]
            xr = x * r
            A[..., i, i] += f * np.arctan((y * z) / np.where(np.abs(xr) < 1e-18, 1e-18, xr))
            denom = np.maximum(1e-12, np.hypot(x, y))
            A[..., i, j] -= f * np.arcsinh(z / denom)
            A[..., j, i] = A[..., i, j]
    return A


def simulate_magnet_field_3d(
    *,
    magnets: list[dict[str, Any]],
    probe_point_mm: tuple[float, float, float],
    shapers: list[dict[str, Any]] | None = None,
    temp_C: float = 22.0,
) -> dict[str, Any]:
    """Compute exact 3-axis magnetic flux density (Bx, By, Bz) in mT at probe_point_mm.

    Each magnet dict specifies center_mm=[x,y,z], dims_mm=[a,b,t], Br_T, alpha_Br_per_K,
    irreversible_br_loss_frac, polarity (+1/-1 along z or [mx,my,mz]).
    Optional flux shapers (ferrite sheet / steel plate / magnetic composite overlay) perturb
    the field using dipole/image-method permeability response grounded to field.py.
    """
    pt = np.asarray(probe_point_mm, dtype=float)
    # Tiny offset avoids exact vertex/edge logarithmic singularities
    q_eps = np.array([1e-6, 2e-6, 0.0], dtype=float)
    sources = []
    for mag in magnets:
        center = np.asarray(mag.get("center_mm", [0.0, 0.0, 0.0]), dtype=float)
        dims = np.asarray(mag.get("dims_mm", [12.7, 6.35, 3.175]), dtype=float)
        br_nom = float(mag.get("Br_T", 1.32))
        alpha_br = float(mag.get("alpha_Br_per_K", -0.0011))
        irrev = float(mag.get("irreversible_br_loss_frac", 0.0))
        br_eff = br_nom * (1.0 - irrev) * max(0.05, 1.0 + alpha_br * (temp_C - 20.0))
        pol = mag.get("polarity", [0.0, 0.0, 1.0])
        direction = np.asarray([0., 0., pol] if isinstance(pol, (int, float)) else pol, dtype=float)
        norm = float(np.linalg.norm(direction))
        if direction.shape != (3,) or not math.isfinite(norm) or norm == 0.:
            raise ValueError("Magnet polarity needs a nonzero direction")
        sources.append((center, 0.5 * dims, direction * (br_eff / norm)))

    def primary_field(point):
        field = np.zeros(3, dtype=float)
        for center, half, polarization in sources:
            field += cuboid_demag_kernel(point - center + q_eps, half) @ polarization
        return field

    B_T = primary_field(pt)
    # Flux shaper / shielding perturbation (dipolar magnetization induced by primary field)
    for sh in shapers or []:
        mu_r = float(sh.get("mu_r", 1.0))
        if mu_r <= 1.001:
            continue
        sh_center = np.asarray(sh.get("center_mm", [0.0, 0.0, 2.0]), dtype=float)
        sh_dims = np.asarray(sh.get("dims_mm", [6.0, 4.0, 0.6]), dtype=float)
        # Compute primary field at shaper center and demagnetization-corrected induced polarization
        B_at_sh = primary_field(sh_center)

        # Self-demagnetization factor along each axis (Aharoni approximate ellipsoid/cuboid)
        chi = mu_r - 1.0
        # Flat slab along z has higher N_z than N_x, N_y
        inv_d = 1.0 / np.maximum(0.05, sh_dims)
        N_diag = inv_d / np.sum(inv_d)
        J_ind = (chi / (1.0 + chi * N_diag)) * B_at_sh
        K_sh = cuboid_demag_kernel((pt - sh_center) + q_eps, 0.5 * sh_dims)
        B_T += K_sh @ J_ind

    B_mT = B_T * 1000.0
    return {
        "probe_point_mm": [round(float(x), 4) for x in pt],
        "Bx_mT": round(float(B_mT[0]), 4),
        "By_mT": round(float(B_mT[1]), 4),
        "Bz_mT": round(float(B_mT[2]), 4),
        "B_mag_mT": round(float(np.linalg.norm(B_mT)), 4),
    }


# ---------------------------------------------------------------------------
# 7. Dielectric / Capacitive Stack Physics (FDC1004)
# ---------------------------------------------------------------------------
def simulate_capacitance_stack(
    *,
    electrode_area_mm2: float,
    layers: list[dict[str, Any]],
    moisture_wt_pct: float = 0.0,
    clamp_force_N: float = 0.0,
) -> dict[str, Any]:
    """Compute series-dielectric + fringing capacitance (pF) sensitive to air debonds and moisture."""
    if not layers or not math.isfinite(electrode_area_mm2) or electrode_area_mm2 <= 0:
        raise ValueError("Positive electrode area and at least one dielectric layer required")
    area_m2 = electrode_area_mm2 * 1e-6
    vacuum_equivalent_gap_m = 0.
    total_thick_m = 0.0
    for lyr in layers:
        eff_t = _compressed_thickness_m(lyr, clamp_force_N, .5)
        eps_r = float(lyr.get("eps_r", 3.0))
        # Moisture strongly raises polymer dielectric constant (water eps_r ~ 80)
        if lyr.get("hygroscopic", False):
            eps_r *= 1.0 + 0.25 * max(0.0, moisture_wt_pct)
        # Cure lowers epoxy permittivity slightly
        if "cure_fraction" in lyr:
            cf = float(lyr["cure_fraction"])
            eps_r = float(lyr.get("eps_r_uncured", eps_r * 1.3)) * (1.0 - cf) + eps_r * cf
        void_f = float(lyr.get("void_fraction", 0.0))
        if not math.isfinite(eps_r) or eps_r < 1 or not 0 <= void_f <= 1:
            raise ValueError("Invalid dielectric constant or void fraction")
        # Assumed first-order void correction bounded by vacuum permittivity.
        eps_eff = max(1., eps_r * (1.0 - 1.3 * void_f))
        vacuum_equivalent_gap_m += eff_t / eps_eff
        total_thick_m += eff_t

        debond_um = float(lyr.get("debond_gap_um", 0.0))
        if not math.isfinite(debond_um) or debond_um < 0:
            raise ValueError("Invalid dielectric gap")
        if debond_um > 0.0:
            # Continuous air gap (eps_r = 1.0) in series sharply drops stack capacitance!
            gap_m = debond_um * 1e-6
            vacuum_equivalent_gap_m += gap_m
            total_thick_m += gap_m

    c_plate_pF = EPS_0 * area_m2 / vacuum_equivalent_gap_m * 1e12
    # Perimeter fringing estimate
    side_m = math.sqrt(area_m2)
    c_fringe_pF = EPS_0 * 4.0 * side_m * math.log1p(side_m / max(1e-5, total_thick_m)) * 1e12 * 0.25
    return {
        "capacitance_plate_pF": round(c_plate_pF, 4),
        "capacitance_fringe_pF": round(c_fringe_pF, 4),
        "capacitance_total_pF": round(c_plate_pF + c_fringe_pF, 4),
        "total_gap_mm": round(total_thick_m * 1e3, 4),
    }


# ---------------------------------------------------------------------------
# 8. Optional Virtual / External NdFeB SPS Sintering & Annealing Physics
# ---------------------------------------------------------------------------
def simulate_sps_sinter_step(
    *,
    temp_C: float,
    hold_min: float,
    pressure_MPa: float,
    oxygen_wt_pct: float = 0.35,
    pyrometer_offset_C: float = 0.0,
    anneal_temp_C: float | None = None,
    anneal_min: float = 0.0,
) -> dict[str, Any]:
    """Illustrative SPS response only. No validated transfer or physical calibration."""
    t_true = temp_C + pyrometer_offset_C
    # Relative density rises sigmoidally with true SPS temperature and pressure
    dens_drive = (t_true - 740.0) / 35.0 + 0.015 * (pressure_MPa - 50.0) + 0.08 * math.log1p(hold_min)
    rel_density = 0.72 + 0.275 / (1.0 + math.exp(-max(-10.0, min(10.0, dens_drive))))
    # Excess oxygen and overheating decompose 2:14:1 into alpha-Fe, destroying Hci
    alpha_fe_frac = max(0.0, 0.08 * max(0.0, oxygen_wt_pct - 0.55) + 0.0012 * max(0.0, t_true - 920.0))
    grain_um = 0.45 * math.exp(max(-1.0, min(4.0, (t_true - 820.0) / 55.0))) * (1.0 + 0.02 * hold_min)
    # Coercivity peaks near optimal grain refinement + grain-boundary wetting anneal (~520 C)
    hci_base = 8.2 * (rel_density**1.5) * math.exp(-0.28 * max(0.0, grain_um - 0.8)) * max(0.1, 1.0 - 3.5 * alpha_fe_frac)
    if anneal_temp_C is not None and anneal_min > 0:
        wetting = math.exp(-(((anneal_temp_C - 520.0) / 75.0) ** 2)) * (1.0 - math.exp(-anneal_min / 30.0))
        hci_base *= 1.0 + 0.22 * wetting
    br_T = 0.84 * rel_density * max(0.2, 1.0 - 1.2 * alpha_fe_frac)
    return {
        "true_temp_C": round(t_true, 2),
        "relative_density": round(rel_density, 5),
        "density_kg_m3": round(rel_density * 7600.0, 1),
        "alpha_fe_fraction": round(alpha_fe_frac, 5),
        "mean_grain_um": round(grain_um, 4),
        "Br_T": round(br_T, 4),
        "Hci_kOe": round(hci_base, 3),
        "BHmax_MGOe": round(max(0.5, 17.5 * (br_T**2) * min(1.0, hci_base / 6.0)), 3),
    }
