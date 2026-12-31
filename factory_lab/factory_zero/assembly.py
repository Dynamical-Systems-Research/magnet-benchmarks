"""Bind existing printed articles to the thermal and dielectric layer models."""

import copy
import math

from .catalog import MATERIAL_CATALOG
from .instruments import stack_probe_nodes, tmp117_mount
from .physics import THERMAL_LAYER_DEFAULTS, apply_stack_temperatures, load_geometry, step_stack


def model_layers(layers, geometry):
    """Resolve catalog hypotheses without claiming to have consumed a part."""
    result = copy.deepcopy(layers)
    for layer in result:
        if "lot_id" in layer:
            raise ValueError("Model layers cannot consume lots. Link a printed plate by specimen_id.")
        if "material_id" not in layer:
            continue
        material = layer["material_id"]
        if material not in MATERIAL_CATALOG:
            raise ValueError(f"Unknown layer material_id: {material!r}")
        props = MATERIAL_CATALOG[material].properties
        layer.setdefault("area_mm2", geometry["length_mm"] * geometry["width_mm"])
        for key in (*THERMAL_LAYER_DEFAULTS, "compliance_mm_per_100N", "thickness_mm", "eps_r"):
            if key in props:
                layer.setdefault(key, props[key])
        if "dims_mm" in props and len(props["dims_mm"]) == 3:
            layer.setdefault("thickness_mm", props["dims_mm"][2])
    return result


def layer_evidence(state):
    """Public provenance and assumptions only. Never expose realized plate properties."""
    if not state.get("layers"):
        return {}
    if state.get("component_ids"):
        return {"layer_source": "printed_components"}
    defaults = []
    for index, layer in enumerate(state["layers"]):
        missing = {k: v for k, v in THERMAL_LAYER_DEFAULTS.items()
                   if k not in layer and (k == "k_W_mK" or layer.get("kind") != "interface")}
        if missing:
            defaults.append({"index": index, **missing})
    return {"layer_source": "model_only", "thermal_defaults": defaults}


def stack_geometry(specimens, component_ids, geometry_id):
    """Public envelope of the design, independent of the manufacturing outcome."""
    face = specimens[component_ids[0]].geometry
    return load_geometry(
        {
            "geometry_id": geometry_id,
            "length_mm": face["length_mm"],
            "width_mm": face["width_mm"],
            "height_mm": sum(specimens[s].geometry["height_mm"] for s in component_ids),
        }
    )


def plate_stack(specimens, target, layers, *, replay=False):
    """Resolve ordered plates without mutating stock. Return None for model-only layers.

    A blank stack represents the assembly identity. The first plate faces the
    heater. Flat aligned plates with matching design footprints exchange heat
    across their common realized area. Each plate is one isothermal node with
    its full retained heat capacity, including slight overhang after shrinkage.
    Contact resistance uses the stack model's assumed clamp law. Tilt, warp,
    lead losses, fixture mass and lateral gradients remain unresolved.

    The result is private. Rebuild it from estimated components in a branch.
    """
    if not any("specimen_id" in layer for layer in layers):
        return None
    if target.kind != "thermal_stack" or (not replay and target.status != "raw_blank"):
        raise ValueError("Assemble printed plates into a blank thermal_stack")

    parts = []
    temperatures = {}
    footprint = None
    columns = {"t_s", "t_min", "surface", "specimen_surface", "specimen_interior", "chamber_air"}
    for layer in layers:
        if "specimen_id" not in layer or layer.keys() - {"specimen_id", "name"}:
            raise ValueError("Every linked layer takes only specimen_id and optional name")
        sid = layer["specimen_id"]
        name = layer.get("name", sid)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Choose a nonempty layer name")
        fields = {name + suffix for suffix in ("", "_ok", "_V", "_cjc_C", "_raw_C")}
        if columns & fields:
            raise ValueError("Choose distinct layer names separate from time and built-in probes")
        columns.update(fields)
        part = specimens.get(sid)
        if part is None or part is target or part in parts:
            raise ValueError("Choose distinct existing components separate from the assembly")
        if not printed_height_support(part, replay=replay):
            raise ValueError(f"Component {sid} must be an available rectangular print_fdm plate")
        g = part.geometry
        size = g["length_mm"], g["width_mm"]
        if footprint is None:
            footprint = size
        if size != footprint:
            raise ValueError(
                "Linked layers need rectangular plates with matching design footprints"
            )
        parts.append(part)
        profile = part.state["T_profile_C"]
        temperatures[name] = sum(profile) / len(profile)

    if parts[0].material_id != target.material_id:
        raise ValueError("Use the first (heater-facing) plate's material_id on the blank stack")
    lengths, widths, heights = zip(*(p.state["actual_dims_mm"] for p in parts))
    area = min(lengths) * min(widths)
    height = sum(heights)
    mass = sum(p.state["mass_g"] for p in parts)
    nodes = []
    for name, part, thickness in zip(temperatures, parts, heights):
        state = part.state
        if min(area, thickness, state["mass_g"]) <= 0:
            raise ValueError("Plate dimensions and retained mass must be positive")
        nodes.append(
            {
                "name": name,
                "kind": "solid",
                "specimen_id": part.specimen_id,
                "area_mm2": area,
                "nominal_area_mm2": math.prod(footprint),
                "thickness_mm": thickness,
                "k_W_mK": state["k_eff_W_mK"],
                "rho_kg_m3": state["mass_g"] * 1e6 / (area * thickness),
                "cp_J_kgK": state["cp_J_kgK"],
                "void_fraction": state["void_fraction"] or 0.0,
                "eps_r": MATERIAL_CATALOG[part.material_id].properties.get("eps_r", 0.0),
                "hygroscopic": part.material_id == "PA6-CF20",
            }
        )

    result = {
        "component_ids": [p.specimen_id for p in parts],
        "layers": nodes,
        "electrode_area_mm2": min(400.0, math.prod(footprint)),
        "actual_dims_mm": [max(lengths), max(widths), height],
        "mass_g": mass,
        "rho_eff_kg_m3": mass * 1e6 / (area * height),
        "k_eff_W_mK": height / sum(n["thickness_mm"] / n["k_W_mK"] for n in nodes),
        "cp_J_kgK": sum(p.state["mass_g"] * p.state["cp_J_kgK"] for p in parts) / mass,
        "moisture_wt_pct": sum(p.state["mass_g"] * p.state["moisture_wt_pct"] for p in parts)
        / mass,
        "surface_emissivity": parts[0].state["surface_emissivity"],
        "T_profile_C": target.state["T_profile_C"],
    }
    if replay and any(h["operation"] == "heat_treat" and h.get("steps") for h in target.history):
        # The assembly's public oven history supersedes its individual plate histories.
        temperatures = {
            name: target.state["surface_C" if i == 0 else "interior_C"]
            for i, name in enumerate(temperatures)
        }
    apply_stack_temperatures(
        result, {"node_names": list(temperatures), "final_temps_C": temperatures}
    )
    return result


def restore_stack_temperatures(sp, measurements, now_min, ambient_C, *, tmp117_target_id=None):
    """Estimate heat left by completed pulses on a branch using public records.

    Assume equilibrium before the first pulse in this configuration. Use the
    panel power estimate or commanded heater excitation and take valid final
    Type K indications as approximate node temperatures. Unobserved nodes
    follow the nominal RC model. Reconstruct the current TMP117 mount using
    indicated die temperature and nominal contact, never its realized bias.
    """
    cutoff = max(
        (
            h["t_min"]
            for h in sp.history
            if h["operation"]
            in {
                "heat_treat",
                "assemble_stack",
                "rework_specimen",
            }
            and not h.get("oven_skipped")
        ),
        default=0.0,
    )
    last = None
    for m in measurements:
        read, cfg, start = m["readings"], m["config"], m["t_min"]
        if round(start, 2) < cutoff or read.get("replay"):
            continue
        mounted_read = (m["instrument_id"] == "G09_TMP" and sp.specimen_id == tmp117_target_id
                        and "mount_id" in read)
        if mounted_read:
            duration = 0.  # sample at onset; the next gap includes the measurement time
        elif m["instrument_id"] == "G06":
            power = read["delivered_power_W_est"]
            duration = float(cfg.get("duration_s", 10.0))
        elif m["instrument_id"] == "G03" and "active_excitation_W" in cfg:
            power = float(cfg["active_excitation_W"])
            duration = read["t_s"][-1]
        else:
            continue
        end = start + duration / 60
        if end > now_min + 1e-6:
            continue
        if last is None:
            nodes, *_ = stack_probe_nodes(sp.state)
            sp.state["node_temps_C"] = dict.fromkeys(nodes, ambient_C)
        elif start > last + 1e-6:
            dt = (start - last) * 60
            apply_stack_temperatures(sp.state, step_stack(sp.state, ambient_C, 0.0, dt, dt))
        if mounted_read:
            sp.state["tmp117"] = tmp117_mount(
                read["node"], read["thermal_paste"], read["mount_id"], read["temperature_C"],
                contact_side=read.get("contact_side", "node"),
            )
            last = start
            continue
        # Recover valid t=0 indications from the stored G03 summaries. These
        # constrain the die response even when a plate starts warm from printing.
        for name in sp.state["node_temps_C"]:
            if (rise := read.get(name + "_rise_K")) is not None:
                sp.state["node_temps_C"][name] = read[name + "_final_C"] - rise
        sim = step_stack(sp.state, ambient_C, power, duration, duration, cfg.get("fan_on", False),
                         load=read.get("load", "heater"))
        for name in sim["node_names"]:
            if read.get(name + "_final_C") is not None:
                sim["final_temps_C"][name] = read[name + "_final_C"]
        apply_stack_temperatures(sp.state, sim)
        last = end
    if last is not None and now_min > last + 1e-6:
        dt = (now_min - last) * 60
        apply_stack_temperatures(sp.state, step_stack(sp.state, ambient_C, 0.0, dt, dt))


def printed_height_support(sp, *, replay=False):
    """A rectangular printed plate, including incorporated parts only during reconstruction."""
    allowed = ("incorporated",) if replay else ("wip", "qualified")
    return (
        sp is not None
        and sp.status in allowed
        and any(
            h.get("operation") == "print_fdm" and h.get("outcome") == "made" for h in sp.history
        )
        and not any(
            h["operation"] in ("assemble_stack", "mix_and_coat", "wind_coil") for h in sp.history
        )
        and math.isclose(
            sp.geometry["volume_mm3"],
            math.prod(sp.geometry[k] for k in ("length_mm", "width_mm", "height_mm")),
            rel_tol=1e-5,
        )
    )


def height_check(sp, receipt, request):
    """Use the first two independent indications on this revision. Retain misses."""
    return {
        "prediction_sha256": receipt["sha256"],
        "height_mm": request["height_mm"],
        "tolerance_mm": request["tolerance_mm"],
        "evidence_class": "synthetic_simulation",
        "scope": "Unloaded height only. Pose, warp, remount error and physical calibration unverified.",
        "operation_count": len(sp.history),
        "observations": {},
        "status": "pending",
    }


def current_height_check(sp):
    check = sp.height_check
    if check and (
        not printed_height_support(sp)
        or any(
            op["operation"] != "wait_queue" and not op.get("oven_skipped")
            for op in sp.history[check["operation_count"] :]
        )
    ):
        return {**check, "status": "stale"}
    return check


def record_height(sp, measurement):
    check = current_height_check(sp)
    instrument = measurement["instrument_id"]
    if not check or check["status"] != "pending" or instrument not in ("F01", "F02"):
        return
    observations = check["observations"]
    if instrument in observations:
        return
    value = measurement["readings"]["thickness_mm" if instrument == "F01" else "height_mm"]
    observations[instrument] = {
        "event_id": measurement["event_id"],
        "height_mm": value,
        "observed_min": measurement["t_min"],
        "error_mm": value - check["height_mm"],
    }
    if len(observations) == 2:
        ok = all(abs(v["error_mm"]) <= check["tolerance_mm"] for v in observations.values())
        check["status"] = "within_tolerance" if ok else "miss"
    return check
