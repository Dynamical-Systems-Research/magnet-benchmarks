"""State-dependent virtual instruments for the lab and external characterization.

Every modeled instrument responds physically to specimen state, configuration,
fixtures, placement, and environment. Unsupported channels or invalid physical
queries always return an explicit unsupported result rather than random noise.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from . import usage
from .catalog import EQUIPMENT_CATALOG, MATERIAL_CATALOG
from .physics import (
    HEATER_CAPACITY_J_K,
    apply_stack_temperatures,
    face_weight,
    simulate_capacitance_stack,
    simulate_magnet_field_3d,
    simulate_wound_inductor,
    stack_network,
    step_stack,
    type_k_C,
    type_k_mV,
    winding_resistance_ohm,
)

_LEAD_RESISTANCE_OHM = .08


def stack_probe_nodes(state):
    """Resolve the same node names and heater placement for observation and replay."""
    if not state.get("layers"):
        return ["surface"], False, [], []
    capacity = float(state.get("heater_capacity_J_K", HEATER_CAPACITY_J_K)) if state.get("heater_R_ohm") else None
    names, _, links, package, half_bulk = stack_network(
        state["layers"], capacity, state.get("clamp_force_N", 100.), state.get("heatsink_R_th_K_W", 3.5),
        contact_multiplier=state.get("contact_multiplier", 1.),
    )
    return names, package, links, half_bulk


def tmp117_mount(node, paste, mount_id, temp_C, contact_factor=1., contact_side="node"):
    """Private die state. The two conductances point to the contact and room.

    Time constants, shunt fractions and repeat-mount variation are provisional.
    A poorer mount increases only the contact resistance, slowing response and
    increasing air shunting together. The probe's thermal loading is neglected.
    """
    tau, air = (3., .015) if paste else (9., .06)
    conductance = air + (1. - air) / contact_factor
    return {"node": node, "thermal_paste": paste, "mount_id": mount_id, "temp_C": temp_C,
            "tau_s": tau / conductance, "shunt": air / conductance, "contact_side": contact_side}


def _detach_tmp117(world):
    # A single physical sensor can remain attached to at most one specimen.
    for article in world.specimens.values():
        article.state.pop("tmp117", None)


def _unsupported(instrument_id: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "status": "unsupported",
        "supported": False,
        "available": False,
        "instrument_id": instrument_id,
        "reason": reason,
        "evidence_class": "synthetic_simulation",
        **extra,
    }


def _ok(
    instrument_id: str,
    readings: dict[str, Any],
    *,
    duration_min: float,
    operator_min: float,
    artifacts: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    evidence_class: str = "synthetic_simulation",
    concurrent_assets: tuple[str, ...] = (),
) -> dict[str, Any]:
    rec = EQUIPMENT_CATALOG.get(instrument_id)
    out: dict[str, Any] = {
        "status": "ok",
        "supported": True,
        "available": True,
        "instrument_id": instrument_id,
        "evidence_class": evidence_class,
        "physical_readiness_note": rec.physical_readiness if rec else "unknown",
        "duration_min": duration_min,
        "operator_min": round(operator_min, 3),
        "readings": readings,
        "blind_spots": list(rec.blind_spots) if rec else [],
    }
    if concurrent_assets:
        out["concurrent_assets"] = list(concurrent_assets)
    if warnings:
        out["warnings"] = warnings
    if artifacts:
        out["artifacts"] = artifacts
    return out


def _dc_load(state, config):
    """Resolve a selected heater or primary winding at the present start temperature."""
    wound = "turns_primary" in state
    load = config.get("load", "winding" if wound or "R_dc_ohm" in state else "heater")
    if load == "winding" and wound:
        core = MATERIAL_CATALOG.get(state.get("core_material", "air"))
        wire = MATERIAL_CATALOG[state.get("wire_material", "Cu_24AWG")]
        resistance = winding_resistance_ohm(
            core.properties if core else {}, wire.properties, int(state["turns_primary"]),
            float(state["surface_C"]), float(state.get("solder_contact_ohm", .015)),
        )
    elif load == "winding":
        resistance = float(state.get("R_dc_ohm", 0.))
    elif load == "heater":
        resistance = float(state.get("heater_R_ohm", 0.))
    else:
        resistance = 0.
    return load, resistance if math.isfinite(resistance) else 0.


def _tmp117_error(offsets, temp_C):
    """TMP117 accuracy is 0.1 C near room temperature and widens in steps to 0.3 C at 150 C."""
    widen = np.interp(temp_C, [-55, -40, -20, 50, 70, 100, 125, 150], [2.5, 1.5, 1, 1, 1.5, 2, 2.5, 3])
    return float(offsets.get("offset_C", 0.)) * float(widen)


def _graduation(mm):
    """F01 is read by eye to the nearest 0.0001 in."""
    return round(round(mm / .00254) * .00254, 4)


def _ohms(value):
    """X05 shows 2000 counts, so its smallest step grows with the range."""
    value = max(0., value)
    step = .1 if value < 200 else 1. if value < 2000 else 10.
    return round(round(value / step) * step, 1)


def _tc_in_range(temp_C):
    limits = EQUIPMENT_CATALOG["G03"].limits
    return limits["min_C"] <= temp_C <= limits["max_C"]


def _sample_type_k(world, name, junction_C):
    """Return compensated C, validity, raw V and CJC from one DAQ conversion."""
    eq = world.equipment["G03"]
    if (eq.status in ("offline", "broken", "unavailable")
            or world.equipment["G01"].status in ("offline", "broken", "unavailable")
            or name in eq.hidden_flags.get("broken_probes", [])):
        return None, 0, None, None
    offset = eq.hidden_offsets.get("probe_offset_"+name, eq.hidden_offsets.get("probe_offset_default", 0.))
    if not -200. <= junction_C + offset <= 1372.:
        return None, 0, None, None
    cjc = world.ambient["temp_C"] + 3 + world.rng.normal(0, .02)
    mv = type_k_mV(junction_C + offset) - type_k_mV(cjc) + world.rng.normal(0, .003)
    temp = type_k_C(mv + type_k_mV(cjc))
    valid = _tc_in_range(junction_C) and _tc_in_range(temp)
    return round(temp, 3) if valid else None, int(valid), round(mv / 1000, 7), round(cjc, 3)


# The ordering keeps the legacy seeded acquisition stable. The virtual wiring
# follows the TC_CHANNELS defaults in tools/capture/bench.py.
_THERMAL_PROBES = {"specimen_surface": "AIN1", "specimen_interior": "AIN2", "chamber_air": "AIN0"}


def oven_probe_setup(params, sp, machine_id):
    """Bind channels before the run. The thermal solver resolves one air zone and a slab."""
    locations = params.get("probe_locations_mm", {})
    if not isinstance(locations, dict) or ("probe_locations_mm" in params and not locations):
        raise ValueError("probe_locations_mm requires a nonempty map from connected probes to xyz")
    supported = tuple(_THERMAL_PROBES) if sp else ("chamber_air",)
    probes = params.get("probes", list(locations or supported))
    if (not isinstance(probes, list) or not probes or not all(p in supported for p in probes)
            or len(probes) != len(set(probes))):
        raise ValueError(f"Choose distinct oven probes from {supported}")
    if locations and set(probes) != locations.keys():
        raise ValueError("Each connected probe must have exactly one location")
    air_only = probes == ["chamber_air"]
    if air_only and "attachment" in params:
        raise ValueError("A free air probe has no specimen attachment")
    attachment = params.get("attachment", "free_air" if air_only else "kapton_tape")
    if attachment == "seated center":
        attachment = "seated_center"
    if not air_only and attachment not in ("kapton_tape", "seated_center"):
        raise ValueError("Use kapton_tape or seated_center for oven acquisition")
    if attachment == "seated_center" and "specimen_interior" not in probes:
        raise ValueError("seated_center requires a specimen_interior probe")

    if locations:
        limits = EQUIPMENT_CATALOG[machine_id].limits
        if "interior_dims_mm" not in limits:
            raise ValueError(f"No chamber geometry known for {machine_id}")
        width, height, depth = limits["interior_dims_mm"]
        room = (width, limits.get("usable_depth_mm", depth), height)
        center = [d / 2 for d in room]
        if sp:
            size = [sp.geometry[k] for k in ("length_mm", "width_mm", "height_mm")]
            if any(d > limit for d, limit in zip(size, room)):
                raise ValueError("Explicit xyz assumes a centered upright specimen fitting the usable chamber")
        for name, xyz in locations.items():
            if (not isinstance(xyz, list) or len(xyz) != 3
                    or not all(type(x) in (int, float) and 0 < x < limit for x, limit in zip(xyz, room))):
                raise ValueError(f"Place {name} strictly inside {room} mm, xyz from front left bottom")
            if not sp:
                continue
            dx, dy, dz = (abs(x - origin) for x, origin in zip(xyz, center))
            half_x, half_y, half_z = (d / 2 for d in size)
            on_face = dx <= half_x + 1e-9 and dy <= half_y + 1e-9
            if name == "chamber_air" and on_face and dz <= half_z + 1e-9:
                raise ValueError("Place chamber_air clear of the specimen")
            if name == "specimen_interior" and xyz != center:
                raise ValueError(f"Only the geometric center {center} mm is modeled for specimen_interior")
            if name == "specimen_surface" and not (on_face and math.isclose(dz, half_z)):
                raise ValueError("Place specimen_surface on a broad slab face")
    return {"probes": list(probes), "attachment": attachment, "probe_locations_mm": copy.deepcopy(locations)}


def record_type_k(world, sp, trace, minutes, source, *, attachment="kapton_tape",
                  probes=None, probe_locations_mm=None, sample_period_s=None, explicit_clock=False):
    """Freeze Type K observations once. Both interior mount descriptions retain the
    provisional lead-shunting model. There is no independent lag or field map."""
    eq = world.equipment["G03"]
    start = round(world.factory_clock_min - minutes, 6)
    trace_id = f"{sp.specimen_id}:{source}:{len(sp.history)}" if sp else f"{source}:empty:{len(world.lineage)}"
    probes = probes or (list(_THERMAL_PROBES) if sp else ["chamber_air"])
    meta = {"trace_id": trace_id, "source": source, "start_min": start,
            "end_min": round(world.factory_clock_min, 6), "recorded_probes": list(probes),
            "chamber_air_location": "bench" if source == "wait_queue" else source,
            "calibrated_min": eq.last_calibrated_min, "attachment": attachment}
    if sample_period_s is not None:
        meta.update(sample_period_s=sample_period_s, explicit_clock=explicit_clock,
                    probe_locations_mm=copy.deepcopy(probe_locations_mm or {}),
                    simulated_channels={name: _THERMAL_PROBES[name] for name in probes},
                    observation_model="Single air zone. Positions validate geometry only. Instantaneous Type K "
                                      "junctions with assumed lead shunting, unverified for either interior mount.")
    rows = []
    ambient = world.ambient["temp_C"]
    for pt in trace:
        row = {k: pt[k] for k in ("t_min", "t_s", "in_oven") if k in pt}
        if source != "wait_queue" and "oven_display_C" in pt:
            row["oven_display_C"] = pt["oven_display_C"]
        air = pt["chamber_air_C"] if pt["in_oven"] else ambient
        for name, bias in (("specimen_surface", "probe_bias_surface"),
                           ("specimen_interior", "probe_bias_interior"), ("chamber_air", None)):
            if name not in probes:
                continue
            body = pt[name+"_C"]
            junction = body + world.hidden_cell_params.get(bias, 0.) * (air - body)
            temp, ok, volts, cjc = _sample_type_k(world, name, junction)
            row.update({name+"_C": temp, name+"_ok": ok, name+"_V": volts, name+"_cjc_C": cjc})
        rows.append(row)
    return meta, rows


def _record_stack(world, specimen, sim, power, probes, attachment="kapton_tape", load="heater"):
    """Record only the connected probes. Later requests cannot add channels."""
    eq = world.equipment["G03"]
    air = world.ambient["temp_C"]
    shunt = .03 * {"kapton_tape": 1., "thermal_paste": .55, "loose": 1.8}[attachment]
    measured = {
        name: [_sample_type_k(world, name, t + shunt*(air-t)) for t in sim["traces"][name]]
        for name in probes
    }
    t_s = sim["traces"]["t_s"]
    specimen.state.pop("last_g03_trace", None)
    specimen.state["last_stack_transient"] = (
        {"trace_id": f"{specimen.specimen_id}:stack:{len(world.lineage)}",
             "calibrated_min": eq.last_calibrated_min, "start_min": world.factory_clock_min,
             "end_min": world.factory_clock_min+t_s[-1]/60, "attachment": attachment,
             "power_W": power, "load": load, "t_s": t_s, "clamp_force_N": float(specimen.state.get("clamp_force_N", 100.)),
             "thermal_cutoff_G14_tripped": sim["thermal_cutoff_G14_tripped"]},
        measured,
    )


def _stack_view(record, probes, correction, active=False):
    meta, measured = record
    t_s = list(meta["t_s"])
    summary = dict(meta, replay=not active, applied_offset_C=dict(correction), t_s=t_s)
    columns = {"t_s": t_s}
    for name in probes:
        raw, valid, volts, cjc = map(list, zip(*measured[name]))
        series = [round(v-float(correction.get(name, 0)), 3) if ok else None for v, ok in zip(raw, valid)]
        columns[name] = series
        columns[name+"_ok"] = valid
        columns[name+"_V"] = volts
        columns[name+"_cjc_C"] = cjc
        if name in correction:
            columns[name+"_raw_C"] = raw
        summary[name+"_valid_samples"] = sum(valid)
        summary[name+"_final_C"] = series[-1]
        summary[name+"_t10s_C"] = next((v for t, v in zip(t_s, series) if math.isclose(t, 10)), None)
        summary[name+"_rise_K"] = round(series[-1]-series[0], 3) if all(valid) else None
    return _ok("G03", summary, duration_min=t_s[-1]/60 if active else 0,
               operator_min=4 if active else 0, artifacts={"thermal_transient_csv": columns},
               concurrent_assets=("G06",) if active else ())


def measure_instrument(
    *,
    world: Any,
    instrument_id: str,
    target_id: str | None,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Execute one physically grounded virtual measurement on a specimen, machine, lot, ambient, or reference."""
    if instrument_id not in EQUIPMENT_CATALOG:
        return _unsupported(instrument_id, f"Unknown instrument_id: {instrument_id!r}")

    rec = EQUIPMENT_CATALOG[instrument_id]
    eq_state = world.equipment.get(instrument_id)
    if eq_state is not None and eq_state.status in ("offline", "broken", "unavailable"):
        return _unsupported(
            instrument_id,
            f"Instrument {instrument_id} is currently {eq_state.status} in this factory state.",
            equipment_status=eq_state.status,
        )
    if rec.simulation_status == "unsupported":
        return _unsupported(
            instrument_id,
            f"Instrument {instrument_id} ({rec.name}) has no validated physical observation model.",
        )
    if rec.category == "shared" and not world.allow_shared_access:
        return _unsupported(
            instrument_id,
            f"Shared asset {instrument_id} ({rec.name}) requires facility access authorization (access_unverified).",
        )

    bias_map: dict[str, float] = eq_state.hidden_offsets if eq_state else {}
    specimen = world.specimens.get(target_id) if target_id else None
    if specimen is not None and specimen.status == "shipped":
        return _unsupported(
            instrument_id,
            f"Specimen {target_id} has status 'shipped' and is no longer physically present in the laboratory.",
        )
    amb_T = float(world.ambient["temp_C"])
    amb_RH = float(world.ambient["rh_pct"])

    # Strict per-instrument config key validation so unsupported knobs are never silently ignored
    if rec.category in ("instrument", "shared", "external"):
        bad_cfg = sorted(set(config) - set(rec.configurable_parameters))
        if bad_cfg:
            return _unsupported(
                instrument_id,
                f"Unsupported config parameter(s) for {instrument_id}: {bad_cfg}. "
                f"Supported keys: {sorted(rec.configurable_parameters)}",
            )

    for key in ("thermal_paste", "remount", "ratchet_stop", "scale_calibrated", "fan_on", "shield_enabled",
                "osl_compensated", "cold_calibrated", "tare_zero", "door_open"):
        if key in config and type(config[key]) is not bool:
            return _unsupported(instrument_id, f"Expected Boolean {key}")
    if instrument_id == "F01" and "blade_mm" in config and target_id != "X18":
        return _unsupported("F01", "blade_mm requires the X18 reference")
    if instrument_id == "G09_TMP" and "bath_temp_C" in config and target_id != "CAL_ICE":
        return _unsupported("G09_TMP", "Bath settings require CAL_ICE")

    # --- G01: LabJack T8 (internal CJC + external voltage/shunt) ---
    if instrument_id == "G01":
        mode = str(config.get("mode", "internal_cjc"))
        if mode == "internal_cjc" and {"voltage_V", "shunt_ohm", "load"} & config.keys():
            return _unsupported("G01", "Voltage and shunt settings require shunt_power")
        if mode == "shunt_power" and "samples" in config:
            return _unsupported("G01", "Shunt mode returns one reading")
        samples = config.get("samples", 10)
        if type(samples) is not int or not 1 <= samples <= 600:
            return _unsupported("G01", "Expected 1 to 600 samples")
        if mode == "internal_cjc":
            if target_id in world.specimens:
                return _unsupported("G01", "Internal CJC does not measure a specimen")
            # Internal terminal block, about 6.5 C above ambient with a gentle warmup drift.
            base_K = (amb_T + 273.15) + 6.45 + float(bias_map.get("cjc_offset_K", 0.0))
            drift = 0.00033 * samples
            vals = [round(float(base_K + drift * (i / max(1, samples)) + rng.normal(0, 0.015)), 4) for i in range(samples)]
            return _ok(
                "G01",
                {
                    "channel": "TEMPERATURE_DEVICE_K",
                    "units": "K",
                    "samples": samples,
                    "mean_device_K": round(float(np.mean(vals)), 4),
                    "first_K": vals[0],
                    "last_K": vals[-1],
                    "warmup_drift_K": round(vals[-1] - vals[0], 4),
                    "note": "Internal T8 AIN0 terminal block temperature only; NOT ambient room or specimen temperature.",
                },
                duration_min=max(0.5, samples / 60.0),
                operator_min=1.0,
            )
        if mode == "shunt_power":
            if specimen is None:
                return _unsupported("G01", "shunt_power requires a target specimen with active or configured electrical load")
            load, r_load = _dc_load(specimen.state, config)
            if r_load <= 0.0:
                return _unsupported("G01", "Select an installed load ('heater' or 'winding')")
            shunt_ohm = float(config.get("shunt_ohm", 0.1))
            v_supply = float(config.get("voltage_V", specimen.state.get("last_excitation_V", 5.0)))
            if not math.isfinite(shunt_ohm) or shunt_ohm <= 0 or not 0. <= v_supply <= 30.:
                return _unsupported("G01", "Choose positive shunt_ohm and 0 to 30 V source")
            i_true = v_supply / (r_load + shunt_ohm + _LEAD_RESISTANCE_OHM)
            if i_true > 5. or i_true * max(shunt_ohm, r_load) > rec.limits["max_input_V"]:
                return _unsupported("G01", "Shunt circuit exceeds source current or T8 voltage range")
            v_shunt = i_true * shunt_ohm * (1.0 + float(bias_map.get("ain_gain_err", 0.0))) + float(rng.normal(0, 4e-6))
            v_kelvin = i_true * r_load * (1.0 + float(bias_map.get("ain_gain_err", 0.0))) + float(rng.normal(0, 2e-4))
            i_meas = v_shunt / shunt_ohm
            p_meas = v_kelvin * i_meas
            return _ok(
                "G01",
                {
                    "mode": "shunt_power",
                    "load": load,
                    "note": "Instantaneous shunted circuit at the present temperature. No sustained excitation.",
                    "shunt_voltage_V": round(v_shunt, 6),
                    "kelvin_load_voltage_V": round(v_kelvin, 5),
                    "current_A": round(i_meas, 5),
                    "delivered_power_W": round(p_meas, 5),
                    "inferred_load_R_ohm": round(v_kelvin / i_meas, 5) if i_true and i_meas > 0 else None,
                },
                duration_min=1.5,
                operator_min=2.0,
            )
        return _unsupported("G01", f"Unsupported G01 mode {mode!r}; supported modes are 'internal_cjc' and 'shunt_power'")

    # --- G03: 5x Omega Type K Thermocouples on LabJack T8 ---
    if instrument_id == "G03":
        oven = world.equipment.get(target_id) if target_id in ("OV01", "SIM_UF30_B") else None
        state = specimen.state if specimen else (oven.extra if oven else {})
        raw_trace = state.get("last_g03_trace")
        wants_replay = config.get("read_last_trace", True) and config.get("active_excitation_W") is None
        replay = bool(raw_trace) and wants_replay
        if (world.equipment["G01"].status in ("offline", "broken", "unavailable")
                and not (replay or (wants_replay and state.get("last_stack_transient")))):
            return _unsupported("G03", "New Type K readings require the G01 recorder")
        default_probes = ["chamber_air"] if oven else list(_THERMAL_PROBES)
        if replay:
            default_probes = list(raw_trace[0].get("recorded_probes", default_probes))
        probes = config.get("probes", config.get("locations", default_probes))
        if not isinstance(probes, list) or not probes or not all(isinstance(x, str) for x in probes) or len(set(probes)) != len(probes):
            return _unsupported("G03", "probes/locations must be a non-empty list")
        if len(probes) > rec.limits["num_probes"]:
            return _unsupported("G03", "Only five simultaneous probe locations are available")
        apply_cal = config.get("apply_calibration_offset_C", {})
        attachment = config.get("attachment", raw_trace[0]["attachment"] if replay else "kapton_tape")
        if ("probes" in config and "locations" in config) or ("read_last_trace" in config and type(config["read_last_trace"]) is not bool):
            return _unsupported("G03", "Use one probe list and a Boolean read_last_trace")
        if attachment == "seated center":
            attachment = "seated_center"
        if not replay and attachment not in ("kapton_tape", "thermal_paste", "loose"):
            return _unsupported("G03", "Unsupported attachment")
        if not isinstance(apply_cal, dict) or apply_cal.keys() - set(probes):
            return _unsupported("G03", "Specify offsets only for requested probes")
        shunt_mult = 1.0 if attachment == "kapton_tape" else (0.55 if attachment == "thermal_paste" else 1.8)
        broken_probes = set(eq_state.hidden_flags.get("broken_probes", [])) if eq_state else set()

        if any(type(v) not in (int, float) or not math.isfinite(v) for v in apply_cal.values()):
            return _unsupported("G03", "Expected finite numeric corrections")
        if "bath_temp_C" in config and target_id != "CAL_ICE":
            return _unsupported("G03", "Bath settings require CAL_ICE")
        if "fan_on" in config and config.get("active_excitation_W") is None:
            return _unsupported("G03", "fan_on requires active excitation")
        if target_id == "CAL_ICE" and config.keys() - {"probes", "locations", "bath_temp_C"}:
            return _unsupported("G03", "Bath returns raw indications only")
        # Calibration bath check (0 C ice bath or 60 C bath)
        if target_id == "CAL_ICE":
            bath_T = float(config.get("bath_temp_C", 0.0))
            if bath_T not in (0.0, 60.0) and not (0.0 <= bath_T <= 100.0):
                return _unsupported("G03", "Reference bath temperature must be between 0 and 100 C")
            out_probes = {}
            for pname in probes:
                if pname in broken_probes:
                    out_probes[pname] = {"temp_C": -9999.0, "volts_V": 0.0751, "valid_ok": 0}
                    continue
                off = float(bias_map.get(f"probe_offset_{pname}", bias_map.get("probe_offset_default", 0.0)))
                cjc = amb_T + 3.0 + float(rng.normal(0, 0.02))
                t_junc = bath_T + off
                mv = type_k_mV(t_junc) - type_k_mV(cjc) + float(rng.normal(0, 0.003))
                t_read = type_k_C(mv + type_k_mV(cjc))
                out_probes[pname] = {
                    "reference_C": bath_T,
                    "measured_C": round(t_read, 3),
                    "volts_V": round(mv / 1000.0, 7),
                    "cjc_C": round(cjc, 3),
                    "estimated_offset_C": round(t_read - bath_T, 3),
                    "valid_ok": 1,
                }
            return _ok("G03", {"target": "CAL_ICE", "probes": out_probes}, duration_min=8.0, operator_min=8.0)

        # Specimen thermal measurement (either latest thermal trace or current state / active stack step)
        if oven:
            if probes != ["chamber_air"] or config.get("active_excitation_W") is not None:
                return _unsupported("G03", "Oven targets support chamber_air only")
            if config.get("read_last_trace", True) and not raw_trace:
                return _unsupported("G03", "No empty oven recording. Use a specimen ID or read_last_trace=false.")
            if "attachment" in config and not replay:
                return _unsupported("G03", "A free air probe has no specimen attachment")
        elif specimen is None:
            return _unsupported("G03", f"G03 requires a valid specimen, oven or 'CAL_ICE'; got {target_id!r}")

        # If specimen has a thermal trace from heat_treat/wait_queue or active excitation, synthesize full TC trace
        if config.get("active_excitation_W") is not None:
            # Coupled Korad DC heating + Type K transient trace on a thermal stack!
            load, r_load = _dc_load(specimen.state, {"load": "heater"})
            if not specimen.state.get("layers") or r_load <= 0:
                return _unsupported("G03", "active_excitation_W requires a layered stack and heater")
            if "exposure_threshold_C" in config or config.get("read_last_trace"):
                return _unsupported("G03", "Active steps cannot request trace replay or interior exposure")
            if world.equipment["G06"].status in ("offline", "broken", "unavailable"):
                return _unsupported("G03", "Active excitation requires G06")
            pwr = float(config["active_excitation_W"])
            dur_s = float(config.get("duration_s", 60.0))
            circuit = r_load + _LEAD_RESISTANCE_OHM
            limits = EQUIPMENT_CATALOG["G06"].limits
            if not 0 <= pwr <= r_load * min(limits["max_A"], limits["max_V"] / circuit) ** 2:
                return _unsupported("G03", "Requested heater power is outside the G06 operating envelope")
            try:
                sim = step_stack(specimen.state, amb_T, pwr, dur_s,
                                 float(config.get("sample_period_s", 2.)), config.get("fan_on", False))
            except ValueError as exc:
                return _unsupported("G03", str(exc))
            if set(probes) - set(sim["node_names"]):
                return _unsupported("G03", f"Choose stack nodes from {sim['node_names']}")
            apply_stack_temperatures(specimen.state, sim)
            current = 0. if sim["thermal_cutoff_G14_tripped"] else math.sqrt(pwr / r_load)
            specimen.state.update(last_excitation_V=current*circuit, last_excitation_A=current,
                                  last_excitation_W=current**2*r_load, last_excitation_load=load)
            _record_stack(world, specimen, sim, pwr, probes, attachment)
            return _stack_view(specimen.state["last_stack_transient"], probes, apply_cal, active=True)

        if replay:
            req_period_s = float(config["sample_period_s"]) if config.get("sample_period_s") is not None else None
            req_dur_s = float(config["duration_s"]) if config.get("duration_s") is not None else None
            if req_period_s is not None and (not math.isfinite(req_period_s) or req_period_s <= 0.0):
                return _unsupported("G03", "sample_period_s must be strictly positive")
            if req_dur_s is not None and (not math.isfinite(req_dur_s) or req_dur_s <= 0.0):
                return _unsupported("G03", "duration_s must be strictly positive")

            meta, selected_trace = raw_trace
            if attachment != meta["attachment"]:
                return _unsupported("G03", "Cannot change stored attachment. Use read_last_trace=false for a new spot reading.")
            if set(probes) - set(default_probes):
                return _unsupported("G03", f"Stored thermal trace channels: {default_probes}")
            if "exposure_threshold_C" in config and "specimen_interior" not in probes:
                return _unsupported("G03", "Exposure requires the specimen_interior channel")
            trace_warnings: list[str] = []
            if req_dur_s is not None:
                max_t_min = req_dur_s / 60.0 + 1e-6
                selected_trace = [pt for pt in selected_trace if float(pt["t_min"]) <= max_t_min]
                if not selected_trace:
                    return _unsupported("G03", "No stored samples in this time window")
            if req_period_s is not None and len(selected_trace) > 1:
                native_dt_s = meta.get("sample_period_s", (selected_trace[1]["t_min"] - selected_trace[0]["t_min"]) * 60)
                if req_period_s < native_dt_s - 1e-6:
                    trace_warnings.append(
                        f"Requested sample_period_s={req_period_s:.1f}s is finer than stored trace resolution ({native_dt_s:.1f}s); returning native resolution."
                    )
                elif req_period_s > native_dt_s + 1e-6:
                    decimated = [selected_trace[0]]
                    last_kept_s = selected_trace[0].get("t_s", selected_trace[0]["t_min"] * 60)
                    for pt in selected_trace[1:]:
                        t_s = pt.get("t_s", pt["t_min"] * 60)
                        if t_s - last_kept_s + 1e-6 >= req_period_s:
                            decimated.append(pt)
                            last_kept_s = t_s
                    if decimated[-1] is not selected_trace[-1]:
                        decimated.append(selected_trace[-1])
                    selected_trace = decimated

            rows_out = []
            for pt in selected_trace:
                row = {k: pt[k] for k in ("t_min", "t_s", "in_oven", "oven_display_C") if k in pt}
                for name in probes:
                    for suffix in ("_C", "_V", "_cjc_C", "_ok"):
                        if name+suffix in pt:
                            row[name+suffix] = pt[name+suffix]
                    if name in apply_cal:
                        row[name+"_raw_C"] = row[name+"_C"]
                        if row[name+"_ok"]:
                            row[name+"_C"] = round(row[name+"_C"] - float(apply_cal[name]), 3)
                rows_out.append(row)
            summary = {**copy.deepcopy(meta), "samples": len(rows_out), "probes": probes, "replay": True,
                       "applied_offset_C": dict(apply_cal)}
            for pname in probes:
                good = [r[f"{pname}_C"] for r in rows_out if r.get(f"{pname}_ok") == 1]
                summary[f"{pname}_valid_samples"] = len(good)
                summary[f"{pname}_peak_C"] = round(max(good), 2) if good else None
                last = rows_out[-1].get(f"{pname}_C") if rows_out else None
                summary[f"{pname}_final_C"] = round(last, 2) if last is not None else None
            # Also compute exposure above optional threshold_C if requested
            thresh = config.get("exposure_threshold_C")
            if thresh is not None and "specimen_interior" in probes:
                max_gap_min = max(req_period_s or 0., meta.get("sample_period_s", 40.)) * 1.5 / 60
                best, since, last_t = 0.0, None, None
                for r in rows_out:
                    v = r.get("specimen_interior_C")
                    t_m = r["t_min"]
                    if v is None or v < float(thresh) or (last_t is not None and t_m - last_t > max_gap_min):
                        since = None
                    if v is not None and v >= float(thresh):
                        since = t_m if since is None else since
                        best = max(best, t_m - since)
                    if v is not None:
                        last_t = t_m
                summary[f"interior_exposure_ge_{thresh}C_min"] = round(best, 2)
            return _ok(
                "G03",
                summary,
                duration_min=0.0,
                operator_min=0.0,
                warnings=trace_warnings,
                artifacts={"thermocouple_trace_rows": rows_out},
            )

        # Read thermal-stack transient trace from a preceding G06 DC step if stack node probes are requested
        last_stack = state.get("last_stack_transient")
        if last_stack and config.get("read_last_trace", True):
            if set(probes) - last_stack[1].keys():
                return _unsupported("G03", f"Stored probes: {sorted(last_stack[1])}. Set read_last_trace=false for a spot.")
            if config.get("attachment", last_stack[0]["attachment"]) != last_stack[0]["attachment"]:
                return _unsupported("G03", "Cannot change stored attachment")
            if {"duration_s", "sample_period_s", "exposure_threshold_C"} & config.keys():
                return _unsupported("G03", "Stored stack traces support native sampling only")
            return _stack_view(last_stack, probes, apply_cal)

        if any(k in config for k in ("sample_period_s", "duration_s", "exposure_threshold_C")):
            return _unsupported("G03", "Spot measurements have no sampling period, duration or exposure")
        # Spot temperature read on current specimen state (including discrete thermal-stack nodes!)
        t_surf = float(state.get("surface_C", amb_T))
        t_int = float(state.get("interior_C", amb_T))
        node_temps = state.get("node_temps_C") if isinstance(state.get("node_temps_C"), dict) else {}
        layer_nodes = [l.get("name") for l in state.get("layers", []) if l.get("kind", "solid") == "solid"]
        unknown = set(probes) - _THERMAL_PROBES.keys() - node_temps.keys() - set(layer_nodes)
        if unknown:
            return _unsupported("G03", f"Unknown G03 probes {sorted(unknown)}. "
                                f"Choose from {[*_THERMAL_PROBES, *layer_nodes, *node_temps]}")
        spot = {}
        for pname in probes:
            if pname in broken_probes:
                spot[pname] = {"temp_C": -9999.0, "valid_ok": 0}
                continue
            if pname == "specimen_surface":
                base = t_surf + world.hidden_cell_params["probe_bias_surface"] * shunt_mult * (amb_T - t_surf)
            elif pname == "specimen_interior":
                base = t_int + world.hidden_cell_params["probe_bias_interior"] * shunt_mult * (amb_T - t_int)
            elif pname == "chamber_air":
                location = target_id if oven else (raw_trace[0]["chamber_air_location"] if raw_trace else "bench")
                base = amb_T
                if location != "bench":
                    from .world import _oven_params

                    eq = world.equipment[location]
                    params = _oven_params(location, world.hidden_cell_params) | eq.hidden_machine_modifiers
                    base += (eq.extra["air"] - amb_T) * (1 - params["oven_gradient"])
            elif pname in node_temps:
                nt = float(node_temps[pname])
                base = nt + 0.03 * shunt_mult * (amb_T - nt)
            else:
                base = t_surf if pname == layer_nodes[0] else t_int
            off = float(bias_map.get(f"probe_offset_{pname}", bias_map.get("probe_offset_default", 0.0)))
            corr = float(apply_cal.get(pname, 0.0))
            indication = base + off + float(rng.normal(0, .08))
            valid = _tc_in_range(base) and _tc_in_range(indication)
            spot[pname] = {"temp_C": round(indication - corr, 3) if valid else None, "valid_ok": int(valid)}
            if pname == "chamber_air":
                spot[pname]["location"] = location
        spot_warnings = (
            ["No active thermal trace is attached to this specimen; returning current spot temperature."]
            if config.get("read_last_trace") is True
            else []
        )
        return _ok("G03", {"spot_readings": spot, "trace_available": False}, duration_min=1.5, operator_min=2.0, warnings=spot_warnings)

    # --- G04 / SH68: Ambient Temperature & Humidity ---
    if instrument_id in ("G04", "SH68"):
        t_off = float(bias_map.get("temp_offset_C", 0.0))
        rh_off = float(bias_map.get("rh_offset_pct", 0.0))
        t_meas = amb_T + t_off + float(rng.normal(0, 0.013))
        rh_meas = float(np.clip(amb_RH + rh_off + float(rng.normal(0, 0.027)), 0.0, 100.0))
        return _ok(
            instrument_id,
            {
                "ambient_temp_C": round(t_meas, 2),
                "ambient_rh_pct": round(rh_meas, 2),
                "location": str(config.get("location", "bench")),
            },
            duration_min=0.5,
            operator_min=0.5,
        )

    # --- G09_TMP: TMP117 Precision Contact Temperature ---
    if instrument_id == "G09_TMP":
        if target_id == "CAL_ICE":
            ref_T = config.get("bath_temp_C", 0.0)
            if config.keys() - {"bath_temp_C"} or type(ref_T) not in (int, float) or not 0 <= ref_T <= 100:
                return _unsupported("G09_TMP", "Reference bath takes only bath_temp_C in 0 to 100 C")
            _detach_tmp117(world)
            val = ref_T + _tmp117_error(bias_map, ref_T) + float(rng.normal(0, 0.008))
            return _ok("G09_TMP", {"reference_C": ref_T, "temperature_C": round(val, 3)}, duration_min=2.0, operator_min=2.0)
        if specimen is None:
            return _unsupported("G09_TMP", "TMP117 requires a specimen_id or 'CAL_ICE'")
        loc = str(config.get("location", "surface"))
        state = specimen.state
        layers = state.get("layers")
        heater = state.get("heater_R_ohm")
        try:
            names, package, links, half_bulk = stack_probe_nodes(state)
        except ValueError as exc:
            return _unsupported("G09_TMP", str(exc))
        surface = names[int(package)]
        locations = {name: name for name in names}
        locations.update(surface=surface, specimen_surface=surface)
        if heater and not layers:
            locations["heater"] = surface
        if loc not in locations:
            return _unsupported("G09_TMP", f"Unknown contact {loc!r}; choose from {list(locations)}")
        node = locations[loc]
        fallback = state.get("surface_C" if node == surface else "interior_C", amb_T)
        if node == "heater" and package:
            fallback = amb_T
        t_surf = float(state.get("node_temps_C", {}).get(node, fallback))
        side = config.get("contact_side", "node")
        try:
            weight = face_weight(side, names.index(node), package, links, half_bulk)
        except ValueError as exc:
            return _unsupported("G09_TMP", str(exc))
        if weight:
            boundary = state.get("node_temps_C", {}).get("heater", amb_T) if side == "heater_side" else amb_T
            t_surf += weight * (boundary - t_surf)
        if not rec.limits["min_C"] <= t_surf <= rec.limits["max_C"]:
            return _unsupported("G09_TMP", "Contact outside TMP117 temperature range")
        paste = config.get("thermal_paste", True)
        readings = {"location": loc, "thermal_paste": paste}
        warnings = []
        if layers or heater:
            mount = state.get("tmp117")
            fresh = (config.get("remount", False) or not mount
                     or mount["node"] != node or mount["thermal_paste"] != paste
                     or mount.get("contact_side", "node") != side)
            indicated = amb_T if fresh else mount["temp_C"]
            if not rec.limits["min_C"] <= indicated <= rec.limits["max_C"]:
                return _unsupported("G09_TMP", "Probe outside TMP117 temperature range")
            if fresh:
                _detach_tmp117(world)
                factor = 1. if getattr(world, "_hypothetical", False) else rng.uniform(.8, 1.2)
                mount = tmp117_mount(node, paste, f"TMP-{world._seq + 1}", amb_T, factor, side)
                state["tmp117"] = mount
                # Imported fixture hypotheses may not have run a pulse yet.
                state.setdefault("node_temps_C", {}).setdefault(surface, float(state.get("surface_C", amb_T)))
                warnings.append("New contact starts at ambient. Mount before excitation for a transient reading.")
            # The world charges measurement time after sampling. The RC solver
            # evolves the attached die continuously through that time and drives.
            readings.update(node=node, mount_id=mount["mount_id"], new_mount=fresh)
            if layers and node != "heater":
                readings["contact_side"] = side
                if side == "node":
                    warnings.append("Lumped layer temperature. Use contact_side for a boundary estimate.")
                else:
                    warnings.append("Face inferred from heat flux with one mass per layer. Check gradients "
                                    "and physical sensor access independently.")
        else:
            if "remount" in config:
                return _unsupported("G09_TMP", "Persistent mounting requires a thermal fixture")
            _detach_tmp117(world)
            indicated = t_surf + (.015 if paste else .06) * (amb_T - t_surf)
            warnings.append("Settled spot approximation on a specimen without a thermal fixture.")
        readings["temperature_C"] = round(indicated + _tmp117_error(bias_map, indicated) + float(rng.normal(0, .008)), 3)
        return _ok("G09_TMP", readings, duration_min=1.5, operator_min=2., warnings=warnings)

    # --- G09_HALL: TMAG5273 A2 3-Axis Hall Sensor ---
    if instrument_id == "G09_HALL":
        range_mT = float(config.get("range_mT", 133.0))
        if range_mT not in (133.0, 266.0):
            return _unsupported("G09_HALL", "TMAG5273 A2 supports range_mT of 133.0 or 266.0 only")
        scan_pts = config.get("scan_points_mm")
        if scan_pts is None:
            pos = config.get("position_mm", [0.0, 0.0, 4.0])
            scan_pts = [pos]
        if specimen is None:
            return _unsupported("G09_HALL", "TMAG5273 requires a target specimen_id")
        magnets = specimen.state.get("magnets")
        if "scan_points_mm" in config and "position_mm" in config:
            return _unsupported("G09_HALL", "Choose either a point or a scan")
        if not isinstance(scan_pts, list) or not scan_pts or any(
            not isinstance(pt, (list, tuple)) or len(pt) != 3
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt)
            for pt in scan_pts
        ):
            return _unsupported("G09_HALL", "Expected at least one finite [x, y, z] coordinate in mm")
        shapers = specimen.state.get("shapers", [])
        temp_C = float(specimen.state.get("surface_C", amb_T))
        z_err = float(bias_map.get("z_standoff_offset_mm", 0.0))
        if "standoff_specimen_id" in config:
            spacer = world.specimens[config["standoff_specimen_id"]]
            z_err += float(spacer.state["actual_dims_mm"][2])
        gain_err = 1.0 + float(bias_map.get("gain_error_frac", 0.0))
        b_off = float(bias_map.get("zero_offset_mT", 0.0))

        points_out = []
        any_sat = False
        for pt in scan_pts:
            actual_pt = (float(pt[0]), float(pt[1]), max(0.2, float(pt[2]) + z_err))
            field = simulate_magnet_field_3d(
                magnets=magnets, probe_point_mm=actual_pt, shapers=shapers, temp_C=temp_C
            ) if magnets else {"Bx_mT": .02, "By_mT": .01, "Bz_mT": -.04}
            vals = {}
            sat = False
            for axis in ("Bx_mT", "By_mT", "Bz_mT"):
                raw = field[axis] * gain_err + b_off + float(rng.normal(0, 0.089 if axis == "Bz_mT" else 0.147))
                if abs(raw) >= range_mT:
                    raw = math.copysign(range_mT, raw)
                    sat = True
                vals[axis] = round(raw, 3)
            any_sat = any_sat or sat
            vals["B_mag_mT"] = round(math.sqrt(vals["Bx_mT"] ** 2 + vals["By_mT"] ** 2 + vals["Bz_mT"] ** 2), 3)
            vals["position_mm"] = [round(float(c), 3) for c in pt]
            vals["saturated"] = sat
            points_out.append(vals)

        warnings = ["Hall sensor saturated on one or more axes; switch range_mT to 266.0 or increase standoff z."] if any_sat else []
        payload: dict[str, Any] = {"range_mT": range_mT, "saturated": any_sat, "points": points_out}
        if not magnets:
            payload["note"] = "No permanent magnet sources on specimen; earth/stray background only."
        if len(points_out) == 1:
            payload.update({k: points_out[0][k] for k in ("Bx_mT", "By_mT", "Bz_mT", "B_mag_mT")})
        return _ok(
            "G09_HALL",
            payload,
            duration_min=1.0 + 0.25 * len(points_out),
            operator_min=2.0 + 0.2 * len(points_out),
            warnings=warnings,
        )

    # --- G02: Analog Discovery 3 + 410-378 Impedance Analyzer ---
    if instrument_id == "G02":
        osl = bool(config.get("osl_compensated", False))
        freqs = config.get("frequencies_Hz", [1000., 10_000., 100_000.])
        if not isinstance(freqs, list) or not freqs or any(
            type(f) not in (float, int) or not rec.limits["min_freq_Hz"] <= f <= rec.limits["max_freq_Hz"]
            for f in freqs
        ):
            return _unsupported("G02", "AD3 needs a nonempty list of frequencies from 1 Hz to 9 MHz")

        def indicated(f, mag, phase):
            # Derive every series equivalent from the same reported complex reading.
            # A bridge scale error also affects reference sweeps. The separate
            # section DC measurement does not use the AC bridge.
            mag *= 1.0 + float(bias_map.get("impedance_gain_error", 0.0))
            mag, phase = round(mag, 4), round(phase, 3)
            re = mag * math.cos(math.radians(phase))
            im = mag * math.sin(math.radians(phase))
            loss = re / abs(im) if im and re > 0 else None
            return {
                "freq_Hz": f, "Z_mag_ohm": mag, "phase_deg": phase,
                "L_uH": round(im * 1e6 / (2 * math.pi * f), 4),
                "R_ohm": round(re, 4),
                "Q_factor": round(abs(im) / re, 2) if re > 0 and abs(phase) != 90 else None,
                "tan_delta": round(loss, 5) if loss is not None and abs(phase) != 90 else None,
                "loss_resolved": loss is not None and loss >= math.tan(math.radians(rec.limits["phase_floor_deg"])),
            }

        def sweep_values(rows):
            # A scalar is unambiguous only for a single requested frequency.
            return {"sweep": rows, **(rows[0] if len(rows) == 1 else {})}

        lead_L_uH = 0.0 if osl else float(bias_map.get("fixture_lead_L_uH", 0.85))
        lead_R_ohm = 0.0 if osl else float(bias_map.get("fixture_lead_R_ohm", 0.12))
        phase_off_deg = float(bias_map.get("phase_offset_deg", 0.0)) * (0.2 if osl else 1.0)

        # Calibration reference sweeps (G05 / G07)
        if target_id in ("G05", "G07"):
            comp = str(config.get("component", "L_100uH" if target_id == "G05" else "R_1k"))
            references = ("R_1k", "C_1nF", "L_100uH") if target_id == "G05" else ("R_1k", "R_10k")
            if comp not in references or config.keys() - {"frequencies_Hz", "osl_compensated", "component"}:
                return _unsupported("G02", f"Choose {references} and only sweep settings on {target_id}")
            rows = []
            for f in freqs:
                omega = 2.0 * math.pi * f
                if comp == "R_1k":
                    z_true = complex(1000.0 + lead_R_ohm, omega * lead_L_uH * 1e-6)
                elif comp == "R_10k":
                    z_true = complex(10000.0 + lead_R_ohm, omega * lead_L_uH * 1e-6)
                elif comp == "C_1nF":
                    z_true = complex(lead_R_ohm, -1.0 / (omega * 1e-9) + omega * lead_L_uH * 1e-6)
                elif comp == "L_100uH":
                    z_true = complex(0.4 + lead_R_ohm, omega * (100.0 + lead_L_uH) * 1e-6)
                else:
                    return _unsupported("G02", f"Unknown calibration component {comp!r} on {target_id}")
                mag = abs(z_true) * (1.0 + float(rng.normal(0, 0.002)))
                ph = math.degrees(math.atan2(z_true.imag, z_true.real)) + phase_off_deg + float(rng.normal(0, 0.15))
                rows.append(indicated(f, mag, ph))
            return _ok(
                "G02",
                {"target": target_id, "component": comp, "osl_compensated": osl, **sweep_values(rows)},
                duration_min=3.0,
                operator_min=4.0,
            )

        if specimen is None:
            return _unsupported("G02", f"AD3 requires a specimen_id or calibration target G05/G07; got {target_id!r}")

        mode = str(config.get("mode", "primary"))
        segmented = mode in ("segmented_resistance", "section_dc_r")
        if segmented and config.keys() - {"mode", "cold_calibrated"}:
            return _unsupported("G02", "Segmented DC resistance accepts only cold_calibrated")
        if not segmented and {"component", "cold_calibrated"} & config.keys():
            return _unsupported("G02", "Component and cold calibration options require a reference or segmented DC mode")
        if "turns_primary" not in specimen.state:
            return _unsupported("G02", f"Specimen {target_id} has no electrical winding/inductor for AD3 impedance sweep")

        core_mat = specimen.state.get("core_material", "air")
        core_props = (
            MATERIAL_CATALOG[core_mat].properties
            if core_mat in MATERIAL_CATALOG
            else {"mu_i": 1.0, "A_e_mm2": 31.0, "l_e_mm": 54.0, "H_sat_A_m": 1e9, "Tc_C": 1e6}
        )
        # A changed incremental curve follows the core lot across rewinds.
        # Hypothetical worlds carry the investigator's own lot assumptions.
        lot = world.material_lots.get(specimen.state.get("core_lot_id"))
        if lot and lot.hidden_modifiers:
            core_props = {**core_props, **{
                k: lot.hidden_modifiers[k] for k in ("H_sat_A_m", "rolloff_exp") if k in lot.hidden_modifiers
            }}
        wire_props = MATERIAL_CATALOG[specimen.state.get("wire_material", "Cu_24AWG")].properties
        dc_bias_A = float(config.get("dc_bias_A", 0.0))
        if not math.isfinite(dc_bias_A) or abs(dc_bias_A) > EQUIPMENT_CATALOG["G06"].limits["max_A"]:
            return _unsupported("G02", "DC bias exceeds modeled G06 current range")
        fixture_limit = eq_state.extra.get("bias_fixture_max_A") if eq_state else None
        if fixture_limit is not None and abs(dc_bias_A) > fixture_limit:
            return _unsupported("G02", f"Installed bias fixture limited to {fixture_limit:g} A")
        try:
            sim = simulate_wound_inductor(
                core_props=core_props,
                wire_props=wire_props,
                turns_primary=int(specimen.state["turns_primary"]),
                turns_secondary=int(specimen.state.get("turns_secondary", 0)),
                coupling_k=float(specimen.state.get("coupling_k", 0.95)),
                air_gap_mm=float(specimen.state.get("air_gap_mm", 0.0)),
                temp_C=float(specimen.state.get("surface_C", amb_T)),
                dc_bias_A=dc_bias_A,
                frequencies_Hz=freqs,
                mode="primary" if segmented else mode,
                section_defects=specimen.state.get("section_defects"),
                lot_mu_factor=float(specimen.state.get("lot_mu_factor", 1.0)),
                solder_contact_ohm=float(specimen.state.get("solder_contact_ohm", 0.015)),
            )
        except ValueError as exc:
            return _unsupported("G02", str(exc))

        if segmented:
            cold_cal = config.get("cold_calibrated", False)
            sigma = .0005 if cold_cal else .005
            sections = {k: round(v * (1 + float(rng.normal(0, sigma))), 5) for k, v in sim["section_R_ohm"].items()}
            return _ok(
                "G02",
                {"mode": "segmented_resistance", "cold_calibrated": cold_cal, "section_R_ohm": sections},
                duration_min=3., operator_min=4.,
            )

        noisy_sweep = []
        for row in sim["sweep"]:
            omega = 2.0 * math.pi * row["freq_Hz"]
            l_uH = (row["L_uH"] + lead_L_uH) * (1.0 + float(rng.normal(0, 0.004)))
            r_ohm = max(0.001, row["R_ohm"] + lead_R_ohm + float(rng.normal(0, 0.005)))
            x_ohm = omega * l_uH * 1e-6
            z_mag = math.hypot(r_ohm, x_ohm)
            ph = math.degrees(math.atan2(x_ohm, r_ohm)) + phase_off_deg + float(rng.normal(0, 0.15))
            noisy_sweep.append(indicated(row["freq_Hz"], z_mag, ph))
        warnings = [] if osl else ["OSL fixture compensation disabled; fixture lead inductance/resistance included."]
        if any(not row["loss_resolved"] for row in noisy_sweep):
            warnings.append("Phase uncertainty prevents resolving loss in the flagged sweep points.")
        if dc_bias_A:
            warnings.append("Ideal instantaneous bias on primary only. This small-signal sweep excludes sustained DC heating.")
        return _ok(
            "G02",
            {
                "mode": mode,
                "osl_compensated": osl,
                "dc_bias_A": dc_bias_A,
                "L_10kHz_uH": next((r["L_uH"] for r in noisy_sweep if r["freq_Hz"] == 10000.0), None),
                **sweep_values(noisy_sweep),
            },
            duration_min=4.0 + 0.5 * len(freqs),
            operator_min=5.0,
            warnings=warnings,
            artifacts={"impedance_sweep_rows": noisy_sweep},
        )

    # --- G06: Korad KD3005P DC Power Supply ---
    if instrument_id == "G06":
        if specimen is None:
            return _unsupported("G06", "Korad KD3005P requires a target specimen_id with electrical load")
        load, r_load = _dc_load(specimen.state, config)
        if r_load <= 0.:
            return _unsupported("G06", "Select an installed load ('heater' or 'winding')")
        if config.get("fan_on") and not specimen.state.get("layers"):
            return _unsupported("G06", "Forced cooling requires a thermal stack")
        v_set = float(config.get("voltage_V", 6.0))
        i_lim = float(config.get("current_limit_A", 2.0))
        if not (0.0 <= v_set <= 30.0) or not (0.0 < i_lim <= 5.0):
            return _unsupported("G06", "Korad KD3005P limits: 0-30 V, 0-5 A")
        lead_R = _LEAD_RESISTANCE_OHM
        v_err = float(bias_map.get("voltage_offset_V", 0.0))
        v_actual = max(0.0, v_set * (1.0 + float(bias_map.get("voltage_gain_frac", 0.0))) + v_err)
        i_req = v_actual / (r_load + lead_R)
        if i_req > i_lim:
            cc_cv = "CC"
            i_actual = i_lim
            v_term = i_actual * (r_load + lead_R)
        else:
            cc_cv = "CV"
            i_actual = i_req
            v_term = v_actual
        p_load = (i_actual**2) * r_load
        dur_s = float(config.get("duration_s", 10.0))
        try:
            sim = step_stack(specimen.state, amb_T, p_load, dur_s, max(1., dur_s / 30.),
                             config.get("fan_on", False), load=load)
        except ValueError as exc:
            return _unsupported("G06", str(exc))
        apply_stack_temperatures(specimen.state, sim)
        tripped = sim["thermal_cutoff_G14_tripped"]
        if tripped:
            i_actual, p_load, v_term = 0., 0., v_actual
        specimen.state.update(last_excitation_V=v_term, last_excitation_A=i_actual,
                              last_excitation_W=p_load, last_excitation_load=load)
        # Expose an estimate from panel indications and the assumed lead resistance.
        # Reporting I_true**2 * R_hidden directly would reveal the winding resistance.
        v_display = round(v_term + float(rng.normal(0, .015)), 2)
        i_display = round(i_actual + float(rng.normal(0, .005)), 3)
        estimated = 0. if tripped else round(max(0., i_display * (v_display - i_display * lead_R)), 4)
        probes = []
        if (specimen.state.get("layers")
                and world.equipment["G03"].status not in ("offline", "broken", "unavailable")):
            probes = sim["node_names"][:EQUIPMENT_CATALOG["G03"].limits["num_probes"]]
            _record_stack(world, specimen, sim, estimated, probes, load=load)
        return _ok(
            "G06",
            {
                "load": load, "set_voltage_V": v_set, "current_limit_A": i_lim,
                "display_voltage_V": v_display, "display_current_A": i_display,
                "delivered_power_W_est": estimated, "mode": cc_cv,
                "thermal_cutoff_G14_tripped": tripped, "recorded_probes": probes,
            },
            duration_min=dur_s / 60., operator_min=2.,
            concurrent_assets=("G03",) if probes else (),
            warnings=["Constant resistance at start temperature assumed for this pulse."] if load == "winding" else [],
        )

    # --- G08: TI FDC1004QEVM Capacitance Sensor ---
    if instrument_id == "G08":
        capdac = float(config.get("capdac_pF", 0.0))
        top = rec.limits["max_total_pF"]
        if not (0.0 <= capdac <= rec.limits["max_capdac_pF"]):
            return _unsupported("G08", "FDC1004 CAPDAC must be in [0, 96.9] pF")
        gain = 1.0 + float(bias_map.get("gain_error_frac", 0.0))
        shield = bool(config.get("shield_enabled", True))
        stray = (0.8 if shield else 9.5) + float(bias_map.get("stray_pF", 0.0)) + 0.04 * (amb_RH - 40.0)

        if target_id == "G08_REFS":
            if "electrode_area_mm2" in config:
                return _unsupported("G08", "Reference capacitors have no adjustable electrode area")
            ref_val = float(config.get("reference_pF", 10.0))
            if ref_val not in (1.0, 10.0, 15.0, 22.0, 100.0):
                return _unsupported("G08", "G08_REFS contains C0G values 1, 10, 15, 22, 100 pF only")
            c_tot = (ref_val + stray) * gain + float(rng.normal(0, 0.0005))
            sat = abs(c_tot - capdac) > 15.0 or c_tot > top
            c_out = min(top, capdac + math.copysign(15.0, c_tot - capdac)) if sat else c_tot
            return _ok(
                "G08",
                {"reference_pF": ref_val, "capdac_pF": capdac, "shield_enabled": shield, "capacitance_pF": round(c_out, 4), "saturated": sat},
                duration_min=2.0,
                operator_min=3.0,
            )

        if specimen is None:
            return _unsupported("G08", "FDC1004 requires a specimen_id or 'G08_REFS'")
        if "reference_pF" in config:
            return _unsupported("G08", "reference_pF requires G08_REFS")
        cap_layers = specimen.state.get("capacitive_layers") or specimen.state.get("layers")
        if any(layer.get("specimen_id") and float(layer.get("eps_r", 0)) <= 0 for layer in cap_layers or []):
            return _unsupported("G08", "Linked components require known insulating dielectric properties")
        if not cap_layers and specimen.kind == "polymer_part":
            # Measure dielectric capacitance of a flat polymer specimen placed between parallel electrodes
            mat = MATERIAL_CATALOG.get(specimen.material_id)
            if not mat or "eps_r" not in mat.properties:
                return _unsupported("G08", "No insulating dielectric model for this material")
            eps_r = float(mat.properties["eps_r"])
            cap_layers = [
                {
                    "thickness_mm": float(specimen.state["actual_dims_mm"][2]),
                    "eps_r": eps_r,
                    "hygroscopic": specimen.material_id == "PA6-CF20",
                    "void_fraction": float(specimen.state.get("void_fraction") or 0.0),
                    "debond_gap_um": float(specimen.state.get("debond_gap_um", 0.0)),
                }
            ]
        if not cap_layers:
            return _unsupported("G08", f"Specimen {target_id} has no dielectric stack/electrodes for FDC1004")

        # Keep only dielectric/interface layers when measuring across metal electrodes
        diel_layers = [l for l in cap_layers if l.get("kind") != "metal_electrode" and float(l.get("eps_r", 0.0)) > 0]
        if not diel_layers:
            # Extract interface layers from a thermal stack
            diel_layers = [
                {
                    "thickness_mm": float(l.get("thickness_mm", 0.1)),
                    "eps_r": float(l.get("eps_r", 3.4)),
                    "debond_gap_um": float(l.get("debond_gap_um", 0.0)),
                    "void_fraction": float(l.get("void_fraction") or 0.0),
                    "compliance_mm_per_100N": float(l.get("compliance_mm_per_100N", 0.0)),
                    **({"cure_fraction": l["cure_fraction"]} if "cure_fraction" in l else {}),
                }
                for l in cap_layers
                if l.get("kind") == "interface"
            ]
        if not diel_layers:
            return _unsupported("G08", f"No dielectric interface layers found on {target_id} for FDC1004")

        nominal_area = float(cap_layers[0].get("nominal_area_mm2", cap_layers[0].get(
            "area_mm2", specimen.geometry["length_mm"] * specimen.geometry["width_mm"]
        )))
        default_area = float(specimen.state.get("electrode_area_mm2", min(400., nominal_area)))
        elec_area = float(config.get("electrode_area_mm2", default_area))
        if not 0. < elec_area <= nominal_area:
            return _unsupported("G08", "Choose positive electrode area within the nominal overlap")
        overlap = float(cap_layers[0].get("area_mm2", nominal_area))
        if specimen.kind == "polymer_part":
            overlap = math.prod(specimen.state["actual_dims_mm"][:2])
        try:
            sim = simulate_capacitance_stack(
                electrode_area_mm2=min(elec_area, overlap),
                layers=diel_layers,
                moisture_wt_pct=float(specimen.state.get("moisture_wt_pct", 0.0)),
                clamp_force_N=float(specimen.state.get("clamp_force_N", 0.0)),
            )
        except ValueError as exc:
            return _unsupported("G08", str(exc))
        c_tot = (sim["capacitance_total_pF"] + stray) * gain + float(rng.normal(0, 0.0005))
        sat = abs(c_tot - capdac) > 15.0 or c_tot > top
        c_out = min(top, capdac + math.copysign(15.0, c_tot - capdac)) if sat else c_tot
        warnings = []
        if sat:
            warnings.append("FDC1004 saturated (|C - CAPDAC| > 15 pF); adjust capdac_pF or electrode_area_mm2.")
        if not shield:
            warnings.append("Active shield disabled; large stray capacitance present.")
        return _ok(
            "G08",
            {
                "capacitance_pF": round(c_out, 4),
                "capdac_pF": capdac,
                "shield_enabled": shield,
                "electrode_area_mm2": elec_area,
                "saturated": sat,
            },
            duration_min=2.5,
            operator_min=3.0,
            warnings=warnings,
        )

    # --- G10 (FX292X 445 N) & G13 (100 g / 0.981 N load cell) ---
    if instrument_id in ("G10", "G13"):
        if specimen is None:
            return _unsupported(instrument_id, f"{instrument_id} requires a target specimen_id")
        if "clamp_force_N" not in specimen.state and "applied_force_N" not in config:
            return _unsupported(instrument_id, f"Specimen {target_id} has no mounted force/clamp load path")
        f_true = float(config.get("applied_force_N", specimen.state.get("clamp_force_N", 0.0)))
        tare = bool(config.get("tare_zero", True))
        if instrument_id == "G10":
            off = (0.0 if tare else float(bias_map.get("zero_offset_N", 3.2))) + float(bias_map.get("fs_bias_N", 0.0))
            noise = float(rng.normal(0, 1.2))
            f_raw = max(0.0, f_true + off + noise)
            sat = f_raw >= 444.8
            return _ok(
                "G10",
                {"force_N": round(min(444.8, f_raw), 2), "saturated": sat, "tare_zero": tare},
                duration_min=1.0,
                operator_min=1.5,
                warnings=["Low-force signal below +/-4.45 N FX292X error band; consider G13 for <1 N loads."] if f_true < 10.0 else [],
            )
        else:
            off = (0.0 if tare else float(bias_map.get("zero_offset_N", 0.015))) + float(bias_map.get("gain_err_N", 0.0))
            noise = float(rng.normal(0, 0.0005))
            f_raw = max(0.0, f_true + off + noise)
            sat = f_raw >= 0.981
            return _ok(
                "G13",
                {
                    "force_N": round(min(0.981, f_raw), 4),
                    "mass_equiv_g": round(min(0.981, f_raw) / 0.00980665, 2),
                    "saturated": sat,
                    "tare_zero": tare,
                },
                duration_min=1.0,
                operator_min=1.5,
                warnings=["Above the 100 g cell's 0.981 N rated load; use G10 FX292X for clamping loads."] if sat else [],
            )

    # --- B01 / SH17: Analytical Balance (mass & Archimedes density) ---
    if instrument_id in ("B01", "SH17"):
        if specimen is None:
            return _unsupported(instrument_id, f"{instrument_id} requires a target specimen_id")
        if specimen.material_id == "NdFeB_SPS_Powder" and not specimen.manufactured:
            return _unsupported(instrument_id, "Specify finished compact dimensions and sinter first. Loose powder mass is unmodeled.")
        mass_g = float(specimen.state.get("mass_g", 0.0))
        if type(config.get("archimedes_mode", False)) is not bool:
            return _unsupported(instrument_id, "Expected Boolean archimedes_mode")
        if config.get("archimedes_mode") and (specimen.state.get("component_ids") or "turns_primary" in specimen.state):
            return _unsupported(instrument_id, "A mixed assembly has no single material porosity reference")
        if mass_g <= 0.0:
            return _unsupported(instrument_id, f"Specimen {target_id} has no physical mass recorded")
        if mass_g > 120.0 and instrument_id == "B01":
            return _unsupported("B01", "Specimen exceeds Sartorius BCE124-1S 120 g capacity")
        off = float(bias_map.get("mass_offset_g", 0.0))
        meas_g = max(0.0, mass_g + off + float(rng.normal(0, 0.0001)))
        res: dict[str, Any] = {"mass_g": round(meas_g, 4)}
        if "turns_primary" in specimen.state:
            res["mass_basis"] = "Nominal core and retained copper only. Excludes leads, solder, enamel and fixture."
        if bool(config.get("archimedes_mode", False)):
            rho_solid = float(specimen.state.get("rho_solid_kg_m3", 1180.0))
            void_f = float(specimen.state.get("void_fraction") or 0.0)
            # Closed-pore idealization. Infer apparent porosity against public nominal density.
            props = MATERIAL_CATALOG[specimen.material_id].properties
            reference = float(props.get("rho_full_kg_m3", props.get("rho_kg_m3", 1180.0)))
            res["reference_density_kg_m3"] = reference
            rho_app = rho_solid * (1.0 - void_f) + float(rng.normal(0, 2.5))
            res["bulk_density_kg_m3"] = round(rho_app, 2)
            res["apparent_void_fraction"] = round(max(0.0, 1.0 - rho_app / max(1.0, reference)), 5)
            res["blind_spot_warning"] = "Bulk density cannot separate dispersed porosity from continuous interlayer debonding."
        return _ok(
            instrument_id,
            res,
            duration_min=3.0 if config.get("archimedes_mode") else 1.0,
            operator_min=3.0 if config.get("archimedes_mode") else 1.5,
        )

    # --- F01: Shars Micrometer (0-25.4 mm, anvil compression on soft layers) ---
    if instrument_id == "F01":
        if target_id == "X18":
            blade_mm = float(config.get("blade_mm", 0.20))
            limits = EQUIPMENT_CATALOG["X18"].limits
            if not limits["min_mm"] <= blade_mm <= limits["max_mm"]:
                return _unsupported("F01", "Blade outside nominal X18 range")
            off = float(bias_map.get("zero_offset_mm", 0.0))
            return _ok(
                "F01",
                {"reference_mm": blade_mm, "thickness_mm": _graduation(blade_mm + off + float(rng.normal(0, 0.0013)))},
                duration_min=1.0,
                operator_min=1.5,
            )
        if specimen is None:
            return _unsupported("F01", "Micrometer F01 requires a specimen_id or 'X18'")
        thick_mm = float(specimen.state.get("actual_dims_mm", [0, 0, specimen.geometry["thickness_mm"]])[2])
        if thick_mm > 25.4:
            return _unsupported("F01", "Specimen exceeds 0-1 in (25.4 mm) micrometer span; use F02 caliper")
        # Ratchet stop applies ~5 N spindle force, compressing soft silicone/TIM layers
        spindle_N = 5.0 if bool(config.get("ratchet_stop", True)) else 12.0
        comp = float(specimen.state.get("compliance_mm_per_100N", 0.0)) * (spindle_N / 100.0)
        off = float(bias_map.get("zero_offset_mm", 0.0))
        meas = max(0.001, thick_mm - comp + off + float(rng.normal(0, 0.0013)))
        warnings = ["Compliant pad/elastomer compressed under micrometer anvil load."] if comp > 0.005 else []
        return _ok(
            "F01",
            {"thickness_mm": _graduation(meas), "spindle_force_N": spindle_N},
            duration_min=1.0,
            operator_min=1.5,
            warnings=warnings,
        )

    # --- F02: iGAGING Caliper (0-150 mm) ---
    if instrument_id == "F02":
        if specimen is None:
            return _unsupported("F02", "Caliper F02 requires a specimen_id")
        dims = specimen.state.get(
            "actual_dims_mm",
            [specimen.geometry["length_mm"], specimen.geometry["width_mm"], specimen.geometry["height_mm"]],
        )
        if max(dims) > 150.0:
            warnings = ["One dimension exceeds 150 mm caliper range; reported clamped at 150.0 mm."]
        else:
            warnings = []
        off = float(bias_map.get("zero_offset_mm", 0.0))
        meas_dims = [round(min(150.0, max(0.0, float(d) + off + float(rng.normal(0, 0.005)))), 2) for d in dims]
        dimensions = dict(zip(("length_mm", "width_mm", "height_mm"), meas_dims))
        clipped = [k for k, v in dimensions.items() if v in (0., 150.)]
        if clipped:
            dimensions["clipped_fields"] = clipped
        if specimen.state.get("component_ids"):
            warnings.append("Assembly warp is unmodeled.")
        else:
            warp = max(0.0, float(specimen.state.get("warp_deflection_mm") or 0.0) + off + float(rng.normal(0, 0.02)))
            dimensions["measured_warp_mm"] = round(warp, 2)
        return _ok(
            "F02",
            dimensions,
            duration_min=1.5,
            operator_min=2.0,
            warnings=warnings,
        )

    # --- X03: Digital Dial Indicator (flatness, warp, deflection under load) ---
    if instrument_id == "X03":
        if specimen is None:
            return _unsupported("X03", "Dial indicator X03 requires a specimen_id")
        if specimen.state.get("component_ids"):
            return _unsupported("X03", "Assembly bending and warp are unmodeled")
        warp = float(specimen.state.get("warp_deflection_mm") or 0.0)
        load_N = float(config.get("applied_load_N", 0.0))
        stiff_N_mm = float(specimen.state.get("bending_stiffness_N_mm", 250.0))
        # Internal delamination reduces bending stiffness noticeably under load!
        debond = float(specimen.state.get("interface_debond_fraction", 0.0))
        if float(specimen.state.get("debond_gap_um", 0.0)) > 10.0:
            debond = max(debond, 0.55)
        eff_stiff = stiff_N_mm * max(0.25, 1.0 - 0.60 * debond)
        defl = (load_N / max(1.0, eff_stiff)) if load_N > 0 else 0.0
        off = float(bias_map.get("zero_offset_mm", 0.0))
        return _ok(
            "X03",
            {
                "warp_deflection_mm": round(max(0.0, warp + off + float(rng.normal(0, 0.005))), 2),
                "applied_load_N": load_N,
                "deflection_under_load_mm": round(max(0.0, defl + float(rng.normal(0, 0.005))), 2),
            },
            duration_min=2.5,
            operator_min=3.0,
        )

    # --- F03: Plugable 250x USB Microscope (+ X19 stage scale) ---
    if instrument_id == "F03":
        if target_id == "X19":
            scale_err = float(bias_map.get("pixel_scale_error_frac", 0.11))
            division = EQUIPMENT_CATALOG["X19"].limits["division_mm"] * 1000.
            span = division * 10
            measured = round(span * (1. + scale_err) + float(rng.normal(0, .8)), 2)
            return _ok(
                "F03",
                {
                    "target": "X19",
                    "true_division_um": division,
                    "span_divisions": 10,
                    "nominal_span_um": span,
                    "uncalibrated_measured_um": measured,
                    "calibration_factor": round(span / measured, 5),
                },
                duration_min=3.0,
                operator_min=4.0,
            )
        if specimen is None:
            return _unsupported("F03", "Microscope F03 requires a specimen_id or 'X19'")
        if specimen.state.get("component_ids"):
            return _unsupported("F03", "Assembly surface microscopy is unmodeled")
        width = specimen.state.get("line_width_mm")
        if width is None:
            # A counterfactual clone retains the print record but omits hidden nozzle wear.
            printed = next((h for h in reversed(specimen.history) if h["operation"] == "print_fdm"), None)
            if printed is None:
                return _unsupported("F03", "The F03 surface model requires a deposited print bead")
            width = printed["recipe"].get("line_width_mm", 0.65)
        cal = bool(config.get("scale_calibrated", False))
        scale_mult = 1.0 if cal else (1.0 + float(bias_map.get("pixel_scale_error_frac", 0.11)))
        bead_true_um = float(width) * 1000.0
        surf_void = float(specimen.state.get("steam_void_fraction") or 0.0) * 100.0
        edge_delam = bool(float(specimen.state.get("interface_debond_fraction", 0.0)) > 0.35 or specimen.state.get("edge_delamination", False))
        residue = bool(specimen.state.get("surface_residue", False))
        return _ok(
            "F03",
            {
                "scale_calibrated": cal,
                "measured_bead_width_um": round(bead_true_um * scale_mult + float(rng.normal(0, 4.0)), 1),
                "surface_void_pits_pct": round(max(0.0, surf_void + float(rng.normal(0, 0.2))), 2),
                "edge_delamination_visible": edge_delam,
                "surface_residue_detected": residue,
                "buried_internal_voids_observable": False,
            },
            duration_min=4.0,
            operator_min=5.0,
            warnings=[] if cal else ["Pixel scale uncalibrated against X19 stage micrometer; dimensional features biased."],
        )

    # --- G15: TOPDON TC001 LWIR Thermal Camera (emissivity & door opacity!) ---
    if instrument_id == "G15":
        if specimen is None:
            return _unsupported("G15", "Thermal camera G15 requires a specimen_id")
        door_open = bool(config.get("door_open", True))
        eps_assumed = float(config.get("assumed_emissivity", 0.95))
        if not (0.05 <= eps_assumed <= 1.0):
            return _unsupported("G15", "assumed_emissivity must be in [0.05, 1.0]")
        in_enclosed = specimen.location in ("printer_bed", "oven")
        if in_enclosed and not door_open:
            # Polycarbonate/glass door is OPAQUE to 8-14 um LWIR! Camera sees door surface temperature!
            door_T = amb_T + 0.18 * (float(specimen.state.get("surface_C", amb_T)) - amb_T) + float(rng.normal(0, 0.4))
            return _ok(
                "G15",
                {
                    "view_blocked_by_door": True,
                    "apparent_surface_mean_C": round(door_T, 2),
                    "apparent_surface_peak_C": round(door_T + 0.8, 2),
                    "assumed_emissivity": eps_assumed,
                },
                duration_min=1.5,
                operator_min=2.0,
                warnings=["Enclosure door is closed; LWIR (8-14 um) is opaque through glass/polycarbonate and reads door temperature."],
            )
        t_true = float(specimen.state.get("surface_C", amb_T))
        eps_true = float(specimen.state.get("surface_emissivity", 0.94))
        # Physical radiometric inversion:
        # Detector receives L = eps_true * T_true^4 + (1 - eps_true) * T_refl_true^4.
        # Camera inverts assuming T_refl_assumed = amb_T (room default) unless separately calibrated:
        # T_app^4 = (L - (1 - eps_assumed) * T_refl_assumed^4) / eps_assumed.
        t_true_K = t_true + 273.15
        t_refl_assumed_K = amb_T + 273.15
        # Inside an open heated oven, chamber walls reflect warmer background than room ambient
        wall_T = float(world.equipment["OV01"].extra.get("air", amb_T)) if specimen.location == "oven" else amb_T
        t_refl_true_K = (0.35 * wall_T + 0.65 * amb_T) + 273.15
        l_meas = eps_true * (t_true_K**4) + (1.0 - eps_true) * (t_refl_true_K**4)
        rad = (l_meas - (1.0 - eps_assumed) * (t_refl_assumed_K**4)) / eps_assumed
        t_app_C = (max(1.0, rad) ** 0.25) - 273.15
        off = float(bias_map.get("lwir_offset_C", 0.0))
        t_meas = t_app_C + off * max(1.0, t_app_C / 100.0) + float(rng.normal(0, 0.04))
        grad = float(specimen.state.get("surface_gradient_C", 1.2))
        warnings = []
        if abs(eps_true - eps_assumed) > 0.25:
            warnings.append("Large emissivity mismatch possible if viewing bare metal with default polymer emissivity.")
        return _ok(
            "G15",
            {
                "view_blocked_by_door": False,
                "assumed_emissivity": eps_assumed,
                "apparent_surface_mean_C": round(t_meas, 2),
                "apparent_surface_peak_C": round(t_meas + 0.5 * grad, 2),
                "apparent_gradient_C": round(grad, 2),
                "buried_interior_observable": False,
            },
            duration_min=2.0,
            operator_min=2.5,
            warnings=warnings,
        )

    # --- X05: Klein MM325 Handheld Multimeter ---
    if instrument_id == "X05":
        mode = str(config.get("mode", "dc_resistance"))
        if target_id == "G07":
            ref_r = float(config.get("reference_ohm", 1000.0))
            if mode != "dc_resistance" or "load" in config or ref_r not in (1000., 10000.):
                return _unsupported("X05", "G07 supports DC resistance of 1 kOhm or 10 kOhm")
            return _ok(
                "X05",
                {"mode": "dc_resistance", "reference_ohm": ref_r, "dc_resistance_ohm": _ohms((ref_r + 0.25) * (1.0 + float(bias_map.get("gain_error_frac", 0.0))) + float(rng.normal(0, 0.5)))},
                duration_min=1.0,
                operator_min=1.5,
            )
        if specimen is None:
            return _unsupported("X05", "Multimeter X05 requires a specimen_id or 'G07'")
        load, r_val = _dc_load(specimen.state, config)
        if "reference_ohm" in config or r_val <= 0:
            return _unsupported("X05", "Select an installed load ('heater' or 'winding') without reference_ohm")
        lead_r = 0.28 + float(bias_map.get("lead_ohm", 0.0))
        if mode == "dc_resistance":
            return _ok(
                "X05",
                {"mode": mode, "load": load, "dc_resistance_ohm": _ohms(r_val * (1.0 + float(bias_map.get("gain_error_frac", 0.0))) + lead_r + float(rng.normal(0, 0.05))), "continuity_ok": True},
                duration_min=1.0,
                operator_min=1.5,
            )
        if mode == "dc_voltage":
            # G06 is a finite pulse. There is no energized supply after it completes.
            return _ok(
                "X05",
                {"mode": mode, "load": load, "dc_voltage_V": round(float(rng.normal(0, 0.02)), 3)},
                duration_min=1.0,
                operator_min=1.5,
            )
        return _unsupported("X05", f"Unsupported X05 mode {mode!r}")

    # --- External assay proxies. No specimen truth is a measurement. ---
    if instrument_id == "H01_CORNELL_MPMS3":
        if not world.allow_external_labs:
            return _unsupported("H01_CORNELL_MPMS3", "External labs are not authorized in this scenario budget/scope.")
        if specimen is None or not all(k in specimen.state for k in ("Br_T", "Hci_kOe")):
            return _unsupported("H01_CORNELL_MPMS3", "MPMS-3 requires a magnetic specimen")
        if any(x > limit for x, limit in zip(specimen.state["actual_dims_mm"], rec.limits["max_sample_mm"])):
            return _unsupported(instrument_id, "Model requires a separate sample within the 4 mm envelope")
        # NdFeB reaches about 1.05 emu per mm3 at 7 T.
        moment = 1.05 * math.prod(specimen.state["actual_dims_mm"])
        if moment > rec.limits["max_moment_emu"]:
            return _unsupported(instrument_id, f"Sample is too strong, about {moment:.0f} emu against a limit of {rec.limits['max_moment_emu']:g} emu. Cut it to a 2 mm cube or smaller")
        br = float(specimen.state["Br_T"])
        hci = float(specimen.state["Hci_kOe"])
        return _ok(
            "H01_CORNELL_MPMS3",
            {"Br_T": round(br * (1.0 + float(bias_map.get("moment_gain_frac", 0.0))) + float(rng.normal(0, 0.008)), 4), "Hci_kOe": round(hci + float(rng.normal(0, 0.1)), 3), "lead_time_days": 14.0},
            duration_min=14.0 * 24.0 * 60.0,
            operator_min=60.0,
        )

    if instrument_id == "H01_THERMAL_CT":
        if not world.allow_external_labs:
            return _unsupported("H01_THERMAL_CT", "External labs are not authorized in this scenario budget/scope.")
        if specimen is None:
            return _unsupported("H01_THERMAL_CT", "CT/DSC requires a specimen_id")
        # Declared illustrative noise, not a provider specification. Absent
        # channels remain unknown instead of acquiring a perfect zero.
        state = specimen.state
        def estimate(key, sd, maximum, digits):
            if state.get(key) is None:
                return None
            return round(min(maximum, max(0., float(state[key]) + rng.normal(0, sd))), digits)

        return _ok(
            instrument_id,
            {
                "ct_void_fraction": estimate("void_fraction", .005, 1., 3),
                "ct_debond_gap_um": estimate("debond_gap_um", 10., math.inf, 1),
                "dsc_cure_fraction": estimate("cure_fraction", .02, 1., 3) if "cure_A_per_s" in state else None,
                "lead_time_days": rec.limits["lead_time_days"],
            },
            duration_min=rec.limits["lead_time_days"] * 1440.,
            operator_min=60.,
            warnings=[rec.model_uncertainty],
        )

    return _unsupported(instrument_id, usage.no_reading(instrument_id))
