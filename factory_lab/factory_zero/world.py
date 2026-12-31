"""Shared evolving physical and operational factory state for Factory Zero.

Tracks specimens, material lots, machine wear/queues/setups, customer orders,
manufacturing lineage, economics, and SHA-256 frozen forecasts, with a strict
separation between committed factory history and counterfactual what-if branches.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zlib import crc32

import numpy as np

from factory_lab.physics_models import (
    compute_moisture_transport,
    default_feedstocks,
    default_qidi_plus5,
)
from factory_lab.schemas import MachineConfig, ProcessRecipe

from . import usage
from .assembly import (
    current_height_check,
    height_check,
    layer_evidence,
    model_layers,
    plate_stack,
    printed_height_support,
    record_height,
    restore_stack_temperatures,
    stack_geometry,
)
from .catalog import EQUIPMENT_CATALOG, MATERIAL_CATALOG, REFERENCE_STANDARDS
from .instruments import measure_instrument
from .physics import (
    HEATER_CAPACITY_J_K,
    NOMINAL_CELL_PARAMS,
    apply_stack_temperatures,
    cool_oven,
    fdm_build_extent_mm,
    load_geometry,
    oven_intervals,
    simulate_empty_oven,
    simulate_fdm_print,
    simulate_sps_sinter_step,
    simulate_thermal_step,
    stack_network,
    step_stack,
    thermal_thickness_mm,
    winding_length_m,
)

VALID_WHAT_IF_TOP_KEYS = frozenset({
    "ambient_temp_C",
    "ambient_rh_pct",
    "cell_params",
    "machine_overrides",
    "lot_moisture_wt_pct",
    "lot_modifiers",
    "specimen_overrides",
})
VALID_MACHINE_OVERRIDE_KEYS = frozenset({
    "nozzle_wear_um",
    "offsets",
    "oven_initial_air_C",
    "oven_initial_sensor_C",
    "oven_temp_offset_C",
    "machine_modifiers",
    "bias_fixture_max_A",
})
# Inclusive ranges for the G02 bridge, its bias fixture and the core rolloff law.
G02_OFFSET_RANGES = {
    "impedance_gain_error": (-0.9, 1.0),
    "fixture_lead_L_uH": (0.0, math.inf),
    "fixture_lead_R_ohm": (0.0, math.inf),
    "phase_offset_deg": (-180.0, 180.0),
}
BIAS_FIXTURE_RANGE_A = (0.0, EQUIPMENT_CATALOG["G06"].limits["max_A"])
CORE_LOT_RANGES = {"H_sat_A_m": (1.0, math.inf), "rolloff_exp": (0.1, 10.0)}
VALID_MACHINE_MODIFIER_KEYS = frozenset({
    "h_oven",
    "oven_gradient",
    "oven_sensor_lag_s",
    "oven_power_W",
    "oven_loss_W_K",
    "oven_capacity_J_K",
    "oven_temp_offset_C",
    "door_loss",
    "z_offset_drift_mm",
    "mesh_scale",
    "print_duty",
    "debond_k_loss",
})
VALID_LOT_MODIFIER_KEYS = frozenset({
    "k_factor",
    "Tg_shift_C",
    "viscosity_factor",
    "cte_factor",
    "moisture_factor",
    "cure_rate_factor",
    "mu_factor",
    "oxygen_shift_wt_pct",
    *CORE_LOT_RANGES,
})
VALID_SPECIMEN_OVERRIDE_KEYS = frozenset({
    "heater_capacity_J_K",
    "contact_multiplier",
    "surface_C",
    "interior_C",
    "T_profile_C",
    "k_eff_W_mK",
    "rho_eff_kg_m3",
    "cp_J_kgK",
    "Tg_C",
    "void_fraction",
    "warp_deflection_mm",
    "residual_stress_frac",
    "moisture_wt_pct",
    "cure_fraction",
    "clamp_force_N",
    "debond_gap_um",
    "surface_emissivity",
    "layers",
    "magnets",
    "shapers",
    "air_gap_mm",
    "turns_primary",
    "turns_secondary",
    "coupling_k",
})

OPERATOR_RATE_USD_HR = 65.0


def _oven_params(machine_id, cell_params):
    """Apply the declared oven variant before any machine-specific perturbations."""
    params = dict(cell_params)
    if machine_id == "SIM_UF30_B":
        params["h_oven"] *= 0.68
        params["oven_gradient"] = min(0.12, params["oven_gradient"] * 2.2)
        params["oven_power_W"] = EQUIPMENT_CATALOG[machine_id].limits["power_W"]
    return params


def _validate_oven_setpoint(machine_id, temp_C, ambient_C):
    limits = EQUIPMENT_CATALOG[machine_id].limits
    low, high = limits["min_temp_C"], limits["max_temp_C"]
    if not low <= temp_C <= high:
        raise ValueError(f"{machine_id} setpoint {temp_C} C outside [{low}, {high}] C")
    lift = limits.get("min_operating_above_ambient_C")
    if lift is not None and temp_C < ambient_C + lift:
        raise ValueError(f"{machine_id} modeled setpoint must be at least {lift} C above ambient")
    # The virtual variant uses the same panel increments.
    panel = EQUIPMENT_CATALOG["OV01"].limits
    grain = panel["step_below_100C" if temp_C < 100 else "step_from_100C"]
    if not math.isclose(temp_C / grain, round(temp_C / grain), abs_tol=1e-6):
        raise ValueError(f"{machine_id} setpoint {temp_C} C must be a multiple of {grain} C")


def _setting(params, name, alias, default):
    if name in params and alias in params and params[name] != params[alias]:
        raise ValueError(f"Conflicting {name} and {alias}")
    return params.get(name, params.get(alias, default))


def _coating_props(history, lots):
    # Use the actual declared formulation, including silicone, in both replay paths.
    for op in reversed(history):
        if op["operation"] == "mix_and_coat" and op.get("resin_lot_id") in lots:
            return MATERIAL_CATALOG[lots[op["resin_lot_id"]].material_id].properties
    return MATERIAL_CATALOG["MG_832TC"].properties


def _film_mass_g(area_mm2, thickness_mm, density, void):
    return area_mm2 * thickness_mm * density * (1 - void) * 1e-6


def _compact_state(geometry, recipe, oxygen_shift=0., pyrometer_offset=0.):
    """Illustrative SPS model at specified final volume, with no green shrinkage model."""
    props = MATERIAL_CATALOG["NdFeB_SPS_Powder"].properties
    result = simulate_sps_sinter_step(
        temp_C=float(recipe["temp_C"]),
        hold_min=float(recipe.get("hold_min", 10.)),
        pressure_MPa=float(recipe.get("pressure_MPa", 60.)),
        oxygen_wt_pct=props["oxygen_wt_pct_nominal"] + oxygen_shift,
        pyrometer_offset_C=pyrometer_offset,
        anneal_temp_C=recipe.get("anneal_temp_C"),
        anneal_min=float(recipe.get("anneal_min", 0.)),
    )
    density = result["density_kg_m3"]
    return {
        **{k: result[k] for k in ("relative_density", "Br_T", "Hci_kOe", "BHmax_MGOe", "alpha_fe_fraction")},
        "void_fraction": round(1. - result["relative_density"], 5),
        "rho_solid_kg_m3": props["rho_full_kg_m3"],
        "rho_eff_kg_m3": density,
        "mass_g": geometry["volume_mm3"] * density * 1e-6,
    }


def _winding_mass_g(state):
    """Bare core plus retained copper. Enamel, leads, solder and fixture mass excluded."""
    core = MATERIAL_CATALOG.get(state["core_material"])
    props = core.properties if core else {}
    wire = MATERIAL_CATALOG[state.get("wire_material", "Cu_24AWG")].properties
    length = winding_length_m(props, state["turns_primary"] + state.get("turns_secondary", 0))
    area_mm2 = math.pi * (wire["diameter_mm"] / 2) ** 2
    return props.get("nominal_core_mass_g", 0.) + length * area_mm2 * wire["rho_kg_m3"] * 1e-3


def _dry_moisture(feedstock, initial, temp_C, hours, dgeom, rh, ambient):
    dummy_rec = ProcessRecipe(
        nozzle_temp_C=270, bed_temp_C=90, chamber_temp_C=50, volumetric_flow_mm3_s=10,
        print_speed_mm_s=60, accel_mm_s2=6000, layer_height_mm=0.25, first_layer_height_mm=0.25,
        line_width_mm=0.6, part_cooling_fan_frac=0.1, aux_fan_frac=0.0, chamber_circ_fan_frac=0.0,
        pressure_advance_s=0.03, pre_dry_hours=hours, pre_dry_temp_C=temp_C,
    )
    moist = compute_moisture_transport(
        default_qidi_plus5(),
        feedstock,
        dummy_rec,
        ambient_rh_pct=rh,
        ambient_temp_C=ambient,
        print_hours_exposed=0.0,
        drying_geometry=dgeom,
        initial_moisture_wt_pct=initial,
    )
    return moist["moisture_after_pre_dry_wt_pct"]


def _validated_params(fields):
    params = {k: float(v) for k, v in fields.items()}
    for key, value in params.items():
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key}")
        if key in ("oven_capacity_J_K", "h_bench", "h_oven", "print_duty") and value <= 0:
            raise ValueError(f"Expected positive {key}")
        if key == "oven_sensor_lag_s" and value < 0.5:
            raise ValueError("Sensor lag below integration step")
        if key in ("oven_power_W", "oven_loss_W_K", "oven_kp", "oven_ki", "mesh_scale") and value < 0:
            raise ValueError(f"Negative {key}")
        if key in ("door_loss", "print_duty", "debond_k_loss", "probe_bias_surface", "probe_bias_interior") and not 0 <= value <= 1:
            raise ValueError(f"Invalid fraction {key}")
    return params


def _in_range(key, value, bounds):
    low, high = bounds
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not low <= value <= high or not math.isfinite(value)):
        raise ValueError(f"{key} must be a finite number in [{low:g}, {high:g}]; got {value!r}")
    return float(value)


def _gap_setting(value):
    gap = float(value)
    if not math.isfinite(gap) or gap < 0:
        raise ValueError("Effective air_gap_mm must be finite and nonnegative")
    return gap


def _declared_gap_mm(sp):
    """Replay the winding prescription, never the effective gap seen by G02."""
    for event in reversed(sp.history):
        if event["operation"] == "wind_coil":
            return event.get("air_gap_mm", 0.)
        if event.get("rework_action") == "adjust_shaper_or_gap" and "air_gap_mm" in event["params"]:
            return float(event["params"]["air_gap_mm"])
    return sp.state.get("imported_gap_mm", 0.)


def _apply_state(state, fields, geometry):
    """One consistent through-thickness profile for a specified starting condition."""
    if "tmp117" in fields:
        raise ValueError("Attach the contact probe with a G09_TMP measurement")
    if "imported_gap_mm" in fields:
        raise ValueError("Specify the winding gap with air_gap_mm")
    if "air_gap_mm" in fields:
        fields = {**fields, "air_gap_mm": _gap_setting(fields["air_gap_mm"])}
    for k in ("heater_capacity_J_K", "contact_multiplier"):
        if k in fields and (type(fields[k]) not in (int, float) or not math.isfinite(fields[k]) or fields[k] <= 0):
            raise ValueError(f"{k} must be positive and finite")
    if any(k.startswith("last_") and ("trace" in k or "transient" in k) for k in fields):
        raise ValueError("Stored observations cannot be supplied as starting conditions")
    if "component_ids" in fields or any("specimen_id" in l for l in fields.get("layers", [])):
        raise ValueError("Use assemble_stack to incorporate manufactured components")
    if "layers" in fields:
        if state.get("component_ids"):
            raise ValueError("Vary the component specimens instead of replacing linked layers")
        fields = {**fields, "layers": model_layers(fields["layers"], geometry)}
    if fields.keys() & {"layers", "surface_C", "interior_C", "T_profile_C"}:
        state.pop("node_temps_C", None)
        state.pop("tmp117", None)
    state.update(copy.deepcopy(fields))
    for key in ("k_eff_W_mK", "rho_eff_kg_m3", "cp_J_kgK"):
        if not math.isfinite(float(state[key])) or float(state[key]) <= 0:
            raise ValueError(f"Invalid {key}")
    if not fields.keys() & {"surface_C", "interior_C", "T_profile_C"}:
        return
    if "T_profile_C" not in fields:
        surf = float(fields["surface_C"] if "surface_C" in fields else fields["interior_C"])
        core = float(fields.get("interior_C", surf))
        n = len(state["T_profile_C"]) // 2
        half = np.linspace(surf, core, n).tolist()
        state["T_profile_C"] = half + half[::-1]
    profile = state["T_profile_C"]
    if not profile or not all(math.isfinite(x) for x in profile):
        raise ValueError("Invalid temperature profile")
    n = len(profile)
    for key, value in (("surface_C", profile[-1]), ("interior_C", np.mean(profile[(n-1)//2:n//2+1]))):
        if key in fields and not math.isclose(float(fields[key]), float(value), abs_tol=1e-3):
            raise ValueError(f"Inconsistent {key} and T_profile_C")
        state[key] = float(value)


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


@dataclass
class MachineRuntimeState:
    asset_id: str
    status: str = "available"  # available, busy, held, degraded, offline
    active_nozzle_mm: float = 0.6
    active_material_id: str = "ABS-GF25"
    nozzle_wear_um: float = 0.0
    operating_hours: float = 0.0
    thermal_cycles: int = 0
    next_free_min: float = 0.0
    last_calibrated_min: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Hidden simulator properties (never exposed in public_view)
    hidden_offsets: dict[str, float] = field(default_factory=dict)
    hidden_flags: dict[str, Any] = field(default_factory=dict)
    hidden_machine_modifiers: dict[str, float] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        rec = EQUIPMENT_CATALOG.get(self.asset_id)
        if rec and rec.simulation_status == "unsupported":
            return rec.inventory_view()
        return {
            "asset_id": self.asset_id,
            "name": rec.name if rec else self.asset_id,
            "category": rec.category if rec else "unknown",
            "ownership": rec.ownership if rec else "unknown",
            "delivery_status": rec.delivery_status if rec else "unknown",
            "physical_readiness": rec.physical_readiness if rec else "unknown",
            "calibration_status": rec.calibration_status if rec else "unknown",
            "simulation_status": rec.simulation_status if rec else "unknown",
            "sim_operational_status": self.status,
            "use": usage.use(self.asset_id),
            **({"sim_box_paired": self.extra.get("paired", True)} if self.asset_id == "P03" else {}),
            **({"bias_fixture_max_A": self.extra["bias_fixture_max_A"]}
               if self.asset_id == "G02" and self.extra.get("bias_fixture_max_A") is not None else {}),
            "active_nozzle_mm": self.active_nozzle_mm if self.asset_id in ("P01", "SH31", "SIM_QIDI_B") else None,
            "active_material_id": self.active_material_id if self.asset_id in ("P01", "SH31", "SIM_QIDI_B") else None,
            "operating_hours": round(self.operating_hours, 2),
            "thermal_cycles": self.thermal_cycles,
            "next_free_min": round(self.next_free_min, 2),
            "last_calibrated_min": self.last_calibrated_min,
            **(rec.grounding() if rec else {}),
            "capabilities": list(rec.capabilities) if rec else [],
            "configurable_parameters": list(rec.configurable_parameters) if rec else [],
            "limits": copy.deepcopy(rec.limits) if rec else {},
            "hourly_rate_usd": rec.hourly_rate_usd if rec else 0.0,
            "setup_min": rec.setup_min if rec else 0.0,
        }


@dataclass
class MaterialLot:
    lot_id: str
    material_id: str
    qty_remaining: float
    unit: str
    cost_per_unit_usd: float
    moisture_wt_pct: float = 0.0
    mixed_at_min: float | None = None
    pot_life_min: float | None = None
    received_note: str = ""
    # Hidden lot-to-lot variation (never exposed in public_view)
    hidden_modifiers: dict[str, float] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        spec = MATERIAL_CATALOG.get(self.material_id)
        return {
            "lot_id": self.lot_id,
            "material_id": self.material_id,
            "family": spec.family if spec else "unknown",
            "qty_remaining": round(self.qty_remaining, 4),
            "unit": self.unit,
            "cost_per_unit_usd": self.cost_per_unit_usd,
            "nominal_properties": copy.deepcopy(spec.properties) if spec else {},
            "asset_id": spec.asset_id if spec else None,
            "delivery_status": spec.delivery_status if spec else "unknown",
            "assumptions": list(spec.assumptions) if spec else [],
            "missing_calibration": spec.missing_calibration if spec else "",
            "physical_readiness": spec.physical_readiness if spec else "unverified",
            "mixed_at_min": self.mixed_at_min,
            "received_note": self.received_note,
        }


@dataclass
class Specimen:
    specimen_id: str
    kind: str  # polymer_part, thermal_stack, wound_inductor, magnet_assembly, sps_compact
    material_id: str
    lot_ids: list[str]
    geometry: dict[str, Any]
    location: str = "bench"
    status: str = "raw_blank"  # raw_blank, wip, qualified, shipped, scrapped, quarantined
    manufactured: bool = False
    assigned_order_id: str | None = None
    created_min: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    measurements: list[dict[str, Any]] = field(default_factory=list)
    height_check: dict[str, Any] | None = None

    def public_dict(self) -> dict[str, Any]:
        # Connection labels are observable. Temperatures and realized mount
        # resistance require measurements.
        layers = self.state.get("layers", [])
        heater_node = None
        if self.state.get("heater_R_ohm"):
            if not layers:
                heater_node = "surface"
            elif layers[0].get("is_heater"):
                heater_node = layers[0].get("name", "node_0")
            elif any(layer.get("kind") != "interface" for layer in layers):
                heater_node = "heater"
        return {
            "specimen_id": self.specimen_id,
            "kind": self.kind,
            "material_id": self.material_id,
            "lot_ids": list(self.lot_ids),
            "geometry": copy.deepcopy(self.geometry),
            "location": self.location,
            "status": self.status,
            "manufactured": self.manufactured,
            **({"heater_node": heater_node} if heater_node else {}),
            **layer_evidence(self.state),
            "assigned_order_id": self.assigned_order_id,
            "created_min": round(self.created_min, 2),
            "operation_count": len(self.history),
            "measurement_count": len(self.measurements),
            "height_check": copy.deepcopy(current_height_check(self)),
            "operations": [
                {k: copy.deepcopy(v) for k, v in h.items() if not k.startswith("hidden_")}
                for h in self.history
            ],
            **(
                {"stack_layers": [{"index": i, "name": l.get("name"), "kind": l.get("kind"), **(
                    {"specimen_id": l["specimen_id"]} if "specimen_id" in l else {"thickness_mm": l.get("nominal_thickness_mm", l.get("thickness_mm"))}
                )} for i, l in enumerate(self.state["layers"])]}
                if "layers" in self.state
                else {}
            ),
        }


@dataclass
class Order:
    order_id: str
    customer: str
    description: str
    requirements: dict[str, Any]
    qty_required: int
    due_min: float
    unit_price_usd: float
    late_penalty_per_min: float = 0.0
    status: str = "open"  # open, accepted, completed, declined
    priority: int = 1
    delivered_specimens: list[str] = field(default_factory=list)
    existing_commitment: bool = False

    def public_dict(self, *, scientific_mode: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if scientific_mode:
            d.pop("unit_price_usd", None)
            d.pop("late_penalty_per_min", None)
        return d


class FactoryWorld:
    """Authoritative evolving physical + operational + economic factory simulation."""

    def __init__(
        self,
        *,
        seed: int = 42,
        ambient_temp_C: float = 22.0,
        ambient_rh_pct: float = 50.0,
        circuit_limit_W: float = 1800.0,
        co_located_load_W: float = 0.0,
        hidden_cell_params: dict[str, float] | None = None,
        allow_shared_access: bool = False,
        allow_external_labs: bool = False,
        operator_rate_usd_hr: float = OPERATOR_RATE_USD_HR,
        initial_clock_min: float = 0.0,
        scientific_mode: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.scientific_mode = bool(scientific_mode)
        self.factory_clock_min = float(initial_clock_min)
        self.ambient = {
            "temp_C": float(ambient_temp_C),
            "rh_pct": float(ambient_rh_pct),
            "circuit_limit_W": float(circuit_limit_W),
            "co_located_load_W": float(co_located_load_W),
        }
        self.hidden_cell_params: dict[str, float] = dict(NOMINAL_CELL_PARAMS)
        if hidden_cell_params:
            self.hidden_cell_params.update(hidden_cell_params)
        self.allow_shared_access = allow_shared_access
        self.allow_external_labs = allow_external_labs
        self.operator_rate_usd_hr = float(operator_rate_usd_hr)

        self.equipment: dict[str, MachineRuntimeState] = {}
        for asset_id, rec in EQUIPMENT_CATALOG.items():
            st = "available"
            if rec.simulation_status == "unsupported":
                st = "unsupported"
            elif rec.category == "shared" and not allow_shared_access:
                st = "access_unverified"
            elif rec.category == "external" and not allow_external_labs:
                st = "external_quote_needed"
            # A separate stream keeps every other draw for this seed unchanged.
            unit = np.random.default_rng([self.seed, crc32(asset_id.encode())])
            self.equipment[asset_id] = MachineRuntimeState(
                asset_id=asset_id,
                hidden_offsets={k: float(unit.uniform(-v, v)) for k, v in rec.fixed_error.items()},
                status=st,
                active_nozzle_mm=0.6 if asset_id == "P01" else 0.4,
                extra={"air": ambient_temp_C, "sensor": ambient_temp_C, "integral": 0.0, "setpoint": ambient_temp_C, "mode": "Idle", "heat_J": 0.0},
            )

        self.material_lots: dict[str, MaterialLot] = {}
        self._init_default_lots()
        self.specimens: dict[str, Specimen] = {}
        self.orders: dict[str, Order] = {}
        self.lineage: list[dict[str, Any]] = []
        self.facility_observations: list[dict[str, Any]] = []
        self.predictions: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self._seq = 0
        self.economics: dict[str, Any] = {
            "material_cost_usd": 0.0,
            "machine_cost_usd": 0.0,
            "operator_cost_usd": 0.0,
            "inspection_cost_usd": 0.0,
            "changeover_cost_usd": 0.0,
            "rework_cost_usd": 0.0,
            "scrap_cost_usd": 0.0,
            "external_cost_usd": 0.0,
            "late_penalty_usd": 0.0,
            "revenue_usd": 0.0,
            "machine_hours_by_asset": {},
            "operator_hours": 0.0,
            "inspection_hours": 0.0,
            "material_g_by_lot": {},
            "measurements_count": 0,
        }

    def _init_default_lots(self) -> None:
        for mat_id, spec in MATERIAL_CATALOG.items():
            qty = 5.0 if spec.unit == "kg" else (20.0 if spec.unit in ("piece", "plate", "sheet", "pad") else 100.0)
            init_moist = 0.0
            if mat_id == "PA6-CF20":
                init_moist = 1.15 * (self.ambient["rh_pct"] / 100.0) ** 1.15 * 0.65
            elif mat_id in ("ABS-GF25", "ASA"):
                init_moist = 0.35 * (self.ambient["rh_pct"] / 100.0) ** 1.15 * 0.65
            self.material_lots[f"LOT-{mat_id}-01"] = MaterialLot(
                lot_id=f"LOT-{mat_id}-01",
                material_id=mat_id,
                qty_remaining=qty,
                unit=spec.unit,
                cost_per_unit_usd=spec.cost_usd_per_unit,
                moisture_wt_pct=round(init_moist, 4),
                pot_life_min=spec.properties.get("pot_life_min_25C"),
                received_note="Simulated stock. Physical lot and quantity unverified.",
            )

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:04d}"

    def _advance_passive_physics(
        self,
        dt_min: float,
        *,
        exclude_specimens: set[str] | frozenset[str] = frozenset(),
        recording: str | None = None,
        active_ovens: set[str] | frozenset[str] = frozenset(),
        active_drying_lots: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Advance factory clock AND continuously evolve every passive physical state in the lab.

        Guarantees that time affects idle ovens, open hygroscopic feedstock lots, uncured epoxy
        pot life, and ALL non-shipped bench specimens identically (whether or not the investigator
        is actively working on another specimen).
        """
        dt = max(0.0, float(dt_min))
        if dt <= 1e-9:
            return
        self.factory_clock_min += dt
        dt_s = dt * 60.0
        sample_s = max(12., dt_s / 7200)  # every 12 s up to a day, then 7,200 samples
        amb_T = float(self.ambient["temp_C"])
        amb_RH = float(self.ambient["rh_pct"])

        # 1. Idle ovens cool passively toward ambient
        for oid in ("OV01", "SIM_UF30_B"):
            if oid in active_ovens or oid not in self.equipment:
                continue
            eq = self.equipment[oid]
            ex = eq.extra
            if not isinstance(ex, dict) or "air" not in ex:
                continue
            if ex.get("mode") == "Manual" and float(ex.get("setpoint", amb_T)) > amb_T + 0.5:
                # Explicitly held active chamber (e.g., ongoing soak) maintains air near setpoint
                sp_T = float(ex["setpoint"])
                tau_s = float(self.hidden_cell_params.get("oven_sensor_lag_s", 45.0))
                ex["air"] = round(sp_T + (float(ex["air"]) - sp_T) * math.exp(-dt_s / max(10.0, 2.0 * tau_s)), 4)
                ex["sensor"] = round(ex["air"] + (float(ex["sensor"]) - ex["air"]) * math.exp(-dt_s / max(5.0, tau_s)), 4)
            else:
                cool_oven(ex, amb_T, dt_s, self.hidden_cell_params | eq.hidden_machine_modifiers)

        # 2. Open hygroscopic feedstock lots slowly equilibrate toward ambient RH
        for lid, lot in self.material_lots.items():
            if lid in active_drying_lots:
                continue
            if lot.material_id in ("PA6-CF20", "ABS-GF25", "ASA", "Conductive-PLA"):
                eq_m = (2.60 if lot.material_id == "PA6-CF20" else 0.40) * (amb_RH / 100.0) ** 1.15
                rate_m = 0.0012 if lot.material_id == "PA6-CF20" else 0.00025
                lot.moisture_wt_pct = round(
                    lot.moisture_wt_pct + (eq_m - lot.moisture_wt_pct) * (1.0 - math.exp(-rate_m * dt)),
                    5,
                )

        # 3. Every active bench/idle specimen evolves uniformly over dt
        for sid, sp in self.specimens.items():
            if sid in exclude_specimens or sp.status in ("shipped", "scrapped", "incorporated"):
                continue
            # Determine surrounding thermal environment for this specimen
            env_T = amb_T
            in_held_oven = False
            if sp.location == "oven" and "OV01" in self.equipment:
                ov_ex = self.equipment["OV01"].extra
                if isinstance(ov_ex, dict) and ov_ex.get("mode") == "Manual":
                    env_T = float(ov_ex.get("air", amb_T))
                    in_held_oven = True

            t_prof = sp.state.get("T_profile_C")
            need_thermal = (
                isinstance(t_prof, list)
                and len(t_prof) > 0
                and (
                    max(abs(float(x) - env_T) for x in t_prof) > 0.015
                    or (float(sp.state.get("cure_A_per_s", 0.0)) > 0.0 and float(sp.state.get("cure_fraction", 0.0)) < 0.995)
                )
            )
            if sp.state.get("node_temps_C") and not in_held_oven:
                # Use the same heat capacities and resistances during and between pulses.
                sim = step_stack(sp.state, amb_T, 0., dt_s, sample_s if recording == sid else dt_s)
                apply_stack_temperatures(sp.state, sim)
                if recording == sid:
                    from .physics import stack_bench_trace
                    sp.state["last_bench_cooling_trace"] = stack_bench_trace(sim, amb_T)
            elif need_thermal and not in_held_oven:
                th = simulate_thermal_step(
                    T_profile_C=t_prof,
                    thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                    k_W_mK=float(sp.state.get("k_eff_W_mK", 0.24)),
                    rho_kg_m3=float(sp.state.get("rho_eff_kg_m3", 1180.0)),
                    cp_J_kgK=float(sp.state.get("cp_J_kgK", 1350.0)),
                    ambient_C=amb_T,
                    mode="bench",
                    duration_min=dt,
                    cell_params=self.hidden_cell_params,
                    sample_interval_s=sample_s,
                    material_state=sp.state,
                )
                sp.state["T_profile_C"] = th["T_profile_C"]
                sp.state["surface_C"] = th["surface_C"]
                sp.state["interior_C"] = th["interior_C"]
                sp.state["cure_fraction"] = th["cure_fraction"]
                for key in ("residual_stress_frac", "warp_deflection_mm", "irreversible_br_loss_frac"):
                    sp.state[key] = th[key]
                sp.state["last_bench_cooling_trace"] = th["trace"]
                for lyr in sp.state.get("layers", []):
                    if "cure_fraction" in lyr:
                        lyr["cure_fraction"] = th["cure_fraction"]
                        if "k_cured_W_mK" in lyr:
                            lyr["k_W_mK"] = lyr["k_cured_W_mK"] * (0.55 + 0.45 * th["cure_fraction"])

            # Hygroscopic polymer specimen moisture equilibration
            if sp.material_id in ("PA6-CF20", "ABS-GF25", "ASA", "Conductive-PLA"):
                eq_m = (2.60 if sp.material_id == "PA6-CF20" else 0.40) * (amb_RH / 100.0) ** 1.15
                rate_m = 0.004 if sp.material_id == "PA6-CF20" else 0.0005
                cur_m = float(sp.state.get("moisture_wt_pct", 0.0))
                sp.state["moisture_wt_pct"] = round(cur_m + (eq_m - cur_m) * (1.0 - math.exp(-rate_m * dt)), 5)

            # Uncured epoxy pot-life gelation penalty (incremental, never double-counted)
            if sp.state.get("uncured_epoxy_mixed_min") is not None and float(sp.state.get("cure_fraction", 0.0)) < 0.70:
                elapsed_pot = self.factory_clock_min - float(sp.state["uncured_epoxy_mixed_min"])
                pot_life = float(sp.state.get("pot_life_min", 60.0))
                if elapsed_pot > pot_life:
                    target_over = min(3.0, (elapsed_pot - pot_life) / max(10.0, pot_life))
                    applied_over = float(sp.state.get("pot_life_over_applied", 0.0))
                    delta_over = max(0.0, target_over - applied_over)
                    if delta_over > 1e-6:
                        sp.state["pot_life_over_applied"] = round(applied_over + delta_over, 5)
                        sp.state["debond_gap_um"] = round(float(sp.state.get("debond_gap_um", 0.0)) + 25.0 * delta_over, 2)
                        cur_void = float(sp.state.get("void_fraction") or 0.0)
                        sp.state["void_fraction"] = round(min(0.30, cur_void + 0.04 * delta_over), 5)
                        for lyr in sp.state.get("layers", []):
                            if lyr.get("kind") == "interface":
                                lyr["debond_gap_um"] = round(float(lyr.get("debond_gap_um", 0.0)) + 25.0 * delta_over, 2)

    def _store_trace(self, sp, trace, minutes, source, **setup):
        # Auto-record the virtual TC channels once, at the operation. Requests
        # later select/subsample those same indications, even after calibration.
        from .instruments import record_type_k

        if sp is None:
            store = self.equipment[source].extra
        else:
            store = sp.state
            store.pop("last_stack_transient", None)
            store["last_thermal_trace"] = trace  # private solver field for scoring
        store["last_g03_trace"] = record_type_k(self, sp, trace, minutes, source, **setup)

    def advance_idle_shift(self, minutes: float, *, new_ambient_rh_pct: float | None = None, new_ambient_temp_C: float | None = None) -> None:
        """Advance factory clock across idle shift/inter-job intervals while preserving continuous physical state.

        Clears transient live-DAQ traces from prior jobs so later jobs observe current physical
        specimen states rather than replaying stale thermocouple recordings from earlier runs.
        """
        for oid in ("OV01", "SIM_UF30_B"):
            self.equipment[oid].extra.pop("last_g03_trace", None)
        for sp in self.specimens.values():
            sp.state.pop("last_thermal_trace", None)
            sp.state.pop("last_g03_trace", None)
            sp.state.pop("last_stack_transient", None)
            sp.state.pop("last_bench_cooling_trace", None)
        if new_ambient_rh_pct is not None:
            self.ambient["rh_pct"] = float(new_ambient_rh_pct)
        if new_ambient_temp_C is not None:
            self.ambient["temp_C"] = float(new_ambient_temp_C)
        self._advance_passive_physics(minutes)

    def _charge(
        self,
        *,
        asset_id: str | None = None,
        machine_min: float = 0.0,
        operator_min: float = 0.0,
        material_usd: float = 0.0,
        category: str = "machine",
        concurrent_assets: tuple[str, ...] = (),
        exclude_specimens: set[str] | frozenset[str] = frozenset(),
        active_ovens: set[str] | frozenset[str] = frozenset(),
        active_drying_lots: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, float]:
        assets = {a for a in (asset_id, *concurrent_assets) if a in EQUIPMENT_CATALOG}
        rate = sum(EQUIPMENT_CATALOG[a].hourly_rate_usd for a in assets)
        mach_cost = (machine_min / 60.0) * rate
        op_cost = (operator_min / 60.0) * self.operator_rate_usd_hr
        self.economics["material_cost_usd"] += material_usd
        self.economics["machine_cost_usd"] += mach_cost
        self.economics["operator_cost_usd"] += op_cost
        self.economics["operator_hours"] += operator_min / 60.0
        if category == "inspection":
            self.economics["inspection_cost_usd"] += mach_cost + op_cost
            self.economics["inspection_hours"] += machine_min / 60.0
            self.economics["measurements_count"] = int(self.economics.get("measurements_count", 0)) + 1
        elif category == "changeover":
            self.economics["changeover_cost_usd"] += mach_cost + op_cost
        elif category == "rework":
            self.economics["rework_cost_usd"] += mach_cost + op_cost + material_usd
        elif category == "external":
            self.economics["external_cost_usd"] += material_usd + mach_cost
            self.economics["material_cost_usd"] -= material_usd
            self.economics["machine_cost_usd"] -= mach_cost

        prev_clock = self.factory_clock_min
        if assets and machine_min > 0:
            by_a = self.economics["machine_hours_by_asset"]
            new_clock = max([prev_clock] + [self.equipment[a].next_free_min for a in assets if a in self.equipment]) + machine_min
            for a in sorted(assets):
                by_a[a] = round(by_a.get(a, 0.0) + machine_min / 60.0, 4)
                if a in self.equipment:
                    self.equipment[a].operating_hours += machine_min / 60.0
                    self.equipment[a].next_free_min = new_clock
        else:
            new_clock = prev_clock + max(machine_min, operator_min)

        dt_advance = max(0.0, new_clock - prev_clock)
        self._advance_passive_physics(
            dt_advance,
            exclude_specimens=exclude_specimens,
            active_ovens=active_ovens,
            active_drying_lots=active_drying_lots,
        )
        return {
            "material_usd": round(material_usd, 3),
            "machine_usd": round(mach_cost, 3),
            "operator_usd": round(op_cost, 3),
            "total_usd": round(material_usd + mach_cost + op_cost, 3),
        }

    def economics_summary(self) -> dict[str, Any]:
        e = self.economics
        resource_cost = (
            e["material_cost_usd"]
            + e["machine_cost_usd"]
            + e["operator_cost_usd"]
            + e["external_cost_usd"]
        )
        # Failed prints have already incurred their material, machine and labor costs.
        total_cost = resource_cost + e["late_penalty_usd"]
        by_a = e["machine_hours_by_asset"]
        bottleneck_asset = max(by_a, key=by_a.get) if by_a else None
        bottleneck_hrs = by_a[bottleneck_asset] if bottleneck_asset else 0.0
        machine_min_by_asset = {k: round(v * 60.0, 2) for k, v in by_a.items()}
        breakdown = {
            "material_cost_usd": round(e["material_cost_usd"], 2),
            "machine_cost_usd": round(e["machine_cost_usd"], 2),
            "operator_cost_usd": round(e["operator_cost_usd"], 2),
            "inspection_cost_subtotal_usd": round(e["inspection_cost_usd"], 2),
            "changeover_cost_subtotal_usd": round(e["changeover_cost_usd"], 2),
            "rework_cost_subtotal_usd": round(e["rework_cost_usd"], 2),
            "external_cost_usd": round(e["external_cost_usd"], 2),
            "scrap_cost_subtotal_usd": round(e["scrap_cost_usd"], 2),
            "operator_hours": round(e["operator_hours"], 3),
            "inspection_hours": round(e["inspection_hours"], 3),
            "measurements_count": int(e.get("measurements_count", 0)),
            "material_g_by_lot": dict(e.get("material_g_by_lot", {})),
            "machine_hours_by_asset": dict(by_a),
            "machine_minutes_by_asset": machine_min_by_asset,
        }
        if self.scientific_mode:
            return {
                "factory_clock_min": round(self.factory_clock_min, 2),
                "total_resource_cost_usd": round(resource_cost, 2),
                "specimens_manufactured": sum(1 for sp in self.specimens.values() if sp.manufactured),
                "specimens_scrapped": sum(1 for sp in self.specimens.values() if sp.status == "scrapped"),
                "bottleneck_asset": bottleneck_asset,
                "breakdown": breakdown,
            }
        rev = e["revenue_usd"]
        contrib = rev - resource_cost
        breakdown["late_penalty_usd"] = round(e["late_penalty_usd"], 2)
        return {
            "factory_clock_min": round(self.factory_clock_min, 2),
            "revenue_usd": round(rev, 2),
            "total_cost_usd": round(total_cost, 2),
            "net_profit_usd": round(rev - total_cost, 2),
            "contribution_margin_usd": round(contrib, 2),
            "contribution_per_bottleneck_hr_usd": round(contrib / bottleneck_hrs, 2) if bottleneck_hrs > 0 else 0.0,
            "bottleneck_asset": bottleneck_asset,
            "breakdown": breakdown,
        }

    def _record_lineage(
        self,
        event_type: str,
        *,
        specimen_id: str | None = None,
        machine_id: str | None = None,
        lot_ids: list[str] | None = None,
        order_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ev = {
            "event_id": self._next_id("EVT"),
            "t_min": round(self.factory_clock_min, 3),
            "utc": _utc(),
            "event_type": event_type,
            "specimen_id": specimen_id,
            "machine_id": machine_id,
            "lot_ids": list(lot_ids or []),
            "order_id": order_id,
            "details": copy.deepcopy(details or {}),
        }
        self.lineage.append(ev)
        return ev

    # ------------------------------------------------------------------
    # Action 1: inspect_factory
    # ------------------------------------------------------------------
    def inspect_factory(self, scope: str = "all", *, asset_filter: str | None = None, specimen_id: str | None = None) -> dict[str, Any]:
        """Return ONLY public operational state, catalog, inventory, orders, specimens, and lineage."""
        scopes = ("all", "equipment", "materials", "specimens", "orders", "fixtures",
                  "schemas", "lineage", "economics", "state_estimate")
        if scope not in scopes:
            raise ValueError(f"Unknown inspection scope {scope!r}. Choose from {scopes}")
        out: dict[str, Any] = {
            "factory_clock_min": round(self.factory_clock_min, 2),
            "ambient_nominal_facility": {"circuit_limit_W": self.ambient["circuit_limit_W"]},
            "evidence_class": "synthetic_simulation",
        }
        if scope in ("all", "equipment", "schemas"):
            out["design"] = {
                "kind": "Free label. Examples include polymer_part (default), wound_inductor, magnet_assembly, thermal_stack and sps_compact. A model-only thermal_stack has a default heater.",
                "geometry": "Use length_mm, width_mm, height_mm. Optional wall_thickness_mm, volume_mm3 and surface_area_mm2 from your own CAD. Shape is reduced to these properties.",
                "initial_state": "Supplied properties describe a preexisting article under your assumptions. Manufacturing operations record process history.",
                "magnets": "assemble_stack takes magnets [{center_mm, dims_mm, Br_T, polarity (+1, -1 or a direction vector)}] and optional shapers [{center_mm, dims_mm, mu_r}]. Shapers are approximate.",
                "sps_sinter": "NdFeB_SPS_Powder uses specified finished dimensions. Density sets implied mass. No green charge, stock draw or shrinkage model.",
            }
            out["operation_schemas"] = {
                "print_fdm": {
                    "required": ["specimen_id"],
                    "optional": ["machine_id (default P01)", "recipe (dict or top-level keys)",
                                 "rotation_deg (bed plane, default 0, design bounds must fit build_volume_mm with Z fixed)"],
                    "conditioning": "Use dry_feedstock on the lot before printing to condition it.",
                    "open_printers": "SH31 and SIM_QIDI_B use passive room air. Omit chamber_temp_C (legacy 0..26 means off), chamber fan and Box feed.",
                    "recipe_keys": [
                        "nozzle_temp_C", "bed_temp_C", "chamber_temp_C", "print_speed_mm_s",
                        "volumetric_flow_mm3_s", "accel_mm_s2", "layer_height_mm", "first_layer_height_mm",
                        "line_width_mm", "part_cooling_fan_frac", "aux_fan_frac", "chamber_circ_fan_frac",
                        "pressure_advance_s", "adhesion_aid (none|nano_polymer|magigoo_pa)",
                        "feed_path (external|box)",
                    ],
                },
                "dry_feedstock": {"required": ["lot_id"], "optional": ["machine_id (P03|OV01|SIM_UF30_B)", "temp_C", "hours", "drying_geometry"]},
                "wait_queue": {"required": ["minutes"], "optional": ["specimen_id"]},
                "heat_treat": {
                    "required": ["specimen_id OR empty_chamber=true", "steps (list of {setpoint_C, minutes}; [] skips)"],
                    "optional": [
                        "machine_id (OV01|SIM_UF30_B)", "preheat_min (loaded only)",
                        "fan_pct (0..100 step 10)", "flap_pct (0..100 step 10)",
                        "sample_period_s (nominal, default 12)", "sample_times_s (optional actual elapsed seconds in program, replaces regular grid)", "probes (channel names)",
                        "probe_locations_mm (channel to [x,y,z] from front left bottom of usable chamber)",
                        "attachment (kapton_tape or seated_center for a center junction)",
                    ],
                },
                "mix_and_coat": {"required": ["specimen_id"], "optional": ["machine_id (uses both C05 and C06)", "resin_lot_id", "gap_um (10..6000)", "mix_ratio_error_frac"]},
                "assemble_stack": {"required": ["specimen_id"], "optional": ["clamp_force_N (0..400)", "layers (ordered printed plates [{specimen_id, name}] OR model inputs only. material_id supplies catalog defaults, consumes no stock. Check layer_source and thermal_defaults.)", "magnets", "shapers", "heater_R_ohm", "heatsink_R_th_K_W", "has_thermal_cutoff_G14"]},
                "wind_coil": {"required": ["specimen_id"], "optional": ["machine_id (X02)", "core_material", "core_lot_id", "wire_material", "wire_lot_id", "turns_primary", "turns_secondary", "air_gap_mm", "solder_temp_C"],
                              "core_material": "Use a separate blank. Defaults to its magnetic core material. Choose air explicitly. Printed inserts and motion are unsupported.",
                              "air_gap_mm": "Commanded equivalent gap. A spacer adjustment preserves any excess reluctance from core damage."},
                "rework_specimen": {
                    "required": ["specimen_id", "rework_action"],
                    "optional": ["machine_id (X02 for adjust_turns or re_solder, FIX01 otherwise)"],
                    "rework_actions": {
                        "reclamp": ["clamp_force_N"],
                        "swap_interface": ["layer_index", "material_id", "thickness_mm (opt)"],
                        "sand_surface": [],
                        "adjust_shaper_or_gap": ["shapers (opt)", "magnet_z_shift_mm (opt)", "air_gap_mm (opt)"],
                        "adjust_turns": ["turns_primary (opt)", "turns_secondary (opt)"],
                        "apply_matte_coating": [],
                        "re_solder": [],
                    },
                },
                "changeover_machine": {
                    "required": ["machine_id", "changeover_action (swap_nozzle|replace_worn_nozzle|calibrate_instrument|clear_hold)"],
                    "optional": ["nozzle_diameter_mm (swap only, see printer limits)", "operator_verification (existing simulated hold only)"],
                },
                "sps_sinter": {"required": ["specimen_id", "temp_C"], "optional": ["machine_id (SIM_SPS_A|SIM_SPS_B|H01_RPI_SPS)", "hold_min", "pressure_MPa", "anneal_temp_C", "anneal_min"]},
                "simulate_what_if": {
                    "required": ["plan (non-empty list of actions)"],
                    "optional": [
                        "initialization ('nominal' | 'estimated_current_state')",
                        "param_overrides (strictly validated dict; unrecognized keys are rejected)",
                    ],
                    "param_overrides_keys": {
                        "ambient_temp_C": "float in [-20, 80]",
                        "ambient_rh_pct": "float in [0, 100]",
                        "cell_params": sorted(NOMINAL_CELL_PARAMS.keys()),
                        "machine_overrides": "dict[asset_id, {nozzle_wear_um, offsets, oven_initial_air_C, oven_initial_sensor_C, oven_temp_offset_C, machine_modifiers, bias_fixture_max_A (G02 only)}]",
                        "lot_moisture_wt_pct": "dict[lot_id, float wt%]",
                        "lot_modifiers": f"dict[lot_id, {sorted(VALID_LOT_MODIFIER_KEYS)}]. Soft magnetic core lots only: H_sat_A_m (>= 1), rolloff_exp (0.1..10)",
                        "specimen_overrides": f"dict[specimen_id, {sorted(VALID_SPECIMEN_OVERRIDE_KEYS)}]",
                    },
                    "state_estimate_scope": "Call inspect_factory(scope='state_estimate') to inspect Layer 3 current-state estimates derived strictly from public operational lineage and observations.",
                },
                "measure_configs": {
                    "G01": "mode: 'internal_cjc' | 'shunt_power' (load, voltage_V, shunt_ohm)",
                    "G03": "Stored synthetic traces replay by default. For an empty oven use its machine ID as target. Set sample period, locations and attachment at heat_treat time. Replay can select recorded probes only. Set read_last_trace=false for a new spot. probes: list (['specimen_surface','specimen_interior','chamber_air'] OR thermal_stack solid node names); CAL_ICE uses bath_temp_C; coupled thermal-stack step uses active_excitation_W & duration_s (or reads prior G06 excitation); apply_calibration_offset_C dict; attachment; exposure_threshold_C",
                    "G09_TMP": "location (surface or node name), contact_side (node = layer average, heater_side of first plate or sink_side of last plate with separate heater), thermal_paste (bool), bath_temp_C (CAL_ICE). For a heater fixture attach before excitation with a baseline reading. A new mount starts at ambient. Repeat with the same target, node, side and paste to read the mounted probe. remount=true reseats it.",
                    "G09_HALL": "position_mm [x,y,z] or scan_points_mm, range_mT (133.0|266.0), standoff_specimen_id adds a printed height to nominal z. What-if offsets: z_standoff_offset_mm, gain_error_frac, zero_offset_mT",
                    "G02": "mode ('primary'|'secondary'|'series_aiding'|'series_opposing'|'section_dc_r'), frequencies_Hz, osl_compensated (bool), dc_bias_A; target G05/G07 for ref. "
                           "What-if offsets: impedance_gain_error (AC magnitude fraction, -0.9..1), fixture_lead_L_uH, fixture_lead_R_ohm, phase_offset_deg. "
                           "What-if bias_fixture_max_A (0..5) replaces the installed limit, listed under equipment when fitted",
                    "G06": "load (heater|winding), voltage_V (0..30), current_limit_A (0..5), duration_s, fan_on (bool), actively heats layered thermal_stack specimens",
                    "G08": "capdac_pF (0..96.9), shield_enabled (bool); target G08_REFS with reference_pF (1|10|15|22|100)",
                    "G15": "door_open (bool), assumed_emissivity (0.05..1.0)",
                    "B01": "archimedes_mode (bool)",
                    "F03": "scale_calibrated (bool); target X19 to measure pixel scale",
                    "X05": "load (heater|winding), mode ('dc_resistance'|'dc_voltage')",
                },
            }
        if scope in ("all", "equipment", "fixtures", "schemas"):
            out["height_supports"] = {
                sid: {"design_height_mm": part.geometry["height_mm"],
                      "height_check": copy.deepcopy(current_height_check(part))}
                for sid, part in self.specimens.items() if printed_height_support(part)
            }
            out["height_check_method"] = (
                "Optional freeze_prediction.prediction.height_check = {specimen_id, height_mm, tolerance_mm}. "
                "First new F01 thickness and F02 height on this revision must both fall within tolerance. "
                "Exploratory use requires no check. G09_HALL adds support height to requested z."
            )
        if scope in ("all", "equipment"):
            eqs = {
                k: v.public_dict()
                for k, v in self.equipment.items()
                if asset_filter is None or k == asset_filter or EQUIPMENT_CATALOG[k].category == asset_filter
            }
            if asset_filter in eqs and eqs[asset_filter].get("use"):
                eqs[asset_filter]["use"]["example"] = usage.example(asset_filter)
            out["equipment"] = eqs
            out["reference_standards"] = {k: v.to_dict() for k, v in REFERENCE_STANDARDS.items()}
        if scope in ("all", "materials"):
            out["material_lots"] = {
                k: v.public_dict() for k, v in self.material_lots.items()
                if scope != "materials" or not asset_filter
                or (v.material_id in MATERIAL_CATALOG and MATERIAL_CATALOG[v.material_id].asset_id == asset_filter)
            }
        if scope in ("all", "orders"):
            out["orders"] = {k: v.public_dict(scientific_mode=self.scientific_mode) for k, v in self.orders.items()}
        if scope in ("all", "specimens"):
            if specimen_id:
                sp = self.specimens.get(specimen_id)
                out["specimens"] = {specimen_id: sp.public_dict()} if sp else {}
            else:
                out["specimens"] = {k: v.public_dict() for k, v in self.specimens.items()}
        if scope in ("all", "lineage"):
            out["lineage"] = copy.deepcopy(self.lineage)
        if scope in ("all", "economics"):
            out["economics"] = self.economics_summary()
        if scope in ("all", "state_estimate"):
            out["state_estimate"] = self.estimate_current_state()
        return out

    def estimate_current_state(self) -> dict[str, Any]:
        """Layer 3 epistemic estimate of current factory conditions from public Layer 2 records ONLY.

        Uses ONLY public operational lineage, public facility observations, public specimen
        histories, elapsed factory clock time, and datasheet nominals. NEVER reads any hidden
        cell parameters, hidden instrument offsets, hidden lot/machine modifiers, or private
        ground-truth physical state variables.
        """

        now_min = float(self.factory_clock_min)
        feedstocks = default_feedstocks()

        # 1. Ambient T/RH from latest public G04/SH68 facility observation (else unmeasured nominal)
        est_amb_T = 22.0
        est_amb_RH = 50.0
        amb_T_unc = 3.0
        amb_RH_unc = 15.0
        amb_source = "unmeasured_nominal"
        amb_obs_min: float | None = None
        for ev in self.lineage:
            if ev["event_type"] == "oven_initial" and "room_C" in ev["details"]:
                est_amb_T = ev["details"]["room_C"]
                amb_T_unc = ev["details"]["U_K"]
                amb_source = "oven_initial_room_probe_RH_unmeasured"
                amb_obs_min = ev["t_min"]
                break
        for obs in reversed(self.facility_observations):
            if obs.get("instrument_id") in ("G04", "SH68"):
                rd = obs.get("readings") or {}
                if "ambient_temp_C" in rd and "ambient_rh_pct" in rd:
                    est_amb_T = float(rd["ambient_temp_C"])
                    est_amb_RH = float(rd["ambient_rh_pct"])
                    amb_T_unc = 0.5
                    amb_RH_unc = 2.5
                    amb_source = f"observed_{obs['instrument_id']}"
                    amb_obs_min = float(obs["t_min"])
                    break

        # 2. Oven residual thermal state from public lineage + nominal Newton cooling
        ovens_est: dict[str, Any] = {}
        # Match operations in order. Specimen history rounds times more coarsely
        # than lineage, so a timestamp alone cannot identify a particular run.
        oven_runs = defaultdict(deque)
        for oid in ("OV01", "SIM_UF30_B"):
            nominal = _oven_params(oid, NOMINAL_CELL_PARAMS)
            oven = dict(air=est_amb_T, sensor=est_amb_T, integral=0., heat_J=0., mode="Idle")
            prev_t = 0.
            last_run_t = last_sp = None
            initial = None
            run_count = 0
            for ev in self.lineage:
                if ev["machine_id"] != oid or ev["event_type"] not in ("heat_treat", "dry_feedstock", "oven_initial"):
                    continue
                det = ev["details"]
                if ev["event_type"] == "oven_initial":
                    initial = det
                    oven.update(air=det["initial_air_C"], sensor=det["display_C"])
                    prev_t = float(ev["t_min"])
                    continue
                steps = det.get("steps") or [{"setpoint_C": det["temp_C"], "minutes": det["hours"]*60}]
                duration = sum(float(step["minutes"]) for step in steps)
                end = float(det.get("t_min", ev["t_min"]))
                cool_oven(oven, est_amb_T, max(0., end-duration-prev_t)*60, nominal)
                if ev["event_type"] == "heat_treat" and ev["specimen_id"] is not None:
                    oven["initially_loaded"] = det.get("initially_loaded", False)
                    oven_runs[ev["specimen_id"], oid].append((end, oven.copy()))
                for _ in oven_intervals(oven, est_amb_T, nominal, steps, det.get("preheat_min",0.),
                                        det.get("flap_pct",0.), empty_chamber=det.get("empty_chamber", False)):
                    pass
                last_run_t = prev_t = end
                last_sp = float(steps[-1]["setpoint_C"])
                run_count += 1
            cool_oven(oven, est_amb_T, max(0.,now_min-prev_t)*60, nominal)
            air_est, sensor_est = oven["air"], oven["sensor"]
            above_amb = max(0.0, air_est - est_amb_T)
            unc_C = round(amb_T_unc + 0.12 * above_amb, 2) if run_count > 0 else round(amb_T_unc, 2)
            if initial and now_min == initial["t_min"]:
                unc_C = max(initial["U_K"], initial["display_U_K"])
            ovens_est[oid] = {
                "estimated_air_C": round(air_est, 3),
                "estimated_sensor_C": round(sensor_est, 3),
                "uncertainty_C": unc_C,
                "runs_observed": run_count,
                "last_setpoint_C": last_sp,
                "elapsed_since_last_run_min": round(now_min - last_run_t, 2) if last_run_t is not None else None,
                "basis": ("public_lineage_nominal_cooling" if run_count > 0 else
                          "recorded_start_nominal_cooling" if initial else "unheated_nominal"),
                **({"initial_observation": copy.deepcopy(initial)} if initial else {}),
            }

        # 3. Printer abrasive nozzle wear from public print_fdm & changeover lineage
        printers_est: dict[str, Any] = {}
        for pid in ("P01", "SH31", "SIM_QIDI_B"):
            wear_est = 0.0
            prints_since = 0
            mass_g_since = 0.0
            cur_nozzle = 0.6 if pid == "P01" else 0.4
            for ev in self.lineage:
                if ev.get("machine_id") != pid:
                    continue
                det = ev.get("details") or {}
                if ev.get("event_type") == "changeover_machine":
                    act = det.get("changeover_action")
                    if act in ("swap_nozzle", "replace_worn_nozzle"):
                        wear_est = 0.0
                        prints_since = 0
                        mass_g_since = 0.0
                        if det.get("nozzle_diameter_mm") is not None:
                            cur_nozzle = float(det["nozzle_diameter_mm"])
                elif ev.get("event_type") == "print_fdm":
                    sid = ev.get("specimen_id")
                    mat_id = self.specimens[sid].material_id if sid in self.specimens else det.get("material_id", "ABS-GF25")
                    fs = feedstocks.get(mat_id)
                    noz = float(det.get("active_nozzle_mm", cur_nozzle))
                    print_hrs = max(0.0, float(det.get("print_min", 0.0)) / 60.0)
                    rec = det.get("recipe") or {}
                    lh = float(rec.get("layer_height_mm", 0.28))
                    lw = float(rec.get("line_width_mm", max(0.45, 1.08 * noz)))
                    spd = float(rec.get("print_speed_mm_s", 80.0))
                    vflow = float(det.get("volumetric_flow_mm3_s", rec.get("volumetric_flow_mm3_s", spd * lh * lw)))
                    if fs is not None and print_hrs > 0.0:
                        hardness_factor = 0.25 if noz >= 0.55 else 1.0
                        abrasivity = 1.0 + 38.0 * fs.filler_wt_frac * (
                            1.2 if "glass" in fs.filler_type else (0.95 if "carbon" in fs.filler_type else 0.1)
                        )
                        wear_rate = 0.12 * abrasivity * hardness_factor * (vflow / 12.0)
                        wear_est += wear_rate * print_hrs
                    prints_since += 1
                    mass_g_since += float(det.get("material_g", 0.0))
            printers_est[pid] = {
                "active_nozzle_mm": self.equipment[pid].active_nozzle_mm,
                "estimated_nozzle_wear_um": round(wear_est, 4),
                "uncertainty_um": round(max(0.5, 0.30 * wear_est), 3),
                "prints_since_nozzle_change": prints_since,
                "material_g_since_nozzle_change": round(mass_g_since, 2),
                "basis": "public_lineage_nominal_wear" if prints_since > 0 else "unworn_nominal",
            }

        # 4. Material lot moisture from public dry_feedstock lineage + elapsed ambient RH equilibration
        lots_est: dict[str, Any] = {}
        for lid, lot in self.material_lots.items():
            mat_id = lot.material_id
            if mat_id not in ("PA6-CF20", "ABS-GF25", "ASA", "Conductive-PLA"):
                continue
            sat_init = 1.15 if mat_id == "PA6-CF20" else (0.35 if mat_id in ("ABS-GF25", "ASA") else 0.40)
            eq_open = (2.60 if mat_id == "PA6-CF20" else 0.40) * (est_amb_RH / 100.0) ** 1.15
            rate_m = 0.0012 if mat_id == "PA6-CF20" else 0.00025
            m_est = sat_init * (est_amb_RH / 100.0) ** 1.15 * 0.65
            prev_t = 0.0
            last_dry_t: float | None = None
            for ev in self.lineage:
                if ev.get("event_type") != "dry_feedstock" or lid not in (ev.get("lot_ids") or []):
                    continue
                ev_t = float(ev.get("t_min", 0.0))
                det = ev.get("details") or {}
                hrs = float(det.get("hours", 6.0))
                t_dry = float(det.get("temp_C", 60.0))
                dgeom = str(det.get("drying_geometry", "loose_coil"))
                dt_before = max(0.0, (ev_t - hrs * 60.0) - prev_t)
                if dt_before > 0.0:
                    m_est = m_est + (eq_open - m_est) * (1.0 - math.exp(-rate_m * dt_before))
                if mat_id in feedstocks:
                    m_est = _dry_moisture(feedstocks[mat_id], m_est, t_dry, hrs, dgeom, est_amb_RH, est_amb_T)
                last_dry_t = ev_t
                prev_t = ev_t
            dt_tail = max(0.0, now_min - prev_t)
            if dt_tail > 0.0:
                m_est = m_est + (eq_open - m_est) * (1.0 - math.exp(-rate_m * dt_tail))
            unc_m = round(max(0.04, (0.25 if amb_source == "unmeasured_nominal" else 0.15) * max(0.2, m_est)), 4)
            lots_est[lid] = {
                "material_id": mat_id,
                "estimated_moisture_wt_pct": round(m_est, 5),
                "uncertainty_wt_pct": unc_m,
                "last_dried_at_min": last_dry_t,
                "elapsed_since_last_dry_min": round(now_min - last_dry_t, 2) if last_dry_t is not None else None,
                "basis": "public_lineage_dry_and_equilibration" if last_dry_t is not None else "ambient_equilibration_nominal",
            }

        # 5. Active (non-shipped) specimen thermal, cure, and moisture estimates from public history
        specimens_est: dict[str, Any] = {}
        for sid, sp in self.specimens.items():
            if sp.status == "shipped":
                continue
            spec_props = MATERIAL_CATALOG[sp.material_id].properties
            k_nom = float(spec_props.get("k_W_mK", 0.24))
            rho_nom = float(spec_props.get("rho_kg_m3", 1180.0))
            cp_nom = float(spec_props.get("cp_J_kgK", 1350.0))
            n_cells = max(6, min(64, 2 * round(sp.geometry["thickness_mm"] / 1.0 / 2)))
            t_prof = [est_amb_T] * n_cells
            cure_est = 0.0
            mix_t: float | None = None
            has_coat = any(h.get("operation") == "mix_and_coat" for h in sp.history)
            resin_props: dict[str, Any] = {}
            if has_coat:
                resin_props = _coating_props(sp.history, self.material_lots)
            prev_t = float(sp.created_min)
            for h in sp.history:
                ht = float(h.get("t_min", prev_t))
                op_name = h.get("operation")
                if op_name == "oven_initial":
                    t_prof = [h["specimen_C"]] * n_cells
                    prev_t = ht
                elif op_name == "print_fdm":
                    rec = h.get("recipe") or {}
                    t_nom = 0.5 * (float(rec.get("bed_temp_C", 95.0)) + float(rec.get("chamber_temp_C", 55.0)))
                    t_prof = [t_nom] * n_cells
                    prev_t = ht
                elif op_name == "mix_and_coat":
                    cure_est = 0.05
                    mix_t = ht
                    prev_t = ht
                elif op_name == "heat_treat" and not h.get("oven_skipped") and h.get("steps"):
                    oid = h.get("machine_id", "OV01")
                    runs = oven_runs[sid, oid]
                    ht, start_oven = runs.popleft() if runs else (ht, None)
                    ov_dur = float(h.get("oven_min", sum(float(s["minutes"]) for s in h["steps"])))
                    dt_pre = max(0.0, (ht - ov_dur) - prev_t)
                    if dt_pre > 1e-9:
                        th_cool = simulate_thermal_step(
                            T_profile_C=t_prof, thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                            k_W_mK=k_nom, rho_kg_m3=rho_nom, cp_J_kgK=cp_nom,
                            ambient_C=est_amb_T, mode="bench", duration_min=dt_pre,
                            cell_params=NOMINAL_CELL_PARAMS,
                            material_state={"cure_fraction": cure_est, "cure_A_per_s": float(resin_props.get("cure_A_per_s", 0.0)), "cure_Ea_J_mol": float(resin_props.get("cure_Ea_J_mol", 56000.0)), "cure_order_n": float(resin_props.get("cure_order_n", 1.5))},
                        )
                        t_prof = th_cool["T_profile_C"]
                        cure_est = th_cool["cure_fraction"]
                    th_ht = simulate_thermal_step(
                        T_profile_C=t_prof, thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                        k_W_mK=k_nom, rho_kg_m3=rho_nom, cp_J_kgK=cp_nom,
                        ambient_C=est_amb_T, mode="oven", duration_min=ov_dur,
                        oven_steps=h["steps"], preheat_min=float(h.get("preheat_min", 0.0)),
                        fan_pct=float(h.get("fan_pct", 100.0)), flap_pct=float(h.get("flap_pct", 0.0)),
                        oven_state=start_oven, cell_params=_oven_params(oid, NOMINAL_CELL_PARAMS),
                        material_state={"cure_fraction": cure_est, "cure_A_per_s": float(resin_props.get("cure_A_per_s", 0.0)), "cure_Ea_J_mol": float(resin_props.get("cure_Ea_J_mol", 56000.0)), "cure_order_n": float(resin_props.get("cure_order_n", 1.5))},
                    )
                    t_prof = th_ht["T_profile_C"]
                    cure_est = th_ht["cure_fraction"]
                    prev_t = ht
            dt_tail = max(0.0, now_min - prev_t)
            if dt_tail > 1e-9 and (max(abs(x - est_amb_T) for x in t_prof) > 0.015 or (has_coat and cure_est < 0.995)):
                th_end = simulate_thermal_step(
                    T_profile_C=t_prof, thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                    k_W_mK=k_nom, rho_kg_m3=rho_nom, cp_J_kgK=cp_nom,
                    ambient_C=est_amb_T, mode="bench", duration_min=dt_tail,
                    cell_params=NOMINAL_CELL_PARAMS,
                    material_state={"cure_fraction": cure_est, "cure_A_per_s": float(resin_props.get("cure_A_per_s", 0.0)), "cure_Ea_J_mol": float(resin_props.get("cure_Ea_J_mol", 56000.0)), "cure_order_n": float(resin_props.get("cure_order_n", 1.5))},
                )
                t_prof = th_end["T_profile_C"]
                cure_est = th_end["cure_fraction"]
            lot0_m = lots_est.get(sp.lot_ids[0], {}).get("estimated_moisture_wt_pct", 0.0) if sp.lot_ids else 0.0
            last_mod_t = max(
                (float(h.get("t_min", 0.0)) for h in sp.history
                 if h.get("operation") in ("print_fdm", "heat_treat", "rework_specimen", "assemble_stack", "wind_coil", "mix_and_coat", "sps_sinter")
                 and not h.get("oven_skipped")),
                default=0.0,
            )
            # Keep only observations made since the relevant physical change.
            # Operation times in the public history round to 0.01 min.
            last_build = max((h["t_min"] for h in sp.history if h.get("operation") in
                              ("print_fdm", "mix_and_coat", "rework_specimen", "assemble_stack", "wind_coil", "sps_sinter")), default=0.)
            observed = {}
            for m in sp.measurements:
                instrument = m["instrument_id"]
                cutoff = last_build if instrument in ("B01", "SH17") else last_mod_t
                if round(m["t_min"], 2) < cutoff:
                    continue
                reading = m["readings"]
                if instrument == "X03":
                    observed["warp_deflection_mm"] = reading["warp_deflection_mm"]
                elif instrument in ("B01", "SH17"):
                    observed["mass_g"] = reading["mass_g"]
                    if "bulk_density_kg_m3" in reading:
                        observed["rho_eff_kg_m3"] = reading["bulk_density_kg_m3"]
                        observed["void_fraction"] = reading["apparent_void_fraction"]
                elif instrument == "F02":
                    dims = [reading[k] for k in ("length_mm", "width_mm", "height_mm")]
                    if min(dims) > 0 and max(dims) < 150:
                        observed["actual_dims_mm"] = dims
            specimens_est[sid] = {
                "estimated_surface_C": round(float(t_prof[-1]), 3),
                "estimated_interior_C": round(float(0.5 * (t_prof[n_cells // 2 - 1] + t_prof[n_cells // 2])), 3),
                "estimated_T_profile_C": [round(float(x), 3) for x in t_prof],
                "estimated_cure_fraction": round(cure_est, 5) if has_coat else 0.0,
                "estimated_moisture_wt_pct": round(float(lot0_m), 5),
                "estimated_warp_deflection_mm": observed.get("warp_deflection_mm"),
                "observed_properties": observed,
                "pot_life_elapsed_min": round(now_min - mix_t, 2) if mix_t is not None else None,
            }

        # 6. Public calibration reference checks
        cal_checks = [
            obs for obs in self.facility_observations
            if obs.get("target_id") in ("CAL_ICE", "G05", "G07", "G08_REFS", "X18", "X19")
        ][-10:]

        return {
            "epistemic_layer": "estimated_current_state_from_public_records",
            "hidden_truth_accessed": False,
            "factory_clock_min": round(now_min, 2),
            "ambient": {
                "estimated_temp_C": round(est_amb_T, 2),
                "estimated_rh_pct": round(est_amb_RH, 2),
                "temp_uncertainty_C": amb_T_unc,
                "rh_uncertainty_pct": amb_RH_unc,
                "observed_at_min": amb_obs_min,
                "source": amb_source,
            },
            "ovens": ovens_est,
            "printers": printers_est,
            "material_lots": lots_est,
            "specimens": specimens_est,
            "calibration_checks": cal_checks,
            "assumptions": [
                "Oven cooldown uses nominal C=16000 J/K, G=4.0 W/K (tau=66.7 min), and 16% door loss.",
                "Nozzle wear uses nominal datasheet fiber abrasivity integrated over public print_fdm lineage since last nozzle change.",
                "Lot moisture uses nominal Fickian drying and open-room equilibration at estimated ambient RH.",
                "Hidden lot modifiers, hidden oven spatial gradient/h_oven, and uncalibrated probe biases are NOT known without physical characterization.",
            ],
        }

    # ------------------------------------------------------------------
    # Action 2: create_specimen
    # ------------------------------------------------------------------
    def create_specimen(
        self,
        *,
        kind: str,
        material_id: str,
        lot_id: str | None = None,
        geometry: dict[str, Any] | None = None,
        geometry_file: Path | None = None,
        assigned_order_id: str | None = None,
        initial_state: dict[str, Any] | None = None,
        specimen_id: str | None = None,
    ) -> dict[str, Any]:
        if material_id not in MATERIAL_CATALOG:
            raise ValueError(f"Unknown material_id: {material_id!r}")
        if lot_id is None:
            lot_id = next((lid for lid, l in self.material_lots.items() if l.material_id == material_id), None)
        if lot_id not in self.material_lots:
            raise ValueError(f"Unknown lot_id: {lot_id!r}")
        lot = self.material_lots[lot_id]
        if lot.material_id != material_id:
            raise ValueError(f"Lot {lot_id} is {lot.material_id}, not {material_id}")

        geom = load_geometry(geometry, file_path=geometry_file)
        spec_props = MATERIAL_CATALOG[material_id].properties
        amb_T = float(self.ambient["temp_C"])
        n_cells = max(6, min(64, 2 * round(geom["thickness_mm"] / 1.0 / 2)))
        state: dict[str, Any] = {
            "surface_C": amb_T,
            "interior_C": amb_T,
            "T_profile_C": [amb_T] * n_cells,
            "k_eff_W_mK": float(spec_props.get("k_W_mK", 0.24)) * float(lot.hidden_modifiers.get("k_factor", 1.0)),
            "rho_solid_kg_m3": float(spec_props.get("rho_kg_m3", 1180.0)),
            "rho_eff_kg_m3": float(spec_props.get("rho_kg_m3", 1180.0)),
            "cp_J_kgK": float(spec_props.get("cp_J_kgK", 1350.0)),
            "Tg_C": float(spec_props.get("Tg_C", 660.0 if MATERIAL_CATALOG[material_id].family in ("metal", "metal_plate", "magnetic_core", "magnet") else 102.0)) + float(lot.hidden_modifiers.get("Tg_shift_C", 0.0)),
            "surface_emissivity": float(spec_props.get("emissivity", spec_props.get("emissivity_bare", 0.94))),
            "mass_g": round(geom["volume_mm3"] * 1e-9 * float(spec_props.get("rho_kg_m3", 1180.0)) * 1e3, 3),
            "actual_dims_mm": [geom["length_mm"], geom["width_mm"], geom["height_mm"]],
            "void_fraction": None,
            "warp_deflection_mm": None,
            "residual_stress_frac": 0.0,
            "moisture_wt_pct": lot.moisture_wt_pct,
            "cure_fraction": 0.0,
            "compliance_mm_per_100N": float(spec_props.get("compliance_mm_per_100N", 0.0)),
        }
        if initial_state:
            _apply_state(state, initial_state, geom)
            if "air_gap_mm" in initial_state:
                state["imported_gap_mm"] = state["air_gap_mm"]

        if specimen_id is not None and (not isinstance(specimen_id, str) or not specimen_id.strip()
                                        or specimen_id in REFERENCE_STANDARDS or specimen_id in EQUIPMENT_CATALOG):
            raise ValueError("Use a nonempty specimen ID distinct from equipment and references")
        sid = specimen_id or self._next_id("SPEC")
        if sid in self.specimens:
            raise ValueError(f"Duplicate specimen_id {sid!r}")
        is_preexisting = bool(initial_state)
        sp = Specimen(
            specimen_id=sid,
            kind=kind,
            material_id=material_id,
            lot_ids=[lot_id],
            geometry=geom,
            location="bench",
            status="wip" if is_preexisting else "raw_blank",
            manufactured=is_preexisting,
            assigned_order_id=assigned_order_id,
            created_min=self.factory_clock_min,
            state=state,
        )
        self.specimens[sid] = sp
        self._record_lineage("create_specimen", specimen_id=sid, lot_ids=[lot_id], order_id=assigned_order_id, details={"kind": kind, "material_id": material_id, "geometry_id": geom["geometry_id"], "imported_assumptions": is_preexisting})
        return {"status": "ok", "specimen": sp.public_dict()}

    # ------------------------------------------------------------------
    # Action 3: run_operation
    # ------------------------------------------------------------------
    def _machine_config_for(self, machine_id: str) -> MachineConfig:
        eq = self.equipment[machine_id]
        base = default_qidi_plus5(nozzle_diameter_mm=eq.active_nozzle_mm)
        if machine_id == "SIM_QIDI_B":
            return MachineConfig(
                machine_id="SIM_QIDI_B",
                kinematics="corexy",
                nozzle_diameter_mm=eq.active_nozzle_mm,
                max_nozzle_temp_C=320.0,
                max_bed_temp_C=110.0,
                max_chamber_temp_C=35.0,
                max_accel_mm_s2=12000.0,
                max_vel_mm_s=350.0,
                bed_mesh_ptp_mm=0.95,
                has_active_chamber=False,
                has_box_feed=False,
                firmware_scaled_max_nozzle_temp_C=320.0,
                firmware_scaled_max_bed_temp_C=110.0,
                firmware_scaled_max_chamber_temp_C=35.0,
            )
        if machine_id == "SH31":
            return MachineConfig(
                machine_id="SH31",
                kinematics="bedslinger",
                nozzle_diameter_mm=eq.active_nozzle_mm,
                max_nozzle_temp_C=300.0,
                max_bed_temp_C=80.0,
                max_chamber_temp_C=28.0,
                max_accel_mm_s2=10000.0,
                max_vel_mm_s=300.0,
                bed_mesh_ptp_mm=0.35,
                has_active_chamber=False,
                has_box_feed=False,
                firmware_scaled_max_nozzle_temp_C=300.0,
                firmware_scaled_max_bed_temp_C=80.0,
                firmware_scaled_max_chamber_temp_C=28.0,
            )
        # Apply P03 Box connection if active
        box_online = self.equipment["P03"].status == "available" and self.equipment["P03"].extra.get("paired", True)
        return MachineConfig(**{**asdict(base), "machine_id": machine_id, "has_box_feed": box_online})

    def _wind(self, sp, params, *, rework=False):
        """Debit actual lots once. Removed turns become scrap, never new stock."""
        state = sp.state
        if rework != ("turns_primary" in state):
            raise ValueError("Use wind_coil on a blank and adjust_turns on an existing winding")
        if "coupling_k" in params and (rework or params["coupling_k"] != 0.95):
            raise ValueError("coupling_k is an assumption for what-if specimen_overrides, not an operator setting")
        allowed = {"specimen_id", "turns_primary", "turns_secondary", "machine_id", "asset_id"}
        if rework:
            allowed |= {"rework_action", "material_usd"}
        else:
            allowed |= {"core_material", "core_lot_id", "wire_material", "wire_lot_id",
                        "solder_temp_C", "iron_temp_C", "air_gap_mm", "coupling_k"}
        if params.keys() - allowed:
            raise ValueError(f"Unsupported winding fields {sorted(params.keys() - allowed)}")
        old_p, old_s = state.get("turns_primary", 0), state.get("turns_secondary", 0)
        p = params.get("turns_primary", old_p if rework else 20)
        s = params.get("turns_secondary", old_s)
        if type(p) is not int or type(s) is not int or p < 1 or s < 0:
            raise ValueError("Use integer turns, positive primary and nonnegative secondary")
        if rework and (old_p, old_s) == (p, s):
            raise ValueError("Specify at least one changed turn count")

        if not rework and "iron_temp_C" in params and "solder_temp_C" in params and params["iron_temp_C"] != params["solder_temp_C"]:
            raise ValueError("Conflicting solder temperature")
        src = state if rework else params
        # Winding replaces the blank's mass and lot list. A print would lose its lineage.
        if not rework and any(h.get("operation") == "print_fdm" for h in sp.history):
            raise ValueError("Wind a separate coil blank. Printed formers and moving inserts are unsupported.")
        core = src.get("core_material", sp.material_id)
        wire = src.get("wire_material", "Cu_24AWG")
        core_id = src.get("core_lot_id", sp.lot_ids[0] if sp.material_id == core else f"LOT-{core}-01")
        wire_id = src.get("wire_lot_id", f"LOT-{wire}-01")
        copper = self.material_lots.get(wire_id)
        if not copper or copper.material_id != wire or MATERIAL_CATALOG[wire].family != "conductor_wire" or copper.unit != "m":
            raise ValueError("Choose a matching wire lot measured in metres")
        if core == "air":
            if src.get("core_lot_id") is not None:
                raise ValueError("Air cores take no core lot")
            toroid, core_id, props = None, None, {}
        else:
            toroid = self.material_lots.get(core_id)
            if not toroid or toroid.material_id != core or MATERIAL_CATALOG[core].family != "soft_magnetic_core" or toroid.unit != "piece":
                raise ValueError("Choose a matching magnetic core lot")
            props = MATERIAL_CATALOG[core].properties
        length = winding_length_m(props, max(p-old_p, 0) + max(s-old_s, 0))
        gap = _gap_setting(src.get("air_gap_mm", 0.))
        if length > copper.qty_remaining or (toroid and not rework and toroid.qty_remaining < 1):
            raise ValueError("Insufficient wire or core stock")
        cost = length * copper.cost_per_unit_usd
        if not rework:
            iron = float(src.get("solder_temp_C", src.get("iron_temp_C", 340.)))
            if toroid:
                toroid.qty_remaining -= 1
                cost += toroid.cost_per_unit_usd
            state.update(core_material=core, core_lot_id=core_id, wire_material=wire,
                         wire_lot_id=wire_id, coupling_k=0.95, air_gap_mm=gap,
                         lot_mu_factor=toroid.hidden_modifiers.get("mu_factor", 1.) if toroid else 1.,
                         solder_contact_ohm=0.012 if 310 <= iron <= 380 else 0.14)
            sp.lot_ids = [core_id, wire_id] if core_id else [wire_id]
        copper.qty_remaining -= length
        state.update(turns_primary=p, turns_secondary=s)
        state["mass_g"] = _winding_mass_g(state)
        return {"turns_primary": p, "turns_secondary": s, "wire_added_m": length,
                "core_lot_id": core_id, "wire_lot_id": wire_id}, cost

    def _clamp_stack(self, state, force):
        state["clamp_force_N"] = force
        if state.get("layers") or state.get("heater_R_ohm"):
            # Provisional remount scatter, shared by contacts until disturbed.
            # A branch keeps the investigator's estimate or the nominal median.
            if not getattr(self, "_hypothetical", False):
                state["contact_multiplier"] = float(self.rng.lognormal(0., .20))
            state.pop("tmp117", None)

    def run_operation(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
        """Execute one modular physical/operational step on an existing specimen, lot, or machine."""
        op = operation.strip()
        target = self.specimens.get(str(params.get("specimen_id", "")))
        if target and target.status == "incorporated":
            raise ValueError(f"Component is part of {target.location}, operate on the assembly")
        if target and target.state.get("component_ids") and (
            op in ("print_fdm", "mix_and_coat", "sps_sinter", "wind_coil")
            or (op == "assemble_stack" and "layers" in params)
            or (op == "rework_specimen" and params.get("rework_action") == "swap_interface")
        ):
            raise ValueError("Changing the composition of an incorporated stack is unsupported")

        # --- print_fdm ---
        if op == "print_fdm":
            valid_recipe_keys = {
                "nozzle_temp_C", "bed_temp_C", "chamber_temp_C", "print_speed_mm_s",
                "volumetric_flow_mm3_s", "accel_mm_s2", "layer_height_mm", "first_layer_height_mm",
                "line_width_mm", "part_cooling_fan_frac", "aux_fan_frac", "chamber_circ_fan_frac",
                "pressure_advance_s", "adhesion_aid", "feed_path", "pre_dry_hours", "pre_dry_temp_C",
            }
            valid_meta_keys = {"specimen_id", "machine_id", "asset_id", "recipe", "drying_geometry", "nozzle_diameter_mm", "rotation_deg"}
            recipe = dict(params.get("recipe") or {})
            unknown_keys = []
            for k, v in params.items():
                if k in valid_recipe_keys:
                    if k in recipe and recipe[k] != v:
                        raise ValueError(f"Conflicting print recipe for {k}")
                    recipe[k] = v
                elif k not in valid_meta_keys:
                    unknown_keys.append(k)
            bad_recipe_keys = [k for k in recipe if k not in valid_recipe_keys]
            # Zero/default values remain valid in serialized legacy print recipes.
            if (float(recipe.get("pre_dry_hours", 0)) != 0 or float(recipe.get("pre_dry_temp_C", 25)) != 25
                    or params.get("drying_geometry", "loose_coil") != "loose_coil"):
                raise ValueError("Use dry_feedstock with the lot_id, machine_id, hours, temp_C and drying_geometry before printing")
            if unknown_keys or bad_recipe_keys:
                raise ValueError(
                    f"Unrecognized print_fdm parameter(s): {sorted(unknown_keys + bad_recipe_keys)}. "
                    f"Valid recipe keys: {sorted(valid_recipe_keys)}"
                )
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            if sp.status == "scrapped":
                return {"status": "rejected", "reason": f"Specimen {sid} is scrapped; create a new specimen for a new print"}
            if any(h.get("operation") == "print_fdm" for h in sp.history):
                return {"status": "rejected", "reason": f"Specimen {sid} has already been printed; create a new specimen instead of re-printing over an existing part"}
            machine_id = str(_setting(params, "machine_id", "asset_id", "P01"))
            machine = EQUIPMENT_CATALOG.get(machine_id)
            if machine is None or "print_fdm" not in machine.capabilities:
                raise ValueError(f"Machine {machine_id!r} cannot execute print_fdm")
            eq = self.equipment[machine_id]
            if eq.status != "available":
                return {"status": "blocked", "reason": f"Machine {machine_id} status is {eq.status}"}
            angle = float(params.get("rotation_deg", 0))
            extent = fdm_build_extent_mm(sp.geometry, angle)
            volume = machine.limits["build_volume_mm"]
            if any(size > limit + 1e-9 for size, limit in zip(extent, volume, strict=True)):
                raise ValueError(
                    f"Design bounds {extent} mm at rotation_deg={angle:g} exceed "
                    f"{machine_id} build volume {volume} mm"
                )
            layout = {"rotation_deg": angle, "build_extent_mm": [round(v, 4) for v in extent]} if "rotation_deg" in params else {}
            lot = self.material_lots[sp.lot_ids[0]]
            if "adhesion_aid" in recipe and isinstance(recipe["adhesion_aid"], str):
                aid_norm = recipe["adhesion_aid"].strip().lower()
                if aid_norm in ("bare_pei", "bare", "pei", "dry"):
                    aid_norm = "none"
                recipe["adhesion_aid"] = aid_norm
            if "nozzle_diameter_mm" in params and not math.isclose(float(params["nozzle_diameter_mm"]), eq.active_nozzle_mm, abs_tol=1e-6):
                raise ValueError(
                    f"Machine {machine_id} currently has {eq.active_nozzle_mm} mm nozzle installed; "
                    f"use changeover_machine(swap_nozzle) before printing with {params['nozzle_diameter_mm']} mm."
                )
            mcfg = replace(self._machine_config_for(machine_id), power_circuit_limit_W=self.ambient["circuit_limit_W"])
            res = simulate_fdm_print(
                machine_cfg=mcfg,
                material_id=sp.material_id,
                recipe_dict=recipe,
                geometry=sp.geometry,
                ambient_temp_C=self.ambient["temp_C"],
                ambient_rh_pct=self.ambient["rh_pct"],
                co_located_load_W=self.ambient["co_located_load_W"],
                nozzle_wear_um=eq.nozzle_wear_um,
                lot_modifiers=lot.hidden_modifiers,
                machine_modifiers={"debond_k_loss": self.hidden_cell_params["debond_k_loss"]} | eq.hidden_machine_modifiers,
                drying_geometry=str(params.get("drying_geometry", "loose_coil")),
                lot_moisture_wt_pct=lot.moisture_wt_pct,
            )
            # Public consumption is a dense-volume estimate. The hidden
            # retained mass belongs only to the specimen and balance.
            feed_g = res["nominal_feed_g"]
            if feed_g > lot.qty_remaining * 1000:
                return {"status": "rejected", "reason": "Insufficient filament for estimated feed"}
            kg_used = feed_g / 1000.0
            lot.qty_remaining = max(0.0, lot.qty_remaining - kg_used)
            mg_map = self.economics.setdefault("material_g_by_lot", {})
            mg_map[lot.lot_id] = round(mg_map.get(lot.lot_id, 0.0) + feed_g, 3)
            eq.nozzle_wear_um += res["wear_delta_um"]
            eq.thermal_cycles += 1
            eq.active_material_id = sp.material_id
            costs = self._charge(
                asset_id=machine_id,
                machine_min=res["print_min"] + 5.0,
                operator_min=6.0,
                material_usd=kg_used * lot.cost_per_unit_usd,
                exclude_specimens={sid},
            )
            sp.state.pop("last_thermal_trace", None)
            sp.state.pop("last_g03_trace", None)
            sp.state.pop("last_stack_transient", None)
            sp.state.pop("node_temps_C", None)
            sp.state.pop("tmp117", None)
            sp.location = "bench"  # immediate removal after printing
            sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            sp.state.update(
                {
                    "print_feasible": res["feasible"],
                    "print_failure_modes": res["failure_modes"],
                    "void_fraction": res["void_fraction"],
                    "bulk_void_fraction": res["bulk_void_fraction"],
                    "steam_void_fraction": res["steam_void_fraction"],
                    "interlayer_weld_strength_frac": res["interlayer_weld_strength_frac"],
                    "interface_debond_fraction": res["interface_debond_fraction"],
                    "warp_deflection_mm": res["warp_deflection_mm"],
                    "residual_stress_frac": res["residual_stress_frac"],
                    "adhesion_margin_ratio": res["adhesion_margin_ratio"],
                    "moisture_wt_pct": res["moisture_wt_pct"],
                    "k_eff_W_mK": res["k_eff_W_mK"],
                    "rho_eff_kg_m3": res["rho_eff_kg_m3"],
                    "cp_J_kgK": res["cp_J_kgK"],
                    "Tg_C": res["Tg_C"],
                    "T_profile_C": res["T_profile_C"],
                    "surface_C": res["T_profile_C"][-1],
                    "interior_C": res["T_profile_C"][len(res["T_profile_C"]) // 2],
                    "mass_g": res["material_g"],
                    "actual_dims_mm": res["actual_dims_mm"],
                    "line_width_mm": res["eff_line_width_mm"],
                }
            )
            if not res["feasible"]:
                sp.status = "scrapped"
                self.economics["scrap_cost_usd"] += costs["total_usd"]
            op_rec = {
                "operation": "print_fdm",
                "machine_id": machine_id,
                **layout,
                "active_nozzle_mm": eq.active_nozzle_mm,
                "t_min": round(self.factory_clock_min, 2),
                "recipe": recipe,
                "volumetric_flow_mm3_s": res["volumetric_flow_mm3_s"],
                "outcome": "made" if res["feasible"] else "print_failed",
                "printer_message": "; ".join(res["failure_modes"]) if not res["feasible"] else "print complete",
                "print_min": res["print_min"],
                "material_g": feed_g,
                "material_basis": "nominal dense feed estimate, excludes purge and supports",
                "costs": costs,
            }
            sp.history.append(op_rec)
            self._record_lineage("print_fdm", specimen_id=sid, machine_id=machine_id, lot_ids=sp.lot_ids, order_id=sp.assigned_order_id, details=op_rec)
            # Public response reveals printer telemetry/outcome ONLY (NOT hidden void/debond/warp, measure those!)
            return {
                "status": "ok",
                "specimen_id": sid,
                "operation": "print_fdm",
                "machine_id": machine_id,
                **layout,
                "outcome": op_rec["outcome"],
                "printer_message": op_rec["printer_message"],
                "print_min": res["print_min"],
                "material_g": feed_g,
                "material_basis": "nominal dense feed estimate, excludes purge and supports",
                "peak_power_W": res["peak_power_W"],
                "applied_recipe": {k: v for k, v in res["resolved_recipe"].items() if k in valid_recipe_keys},
                "active_nozzle_mm": eq.active_nozzle_mm,
                "costs": costs,
                "note": "Printer telemetry confirms print completion/stall only; inspect specimen with instruments to establish dimensions, warp, density, or internal quality.",
            }

        # --- dry_feedstock ---
        if op == "dry_feedstock":
            bad_dry = sorted(k for k in params if k not in ("lot_id", "machine_id", "asset_id", "temp_C", "dry_temp_C", "hours", "dry_hours", "drying_geometry"))
            if bad_dry:
                raise ValueError(f"Unrecognized dry_feedstock parameter(s): {bad_dry}")
            lot_id = str(params["lot_id"])
            lot = self.material_lots[lot_id]
            machine_id = str(_setting(params, "machine_id", "asset_id", "P03"))
            if machine_id not in ("P03", "OV01", "SIM_UF30_B"):
                raise ValueError(f"Machine {machine_id!r} cannot dry feedstock")
            temp_C = float(_setting(params, "temp_C", "dry_temp_C", 60.0))
            hours = float(_setting(params, "hours", "dry_hours", 6.0))
            if not math.isfinite(hours) or hours <= 0 or not 0 < temp_C <= 300:
                raise ValueError("Unsupported drying time or temperature")
            if machine_id == "P03" and temp_C > 65.0:
                raise ValueError("QIDI Box P03 maximum drying temperature is 65 C")
            oven = machine_id in ("OV01", "SIM_UF30_B")
            if oven:
                _validate_oven_setpoint(machine_id, temp_C, self.ambient["temp_C"])

            feedstocks = default_feedstocks()
            if lot.material_id not in feedstocks:
                raise ValueError(f"Material {lot.material_id} does not use polymer moisture drying")
            dgeom = str(params.get("drying_geometry", "loose_coil"))
            if dgeom not in ("loose_coil", "wound_spool"):
                raise ValueError(f"Unsupported drying_geometry {dgeom!r}; use 'loose_coil' or 'wound_spool'")
            after = _dry_moisture(feedstocks[lot.material_id], lot.moisture_wt_pct, temp_C, hours, dgeom,
                                  self.ambient["rh_pct"], self.ambient["temp_C"])
            eq = self.equipment[machine_id]
            if eq.status in ("held", "offline"):
                return {"status":"blocked", "reason":f"{machine_id} is {eq.status}"}
            if oven:
                cell_p = _oven_params(machine_id, self.hidden_cell_params) | eq.hidden_machine_modifiers
                for _ in oven_intervals(eq.extra, self.ambient["temp_C"], cell_p,
                                        [{"setpoint_C":temp_C, "minutes":hours*60}]):
                    pass
                eq.thermal_cycles += 1
            costs = self._charge(asset_id=machine_id, machine_min=hours*60., operator_min=5.,
                                 active_drying_lots={lot_id}, active_ovens={machine_id} if oven else set())
            lot.moisture_wt_pct = round(after, 5)
            self._record_lineage("dry_feedstock", machine_id=machine_id, lot_ids=[lot_id], details={"temp_C": temp_C, "hours": hours, "drying_geometry": dgeom, "costs": costs})
            return {"status": "ok", "operation": "dry_feedstock", "lot_id": lot_id, "machine_id": machine_id, "temp_C": temp_C, "hours": hours, "drying_geometry": dgeom, "costs": costs}

        # --- wait_queue ---
        if op == "wait_queue":
            bad_wq = sorted(k for k in params if k not in ("specimen_id", "minutes"))
            if bad_wq:
                raise ValueError(f"Unrecognized wait_queue parameter(s): {bad_wq}")
            sid = str(params["specimen_id"]) if params.get("specimen_id") else None
            minutes = float(params.get("minutes", 10.0))
            if not math.isfinite(minutes) or minutes < 0:
                raise ValueError("wait_queue minutes must be finite and nonnegative")
            if sid is not None:
                sp = self.specimens[sid]
                if sp.status == "shipped":
                    return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
                sp.location = "bench"
                sp.state.pop("last_bench_cooling_trace", None)
            # Advance EVERY bench specimen, idle oven, and open lot identically over `minutes`
            self._advance_passive_physics(minutes, recording=sid)
            op_rec = {"operation": "wait_queue", "minutes": minutes, "t_min": round(self.factory_clock_min, 2)}
            if sid is not None:
                sp = self.specimens[sid]
                if minutes:
                    trace = sp.state.pop("last_bench_cooling_trace", None)
                    if not trace:  # equilibrated specimen
                        trace = simulate_thermal_step(
                            T_profile_C=sp.state["T_profile_C"], thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                            k_W_mK=sp.state["k_eff_W_mK"], rho_kg_m3=sp.state["rho_eff_kg_m3"],
                            cp_J_kgK=sp.state["cp_J_kgK"], ambient_C=self.ambient["temp_C"],
                            mode="bench", duration_min=minutes, cell_params=self.hidden_cell_params,
                            sample_interval_s=max(12., minutes / 120),
                        )["trace"]
                    self._store_trace(sp, trace, minutes, "wait_queue")
                sp.history.append(op_rec)
            self._record_lineage("wait_queue", specimen_id=sid, details=op_rec)
            return {"status": "ok", "specimen_id": sid, "operation": "wait_queue", "minutes": minutes, "factory_clock_min": round(self.factory_clock_min, 2)}

        # --- heat_treat (OPTIONAL oven processing: 0..N steps!) ---
        if op == "heat_treat":
            acquisition = {"probes", "attachment", "probe_locations_mm", "sample_period_s", "sample_times_s"}
            bad_ht = sorted(params.keys() - acquisition - {
                "specimen_id", "machine_id", "asset_id", "steps", "preheat_min",
                "fan_pct", "flap_pct", "empty_chamber",
            })
            if bad_ht:
                raise ValueError(f"Unrecognized heat_treat parameter(s): {bad_ht}")
            empty = params.get("empty_chamber", False)
            if not isinstance(empty, bool) or empty == ("specimen_id" in params):
                raise ValueError("Specify specimen_id or empty_chamber=true, exclusively")
            sid = None if empty else str(params["specimen_id"])
            sp = None if empty else self.specimens[sid]
            if sp and sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            if sp and sp.status == "scrapped":
                return {"status": "rejected", "reason": f"Specimen {sid} is scrapped and cannot be heat-treated"}
            machine_id = str(_setting(params, "machine_id", "asset_id", "OV01"))
            if machine_id not in ("OV01", "SIM_UF30_B"):
                raise ValueError(f"Machine {machine_id!r} cannot run heat_treat")
            eq = self.equipment[machine_id]
            if eq.status in ("held", "offline"):
                return {"status": "blocked", "reason": f"Oven {machine_id} status is {eq.status}"}
            steps = copy.deepcopy(params.get("steps", []))
            if not isinstance(steps, list):
                raise ValueError("heat_treat steps must be a list (may be empty to skip oven)")
            preheat_min = float(params.get("preheat_min", 0.0))
            fan_pct = float(params.get("fan_pct", 100.0))
            flap_pct = float(params.get("flap_pct", 0.0))
            if not math.isfinite(preheat_min) or preheat_min < 0:
                raise ValueError("Invalid preheat duration")
            if empty and preheat_min:
                raise ValueError("Empty programs have no separate load time")
            if not steps and (empty or preheat_min or (acquisition | {"fan_pct", "flap_pct"}) & params.keys()):
                raise ValueError("Oven settings require a nonempty program")
            if not steps:
                # Explicitly allow 0 oven steps cleanly!
                op_rec = {"operation": "heat_treat", "machine_id": machine_id, "oven_skipped": True, "oven_min": 0.0, "t_min": round(self.factory_clock_min, 2)}
                sp.history.append(op_rec)
                self._record_lineage("heat_treat_skipped", specimen_id=sid, machine_id=machine_id, details=op_rec)
                return {"status": "ok", "specimen_id": sid, "operation": "heat_treat", "oven_skipped": True, "oven_min": 0.0}

            limits = EQUIPMENT_CATALOG[machine_id].limits
            if sp and "interior_dims_mm" in limits:
                # Single-shelf model, allowing axis permutations of the design envelope.
                width, height, depth = limits["interior_dims_mm"]
                room = sorted((width, height, limits.get("usable_depth_mm", depth)))
                part = sorted(sp.geometry[k] for k in ("length_mm", "width_mm", "height_mm"))
                if any(a > b for a, b in zip(part, room, strict=True)):
                    raise ValueError(f"Specimen does not fit {machine_id} in any axis-aligned orientation")
                # Use the public design volume and catalog density. A shelf
                # limit must not provide an oracle for hidden retained mass.
                density = MATERIAL_CATALOG[sp.material_id].properties.get("rho_kg_m3")
                if density is not None and "max_load_per_shelf_kg" in limits:
                    load_kg = sp.geometry["volume_mm3"] * 1e-9 * density
                    if load_kg > limits["max_load_per_shelf_kg"]:
                        raise ValueError(f"Nominal design load exceeds the {machine_id} single-shelf limit")

            for st in steps:
                if not isinstance(st, dict):
                    raise ValueError("Each heat_treat step must be a dict with 'setpoint_C' and 'minutes'")
                bad_st = sorted(k for k in st if k not in ("setpoint_C", "minutes"))
                if bad_st:
                    raise ValueError(f"Unrecognized heat_treat step key(s): {bad_st}; valid keys: ['setpoint_C', 'minutes']")
                if not math.isfinite(float(st["minutes"])) or float(st["minutes"]) <= 0:
                    raise ValueError("Each heat_treat duration must be positive and finite")
                _validate_oven_setpoint(machine_id, float(st["setpoint_C"]), self.ambient["temp_C"])
            if not (0.0 <= fan_pct <= 100.0) or not math.isclose(fan_pct % 10.0, 0.0, abs_tol=1e-6):
                raise ValueError("UF30 fan_pct must be 0 to 100 in 10% increments (D53179)")
            if not (0.0 <= flap_pct <= 100.0) or not math.isclose(flap_pct % 10.0, 0.0, abs_tol=1e-6):
                raise ValueError("UF30 flap_pct must be 0 to 100 in 10% increments (D53179)")

            minutes = sum(float(st["minutes"]) for st in steps)
            if preheat_min >= minutes:
                raise ValueError("Preheat must leave time in the program for the specimen")
            period = params.get("sample_period_s", 12.)
            times = params.get("sample_times_s")
            if "sample_times_s" in params and times is None:
                raise ValueError("Provide a list of sample_times_s or omit the field")
            if type(period) not in (int, float) or not 0.1 <= period <= 60:
                raise ValueError("UF30 sample_period_s must be between 0.1 and 60 seconds")

            from .instruments import oven_probe_setup

            setup = oven_probe_setup(params, sp, machine_id)
            cell_p = _oven_params(machine_id, self.hidden_cell_params) | eq.hidden_machine_modifiers
            oven_start = {k: v for k, v in eq.extra.items() if k != "last_g03_trace"}
            # Only a direct continuation of the captured, loaded start avoids
            # the usual door opening. A preheat implies a separate insertion.
            initially_loaded = bool(
                sp and not preheat_min and sp.history and sp.history[-1]["operation"] == "oven_initial"
                and sp.history[-1]["machine_id"] == machine_id
                and sp.history[-1]["t_min"] == self.factory_clock_min
            )
            if empty:
                th = simulate_empty_oven(oven_start, self.ambient["temp_C"], cell_p, steps, flap_pct, period, times)
            else:
                mstate = dict(sp.state)
                # If magnets are co-mounted on this specimen, track their T_max
                if sp.state.get("magnets"):
                    mstate["magnet_T_max_C"] = min(float(m.get("T_max_C", 80.0)) for m in sp.state["magnets"])

                th = simulate_thermal_step(
                    T_profile_C=sp.state["T_profile_C"],
                    thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                    k_W_mK=sp.state["k_eff_W_mK"],
                    rho_kg_m3=sp.state["rho_eff_kg_m3"],
                    cp_J_kgK=sp.state["cp_J_kgK"],
                    ambient_C=self.ambient["temp_C"],
                    mode="oven",
                    duration_min=minutes,
                    oven_steps=steps,
                    preheat_min=preheat_min,
                    fan_pct=fan_pct,
                    flap_pct=flap_pct,
                    oven_state=oven_start | {"initially_loaded": initially_loaded},
                    sample_interval_s=period,
                    sample_times_s=times,
                    cell_params=cell_p,
                    material_state=mstate,
                )
                sp.state.pop("node_temps_C", None)
                sp.state.pop("tmp117", None)
                sp.location = "bench"
                sp.state.update(
                    {
                        "T_profile_C": th["T_profile_C"],
                        "surface_C": th["surface_C"],
                        "interior_C": th["interior_C"],
                        "cure_fraction": th["cure_fraction"],
                        "residual_stress_frac": th["residual_stress_frac"],
                        "warp_deflection_mm": th["warp_deflection_mm"],
                        "irreversible_br_loss_frac": th["irreversible_br_loss_frac"],
                    }
                )
                # Propagate cure to interface layers & irreversible demag to co-mounted magnets
                for lyr in sp.state.get("layers", []):
                    if "cure_fraction" in lyr:
                        lyr["cure_fraction"] = th["cure_fraction"]
                        # Uncured epoxy has lower k_th than fully cured epoxy
                        if "k_cured_W_mK" in lyr:
                            lyr["k_W_mK"] = lyr["k_cured_W_mK"] * (0.55 + 0.45 * th["cure_fraction"])
                for mag in sp.state.get("magnets", []):
                    mag["irreversible_br_loss_frac"] = max(
                        float(mag.get("irreversible_br_loss_frac", 0.0)), th["irreversible_br_loss_frac"]
                    )

            eq.extra = th["oven_state"]
            eq.thermal_cycles += 1
            costs = self._charge(
                asset_id=machine_id,
                machine_min=minutes,
                operator_min=5.0,
                exclude_specimens={sid} if sp else set(),
                active_ovens={machine_id},
            )
            self._store_trace(sp, th["trace"], minutes, machine_id, sample_period_s=period,
                              explicit_clock=times is not None, **setup)
            op_rec = {
                "operation": "heat_treat",
                "machine_id": machine_id,
                "steps": steps,
                "preheat_min": preheat_min,
                "fan_pct": fan_pct,
                "flap_pct": flap_pct,
                "oven_min": minutes,
                "empty_chamber": empty,
                "initially_loaded": initially_loaded,
                "sample_period_s": period,
                **({"sample_times_s": list(times)} if times is not None else {}),
                **copy.deepcopy(setup),
                "t_min": round(self.factory_clock_min, 6),
                "costs": costs,
            }
            if sp:
                if layer_evidence(sp.state).get("layer_source") != "model_only":
                    sp.manufactured = True
                if sp.status == "raw_blank":
                    sp.status = "wip"
                sp.history.append(op_rec)
            self._record_lineage(
                "heat_treat", specimen_id=sid, machine_id=machine_id,
                lot_ids=sp.lot_ids if sp else [], order_id=sp.assigned_order_id if sp else None, details=op_rec,
            )
            display_peak = round(max((pt["oven_display_C"] for pt in th["trace"]), default=self.ambient["temp_C"]), 2)
            display_final = round(float(th["oven_state"]["sensor"]) - float(cell_p.get("oven_temp_offset_C", 0.0)), 4)
            return {
                "status": "ok",
                "specimen_id": sid,
                "operation": "heat_treat",
                "machine_id": machine_id,
                "oven_min": minutes,
                "empty_chamber": empty,
                "sample_period_s": period,
                "oven_display_peak_C": display_peak,
                "oven_display_final_C": display_final,
                "costs": costs,
                "note": ("Panel reports a lagged sensor. Read G03 on the oven for air. "
                         "The single-zone model has no empty-chamber fan-speed effect." if empty else
                         "Oven panel reports lagged air sensor only. Use G03/G09_TMP/G15/F02/X03 to verify specimen temperature or transformation."),
            }

        # --- mix_and_coat (C05 resin mixing + C06 film applicator) ---
        if op == "mix_and_coat":
            if _setting(params, "machine_id", "asset_id", "C06") not in ("C05", "C06"):
                raise ValueError("mix_and_coat requires C05 and C06")
            for machine_id in ("C05", "C06"):
                if self.equipment[machine_id].status != "available":
                    return {"status": "blocked", "reason": f"{machine_id} is unavailable"}
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            extra = params.keys() - {"specimen_id", "machine_id", "asset_id", "material_lot_id", "resin_lot_id", "gap_um", "mix_ratio_error_frac"}
            if extra or ("material_lot_id" in params and params.get("resin_lot_id", params["material_lot_id"]) != params["material_lot_id"]):
                raise ValueError("Unsupported coating parameter or conflicting resin lot")
            resin_lot_id = str(params.get("resin_lot_id", params.get("material_lot_id", "LOT-MG_832TC-01")))
            lot = self.material_lots[resin_lot_id]
            rprops = MATERIAL_CATALOG[lot.material_id].properties
            gap_um = float(params.get("gap_um", 150.0))
            if not (10.0 <= gap_um <= 6000.0):
                raise ValueError("MTI SEKTQ50 applicator gap_um must be in [10, 6000] um")
            mix_err = abs(float(params.get("mix_ratio_error_frac", 0.0)))
            if lot.unit != "kg" or "cure_A_per_s" not in rprops or lot.qty_remaining < .02:
                raise ValueError("Coating needs a 20 g batch of a curable resin")
            modeled_substrate = layer_evidence(sp.state).get("layer_source") == "model_only"
            area = sp.geometry["length_mm"] * sp.geometry["width_mm"]
            density = rprops["rho_kg_m3"]
            nominal = gap_um * .92 / 1000
            entrained_void = min(0.18, 0.015 + 0.05 * mix_err)
            nominal_mass = _film_mass_g(area, nominal, density, entrained_void)
            if nominal_mass > 20:
                raise ValueError("Nominal coating exceeds the modeled 20 g mix")
            true_gap = max(1., gap_um + self.equipment["C06"].hidden_offsets.get("gap_offset_um", 0.))
            actual_thick_mm = nominal * true_gap / gap_um * min(20 / nominal_mass, 1 + float(self.rng.normal(0, .03)))
            sp.state["mass_g"] += _film_mass_g(area, actual_thick_mm, density, entrained_void)
            sp.state["actual_dims_mm"][2] += actual_thick_mm
            if resin_lot_id not in sp.lot_ids:
                sp.lot_ids.append(resin_lot_id)
            lot.qty_remaining = max(0.0, lot.qty_remaining - 0.02)
            mg_map = self.economics.setdefault("material_g_by_lot", {})
            mg_map[lot.lot_id] = round(mg_map.get(lot.lot_id, 0.0) + 20.0, 3)
            sp.state.update(
                {
                    "cure_fraction": 0.05,
                    "cure_A_per_s": float(rprops.get("cure_A_per_s", 2.0e5)) * float(lot.hidden_modifiers.get("cure_rate_factor", 1.0)),
                    "cure_Ea_J_mol": float(rprops.get("cure_Ea_J_mol", 56000.0)),
                    "cure_order_n": float(rprops.get("cure_order_n", 1.5)),
                    "Tg_C": float(rprops.get("Tg_cured_C", 88.0)) * (1.0 - 0.8 * mix_err),
                    "uncured_epoxy_mixed_min": self.factory_clock_min,
                    "pot_life_min": float(rprops.get("pot_life_min_25C", 60.0)),
                    "coating_thickness_mm": round(actual_thick_mm, 4),
                    "void_fraction": round(max(float(sp.state.get("void_fraction") or 0.0), entrained_void), 5),
                }
            )
            # Attach or replace adhesive interface layer if specimen is a stack
            if "layers" in sp.state:
                sp.state["layers"].append(
                    {
                        "name": f"coat_{lot.material_id}",
                        "kind": "interface",
                        "thickness_mm": actual_thick_mm,
                        "nominal_thickness_mm": nominal,
                        "k_W_mK": float(rprops.get("k_W_mK", 0.68)) * 0.6,
                        "k_cured_W_mK": float(rprops.get("k_W_mK", 0.68)),
                        "eps_r": float(rprops.get("eps_r_cured", 4.6)),
                        "eps_r_uncured": float(rprops.get("eps_r_uncured", 6.4)),
                        "cure_fraction": 0.05,
                        "void_fraction": entrained_void,
                        "debond_gap_um": 0.0,
                        "base_contact_R_K_W": 0.06,
                    }
                )
            costs = self._charge(asset_id="C06", concurrent_assets=("C05",), machine_min=10.0, operator_min=12.0, material_usd=0.02 * lot.cost_per_unit_usd, exclude_specimens={sid})
            if not modeled_substrate:
                sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            op_rec = {"operation": "mix_and_coat", "resin_lot_id": resin_lot_id, "gap_um": gap_um,
                      "nominal_thickness_mm": nominal, "nominal_film_g": nominal_mass,
                      "mix_ratio_error_frac": mix_err, "t_min": round(self.factory_clock_min, 2), "costs": costs}
            sp.history.append(op_rec)
            self._record_lineage("mix_and_coat", specimen_id=sid, machine_id="C06", lot_ids=[resin_lot_id], details=op_rec)
            return {"status": "ok", "specimen_id": sid, "operation": "mix_and_coat", "machine_id": "C06", "resin_lot_id": resin_lot_id, "gap_um": gap_um, "costs": costs}

        # --- assemble_stack (thermal/mechanical/magnetic assemblies) ---
        if op == "assemble_stack":
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            clamp_N = float(params.get("clamp_force_N", 100.0))
            if not (0.0 <= clamp_N <= 400.0):
                raise ValueError("Manual clamping force must be in [0, 400] N")
            extra = params.keys() - {"specimen_id", "clamp_force_N", "layers", "magnets", "shapers", "heater_R_ohm",
                                      "heatsink_R_th_K_W", "has_thermal_cutoff_G14", "extra_material_usd"}
            if extra:
                raise ValueError(f"Unsupported assembly fields {sorted(extra)}")
            expense = float(params.get("extra_material_usd", 2.))
            sink = float(params.get("heatsink_R_th_K_W", sp.state.get("heatsink_R_th_K_W", 3.5)))
            heater_R = float(params.get("heater_R_ohm", sp.state.get("heater_R_ohm", 10.)))
            if not all(map(math.isfinite, (expense, sink, heater_R))) or expense < 0 or sink <= 0 or heater_R <= 0:
                raise ValueError("Invalid assembly expense, heater or thermal resistance")
            built = None
            layers = sp.state.get("layers", [])
            if "layers" in params:
                layers = params["layers"]
                if not isinstance(layers, list) or not all(isinstance(l, dict) for l in layers):
                    raise ValueError("layers must be a list of objects")
                built = plate_stack(self.specimens, sp, layers)
                layers = built["layers"] if built else model_layers(layers, sp.geometry)
            heater = "heater_R_ohm" in params or "heater_R_ohm" in sp.state or (
                "turns_primary" not in sp.state and not built and not sp.state.get("component_ids")
                and sp.kind == "thermal_stack"
            )
            # Validate the complete thermal circuit before binding any printed part.
            # A purely dielectric interface has no solid thermal nodes.
            previous = sp.state.get("node_temps_C", {})
            if any(layer.get("kind") != "interface" for layer in layers):
                capacity = float(sp.state.get("heater_capacity_J_K", HEATER_CAPACITY_J_K)) if heater else None
                names, _, _, package, _ = stack_network(layers, capacity, clamp_N, sink)
                initial = dict(built["node_temps_C"] if built else previous)
                ambient = self.ambient["temp_C"]
                was_bare = sp.state.get("heater_R_ohm") and not sp.state.get("layers")
                if package:
                    initial["heater"] = previous.get("surface" if was_bare else "heater", ambient)
                for i, name in enumerate(names[int(package):]):
                    initial.setdefault(name, ambient if was_bare else sp.state.get("interior_C" if i else "surface_C", ambient))
                sp.state["node_temps_C"] = {name: initial[name] for name in names}
            elif heater and not layers:
                sp.state["surface_C"] = previous.get("heater", sp.state["surface_C"])
                sp.state["node_temps_C"] = {"surface": sp.state["surface_C"]}
            else:
                sp.state.pop("node_temps_C", None)
            if built:
                ids = built["component_ids"]
                sp.geometry = stack_geometry(self.specimens, ids, sp.geometry["geometry_id"])
                sp.lot_ids = list(dict.fromkeys(lot for part in ids for lot in self.specimens[part].lot_ids))
                sp.state.update({k: v for k, v in built.items() if k != "node_temps_C"})
                for part in ids:
                    self.specimens[part].location = sid
                    self.specimens[part].status = "incorporated"
            elif "layers" in params:
                sp.state["layers"] = layers
            if "magnets" in params:
                sp.state["magnets"] = copy.deepcopy(params["magnets"])
            if "shapers" in params:
                sp.state["shapers"] = copy.deepcopy(params["shapers"])
            if heater:
                sp.state["heater_R_ohm"] = heater_R
            self._clamp_stack(sp.state, clamp_N)
            sp.state["heatsink_R_th_K_W"] = sink
            sp.state["has_thermal_cutoff_G14"] = bool(params.get("has_thermal_cutoff_G14", sp.state.get("has_thermal_cutoff_G14", False)))
            costs = self._charge(asset_id="FIX01", machine_min=12., operator_min=15., material_usd=expense)
            evidence = layer_evidence(sp.state)
            if evidence.get("layer_source") != "model_only":
                sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            op_rec = {"operation": "assemble_stack", "params": copy.deepcopy(params), "clamp_force_N": clamp_N, "t_min": round(self.factory_clock_min, 2), "costs": costs}
            sp.history.append(op_rec)
            self._record_lineage("assemble_stack", specimen_id=sid, machine_id="FIX01", lot_ids=sp.lot_ids, details=op_rec)
            return {"status": "ok", "specimen_id": sid, "operation": "assemble_stack", "component_ids": list(sp.state.get("component_ids", [])), "clamp_force_N": clamp_N, "costs": costs, **evidence}

        # --- wind_coil (D02 wire on D04/D05 core + X02 solder) ---
        if op == "wind_coil":
            if _setting(params, "machine_id", "asset_id", "X02") != "X02":
                raise ValueError("wind_coil requires X02")
            if self.equipment["X02"].status != "available":
                return {"status": "blocked", "reason": "X02 is unavailable"}
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            record, expense = self._wind(sp, params)
            costs = self._charge(asset_id="X02", machine_min=15., operator_min=20., material_usd=expense)
            sp.kind = "wound_inductor"
            sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            op_rec = dict(record, operation=op, core_material=sp.state["core_material"],
                          air_gap_mm=float(params.get("air_gap_mm", 0.)), t_min=round(self.factory_clock_min, 2),
                          solder_temp_C=float(params.get("solder_temp_C", params.get("iron_temp_C", 340.))),
                          costs=costs)
            sp.history.append(op_rec)
            self._record_lineage(op, specimen_id=sid, machine_id="X02", lot_ids=sp.lot_ids, details=op_rec)
            return {"status": "ok", "specimen_id": sid, "machine_id": "X02", **op_rec}

        # --- rework_specimen (adaptive revision on the SAME specimen!) ---
        if op == "rework_specimen":
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            action = str(params.get("rework_action", ""))
            station = "X02" if action in ("adjust_turns", "re_solder") else "FIX01"
            if _setting(params, "machine_id", "asset_id", station) != station:
                raise ValueError(f"Rework action {action} requires {station}")
            if self.equipment[station].status != "available":
                return {"status": "blocked", "reason": f"{station} is unavailable"}
            winding, added_cost = {}, 0.
            expense = float(params.get("material_usd", 3.))
            if not math.isfinite(expense) or expense < 0 or ("coupling_k" in params and action != "adjust_turns"):
                raise ValueError("Invalid rework expense or coupling_k setting")
            if action != "adjust_turns":
                fields = {
                    "reclamp": {"clamp_force_N"},
                    "swap_interface": {"layer_index", "material_id", "thickness_mm"},
                    "adjust_shaper_or_gap": {"shapers", "magnet_z_shift_mm", "air_gap_mm"},
                }.get(action, set())
                extra = params.keys() - fields - {"specimen_id", "rework_action", "machine_id", "asset_id", "material_usd"}
                if extra:
                    raise ValueError(f"Unsupported {action} fields {sorted(extra)}")
            if action == "reclamp":
                new_f = float(params["clamp_force_N"])
                if not 0 <= new_f <= 400.:
                    raise ValueError("Manual clamping force must be in [0, 400] N")
                self._clamp_stack(sp.state, new_f)
                # Proper reclamping can close small dry gaps
                if new_f >= 150.0:
                    for lyr in sp.state.get("layers", []):
                        if lyr.get("kind") == "interface" and float(lyr.get("debond_gap_um", 0.0)) > 0:
                            lyr["debond_gap_um"] = round(float(lyr["debond_gap_um"]) * 0.15, 2)
            elif action == "swap_interface":
                idx = int(params.get("layer_index", 1))
                new_mat = str(params["material_id"])
                mprops = MATERIAL_CATALOG[new_mat].properties
                layers = sp.state.get("layers", [])
                if not (0 <= idx < len(layers)):
                    raise ValueError(f"layer_index {idx} out of range")
                if layers[idx].get("kind") != "interface":
                    raise ValueError("swap_interface requires an existing interface, not a solid")
                thickness = float(params.get("thickness_mm", mprops.get("thickness_mm", 0.5)))
                if not math.isfinite(thickness) or thickness <= 0:
                    raise ValueError("Interface thickness must be positive and finite")
                layers[idx] = {
                    **{k: layers[idx][k] for k in ("area_mm2", "nominal_area_mm2") if k in layers[idx]},
                    "material_id": new_mat,
                    "name": f"interface_{new_mat}",
                    "kind": "interface",
                    "thickness_mm": thickness,
                    "k_W_mK": float(mprops.get("k_W_mK", 3.0)),
                    "eps_r": float(mprops.get("eps_r", 4.5)),
                    "compliance_mm_per_100N": float(mprops.get("compliance_mm_per_100N", 0.15)),
                    "debond_gap_um": 0.0,
                    "base_contact_R_K_W": 0.06,
                }
                self._clamp_stack(sp.state, sp.state.get("clamp_force_N", 100.))
            elif action == "sand_surface":
                for lyr in sp.state.get("layers", []):
                    lyr["roughness_factor"] = max(0.35, float(lyr.get("roughness_factor", 1.0)) * 0.45)
                sp.state["surface_residue"] = False
            elif action == "adjust_shaper_or_gap":
                if not fields.intersection(params):
                    raise ValueError("Specify shapers, magnet_z_shift_mm or air_gap_mm")
                if "air_gap_mm" in params:
                    if "turns_primary" not in sp.state:
                        raise ValueError("An effective air_gap_mm requires a winding")
                    gap = _gap_setting(params["air_gap_mm"])
                    # A spacer adjustment cannot repair excess reluctance from
                    # core damage. Branches have only the investigator's settings.
                    if not getattr(self, "_hypothetical", False):
                        gap += max(0., sp.state.get("air_gap_mm", 0.) - _declared_gap_mm(sp))
                if ("magnet_z_shift_mm" in params or "shapers" in params) and not sp.state.get("magnets"):
                    raise ValueError("Position and shaper changes require a magnetic source")
                dz = float(params.get("magnet_z_shift_mm", 0.))
                if not math.isfinite(dz):
                    raise ValueError("Expected finite magnet displacement")
                if "shapers" in params:
                    sp.state["shapers"] = copy.deepcopy(params["shapers"])
                if "magnet_z_shift_mm" in params:
                    for m in sp.state.get("magnets", []):
                        c = list(m.get("center_mm", [0.0, 0.0, 0.0]))
                        c[2] += dz
                        m["center_mm"] = c
                if "air_gap_mm" in params:
                    sp.state["air_gap_mm"] = gap
            elif action == "adjust_turns":
                winding, added_cost = self._wind(sp, params, rework=True)
            elif action == "apply_matte_coating":
                # Black matte finish fixes bare-metal LWIR emissivity for G15 / radiation coupling
                sp.state["surface_emissivity"] = 0.94
            elif action == "re_solder":
                sp.state["solder_contact_ohm"] = 0.012
            else:
                raise ValueError(
                    f"Unsupported rework_action {action!r}; choose reclamp, swap_interface, sand_surface, "
                    "adjust_shaper_or_gap, adjust_turns, apply_matte_coating, or re_solder"
                )
            costs = self._charge(asset_id=station, machine_min=10.0, operator_min=15.0, material_usd=expense + added_cost, category="rework")
            # Reworking a hypothetical interface cannot supply the missing parts.
            if layer_evidence(sp.state).get("layer_source") != "model_only":
                sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            op_rec = {"operation": "rework_specimen", "rework_action": action, "params": copy.deepcopy(params), **winding, "t_min": round(self.factory_clock_min, 2), "costs": costs}
            sp.history.append(op_rec)
            self._record_lineage("rework_specimen", specimen_id=sid, machine_id=station, lot_ids=sp.lot_ids, order_id=sp.assigned_order_id, details=op_rec)
            return {"status": "ok", "specimen_id": sid, "operation": "rework_specimen", "machine_id": station, "rework_action": action, **winding, "costs": costs}

        # --- changeover_machine (nozzle swap, replacement, calibration, maintenance) ---
        if op == "changeover_machine":
            machine_id = str(params["machine_id"])
            machine = EQUIPMENT_CATALOG.get(machine_id)
            if machine is None:
                raise ValueError(f"Unknown machine {machine_id!r}")
            eq = self.equipment[machine_id]
            action = str(params.get("changeover_action", "swap_nozzle"))
            options = {"swap_nozzle": {"nozzle_diameter_mm"}, "replace_worn_nozzle": set(),
                       "calibrate_instrument": set(), "clear_hold": {"operator_verification"}}
            if action not in options:
                raise ValueError(f"Unsupported changeover_action {action!r}")
            extra = params.keys() - {"machine_id", "changeover_action"} - options[action]
            if extra:
                raise ValueError(f"Unsupported {action} fields {sorted(extra)}")
            if action in ("swap_nozzle", "replace_worn_nozzle") and "print_fdm" not in machine.capabilities:
                raise ValueError(f"{machine_id} has no FDM nozzle")
            if action == "calibrate_instrument" and machine.category != "instrument" and machine_id not in ("SH17", "SH68"):
                raise ValueError(f"{machine_id} is not a modeled lab instrument")
            if action == "clear_hold":
                if eq.status != "held" or not params.get("operator_verification"):
                    return {"status": "blocked", "reason": "clear_hold requires an existing simulated hold and operator_verification."}
            elif eq.status != "available":
                return {"status": "blocked", "reason": f"Machine {machine_id} status is {eq.status}"}
            if action == "swap_nozzle":
                d_mm = float(params["nozzle_diameter_mm"])
                diameters = machine.limits["nozzle_options_mm"]
                if d_mm not in diameters:
                    raise ValueError(f"{machine_id} supports nozzle diameters {diameters} mm")
                eq.active_nozzle_mm = d_mm
                eq.nozzle_wear_um = 0.0
                mins = 18.0
                mat_usd = 12.0
            elif action == "replace_worn_nozzle":
                eq.nozzle_wear_um = 0.0
                mins = 20.0
                mat_usd = 18.0
            elif action == "calibrate_instrument":
                eq.hidden_offsets = {k: v * 0.1 for k, v in eq.hidden_offsets.items()}
                eq.last_calibrated_min = round(self.factory_clock_min, 2)
                mins = 15.0
                mat_usd = 0.0
            else:  # clear_hold
                eq.status = "available"
                mins = 10.0
                mat_usd = 0.0
            costs = self._charge(asset_id=machine_id, machine_min=mins, operator_min=mins, material_usd=mat_usd, category="changeover")
            self._record_lineage(
                "changeover_machine",
                machine_id=machine_id,
                details={
                    "changeover_action": action,
                    **({"nozzle_diameter_mm": eq.active_nozzle_mm} if action == "swap_nozzle" else {}),
                    "costs": costs,
                },
            )
            return {"status": "ok", "operation": "changeover_machine", "machine_id": machine_id, "changeover_action": action, "costs": costs}

        # --- sps_sinter (virtual/external SPS sintering press) ---
        if op == "sps_sinter":
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            if sp.status == "shipped":
                return {"status": "rejected", "reason": f"Specimen {sid} has status 'shipped' and is no longer in the laboratory"}
            machine_id = str(params.get("machine_id", "SIM_SPS_A"))
            if machine_id not in ("SIM_SPS_A", "SIM_SPS_B", "H01_RPI_SPS"):
                raise ValueError(f"Machine {machine_id!r} cannot run sps_sinter")
            eq = self.equipment[machine_id]
            machine = EQUIPMENT_CATALOG[machine_id]
            if eq.status != "available":
                return {"status": "blocked", "reason": f"{machine_id} status is {eq.status}"}
            if sp.material_id != "NdFeB_SPS_Powder":
                raise ValueError("This SPS proxy only models NdFeB_SPS_Powder")
            extra = params.keys() - {"specimen_id", "machine_id", *machine.configurable_parameters}
            if extra:
                raise ValueError(f"Unsupported SPS controls {sorted(extra)}")
            hold = float(params.get("hold_min", 10.))
            pressure = float(params.get("pressure_MPa", 60.))
            anneal = float(params.get("anneal_min", 0.))
            if hold <= 0 or anneal < 0 or (anneal > 0) != (params.get("anneal_temp_C") is not None):
                raise ValueError("Use positive hold time and pair anneal time with its temperature")
            if not 0 < pressure <= machine.limits.get("max_pressure_MPa", 80.) or any(
                not 0 < float(params[key]) <= machine.limits.get("max_temp_C", 1100.)
                for key in ("temp_C", "anneal_temp_C") if params.get(key) is not None
            ):
                raise ValueError("SPS setting outside the simulated envelope")
            lot = self.material_lots[sp.lot_ids[0]]
            sp.state.update(_compact_state(
                sp.geometry, params, lot.hidden_modifiers.get("oxygen_shift_wt_pct", 0.),
                eq.hidden_offsets.get("pyrometer_offset_C", 0.),
            ))
            external = machine.category == "external"
            duration = machine.limits["lead_time_days"] * 1440. if external else machine.setup_min + hold + anneal
            costs = self._charge(asset_id=machine_id, machine_min=duration, operator_min=20.,
                                 category="external" if external else "machine",
                                 material_usd=machine.limits.get("cost_per_run_usd", 15.), exclude_specimens={sid})
            sp.manufactured = True
            if sp.status == "raw_blank":
                sp.status = "wip"
            op_rec = {"operation": "sps_sinter", "params": copy.deepcopy(params), "machine_id": machine_id, "temp_C": params["temp_C"], "t_min": round(self.factory_clock_min, 2), "costs": costs}
            sp.history.append(op_rec)
            self._record_lineage("sps_sinter", specimen_id=sid, machine_id=machine_id, lot_ids=sp.lot_ids, details=op_rec)
            return {"status": "ok", "specimen_id": sid, "operation": "sps_sinter", "machine_id": machine_id, "costs": costs}

        raise ValueError(f"Unsupported operation: {op!r}")

    # ------------------------------------------------------------------
    # Action 4: measure
    # ------------------------------------------------------------------
    def _read_instrument(self, instrument_id, target_id, config):
        """Let study-specific probes share the standard clock, costs and lineage."""
        return measure_instrument(world=self, instrument_id=instrument_id, target_id=target_id,
                                  config=config, rng=self.rng)

    def measure(self, *, instrument_id: str, target_id: str | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if target_id in self.specimens and self.specimens[target_id].status == "incorporated":
            raise ValueError("This article is no longer available separately")
        support = None
        if instrument_id == "G09_HALL" and "standoff_specimen_id" in (config or {}):
            support = self.specimens.get(config["standoff_specimen_id"])
            if not printed_height_support(support) or support.specimen_id == target_id:
                raise ValueError("Choose a separate, available rectangular print for the Hall support")
        observed_min = round(self.factory_clock_min, 6)
        res = self._read_instrument(instrument_id, target_id, dict(config or {}))
        if res.get("status") == "ok":
            if res.get("readings", {}).get("replay"):
                return res  # a view of an existing recording, no new measurement or elapsed time
            if support is not None:
                res["readings"]["standoff_specimen_id"] = support.specimen_id
                res["readings"]["height_check"] = copy.deepcopy(current_height_check(support))
            res["observed_min"] = observed_min
            active_exc = instrument_id == "G06" or (instrument_id == "G03" and (config or {}).get("active_excitation_W") is not None)
            costs = self._charge(
                asset_id=instrument_id,
                concurrent_assets=tuple(res.get("concurrent_assets", ())),
                machine_min=float(res["duration_min"]),
                operator_min=float(res["operator_min"]),
                category="inspection" if instrument_id not in ("H01_CORNELL_MPMS3", "H01_THERMAL_CT") else "external",
                material_usd=EQUIPMENT_CATALOG[instrument_id].limits.get("cost_per_specimen_usd", 0.0),
                exclude_specimens={target_id} if (active_exc and target_id in self.specimens) else frozenset(),
            )
            res["costs"] = costs
            if target_id in self.specimens:
                self.specimens[target_id].measurements.append(
                    {"t_min": observed_min, "instrument_id": instrument_id, "config": copy.deepcopy(config or {}), "readings": copy.deepcopy(res["readings"])}
                )
            else:
                self.facility_observations.append(
                    {
                        "t_min": observed_min,
                        "instrument_id": instrument_id,
                        "target_id": target_id,
                        "config": dict(config or {}),
                        "readings": copy.deepcopy(res["readings"]),
                    }
                )
            event = self._record_lineage(
                "measure",
                specimen_id=target_id if target_id in self.specimens else None,
                machine_id=instrument_id,
                details={"target_id": target_id, "observed_min": observed_min, "config": dict(config or {}),
                         "concurrent_assets": res.get("concurrent_assets", []), "costs": costs},
            )
            res["event_id"] = event["event_id"]
            if target_id in self.specimens:
                sp = self.specimens[target_id]
                sp.measurements[-1]["event_id"] = event["event_id"]
                check = record_height(sp, sp.measurements[-1])
                if check:
                    res["height_check"] = copy.deepcopy(check)
                    event["details"]["height_check"] = copy.deepcopy(check)
            if support is not None:
                event["details"]["height_check"] = copy.deepcopy(current_height_check(support))
        return res

    # ------------------------------------------------------------------
    # Action 5: simulate_what_if (Epistemically clean counterfactual branch!)
    # ------------------------------------------------------------------
    def _validate_what_if_overrides(self, param_overrides: dict[str, Any] | None) -> dict[str, Any]:
        """Strictly validate param_overrides so unsupported inputs are rejected rather than silently dropped."""
        if param_overrides is None:
            return {}
        if not isinstance(param_overrides, dict):
            raise ValueError("param_overrides must be a JSON object/dict when provided")
        bad_top = sorted(k for k in param_overrides if k not in VALID_WHAT_IF_TOP_KEYS)
        if bad_top:
            raise ValueError(
                f"Unsupported param_overrides top-level key(s): {bad_top}. "
                f"Valid keys: {sorted(VALID_WHAT_IF_TOP_KEYS)}. "
                "Use machine_overrides.<ASSET_ID>.{oven_initial_air_C, oven_initial_sensor_C, oven_temp_offset_C, nozzle_wear_um, offsets, machine_modifiers, bias_fixture_max_A}, "
                "cell_params.<PARAM>, lot_modifiers.<LOT_ID>.<MOD>, lot_moisture_wt_pct.<LOT_ID>, or specimen_overrides.<SPEC_ID>.<FIELD>."
            )

        out: dict[str, Any] = {}
        if "ambient_temp_C" in param_overrides:
            v = float(param_overrides["ambient_temp_C"])
            if not math.isfinite(v) or not (-20.0 <= v <= 80.0):
                raise ValueError(f"ambient_temp_C must be finite in [-20, 80] C; got {v}")
            out["ambient_temp_C"] = v
        if "ambient_rh_pct" in param_overrides:
            v = float(param_overrides["ambient_rh_pct"])
            if not math.isfinite(v) or not (0.0 <= v <= 100.0):
                raise ValueError(f"ambient_rh_pct must be finite in [0, 100]%; got {v}")
            out["ambient_rh_pct"] = v

        if "cell_params" in param_overrides:
            cp = param_overrides["cell_params"]
            if not isinstance(cp, dict):
                raise ValueError("param_overrides.cell_params must be a dict")
            bad_cp = sorted(k for k in cp if k not in NOMINAL_CELL_PARAMS)
            if bad_cp:
                raise ValueError(
                    f"Unsupported cell_params key(s): {bad_cp}. Valid cell_params: {sorted(NOMINAL_CELL_PARAMS)}"
                )
            out["cell_params"] = _validated_params(cp)

        if "machine_overrides" in param_overrides:
            mo_map = param_overrides["machine_overrides"]
            if not isinstance(mo_map, dict):
                raise ValueError("param_overrides.machine_overrides must be a dict keyed by asset_id")
            clean_mo: dict[str, dict[str, Any]] = {}
            for aid, mo in mo_map.items():
                if aid not in self.equipment:
                    raise ValueError(f"Unknown machine_overrides asset_id {aid!r}")
                if not isinstance(mo, dict):
                    raise ValueError(f"machine_overrides[{aid!r}] must be a dict")
                bad_mk = sorted(k for k in mo if k not in VALID_MACHINE_OVERRIDE_KEYS)
                if bad_mk:
                    raise ValueError(
                        f"Unsupported machine_overrides[{aid!r}] key(s): {bad_mk}. "
                        f"Valid keys: {sorted(VALID_MACHINE_OVERRIDE_KEYS)}"
                    )
                rec_mo: dict[str, Any] = {}
                if "nozzle_wear_um" in mo:
                    if aid not in ("P01", "SH31", "SIM_QIDI_B"):
                        raise ValueError(f"nozzle_wear_um only applies to FDM printers, not {aid!r}")
                    w_um = float(mo["nozzle_wear_um"])
                    if not math.isfinite(w_um) or w_um < 0.0:
                        raise ValueError(f"nozzle_wear_um must be >= 0; got {w_um}")
                    rec_mo["nozzle_wear_um"] = w_um
                if "offsets" in mo:
                    if not isinstance(mo["offsets"], dict):
                        raise ValueError(f"machine_overrides[{aid!r}].offsets must be a dict")
                    if aid == "G09_HALL" and mo["offsets"].keys() - {"z_standoff_offset_mm", "gain_error_frac", "zero_offset_mT"}:
                        raise ValueError("G09_HALL offsets are z_standoff_offset_mm, gain_error_frac and zero_offset_mT")
                    if aid == "G02":
                        if mo["offsets"].keys() - G02_OFFSET_RANGES.keys():
                            raise ValueError(f"G02 offsets are {sorted(G02_OFFSET_RANGES)}")
                        rec_mo["offsets"] = {k: _in_range(k, v, G02_OFFSET_RANGES[k]) for k, v in mo["offsets"].items()}
                    elif mo["offsets"].keys() & G02_OFFSET_RANGES.keys():
                        raise ValueError(f"Offsets {sorted(G02_OFFSET_RANGES)} only apply to G02, not {aid!r}")
                    else:
                        rec_mo["offsets"] = {str(ok): float(ov) for ok, ov in mo["offsets"].items()}
                if "bias_fixture_max_A" in mo:
                    if aid != "G02":
                        raise ValueError(f"bias_fixture_max_A only applies to G02, not {aid!r}")
                    rec_mo["bias_fixture_max_A"] = _in_range("bias_fixture_max_A", mo["bias_fixture_max_A"], BIAS_FIXTURE_RANGE_A)
                for ov_k in ("oven_initial_air_C", "oven_initial_sensor_C", "oven_temp_offset_C"):
                    if ov_k in mo:
                        if aid not in ("OV01", "SIM_UF30_B"):
                            raise ValueError(f"{ov_k} only applies to ovens (OV01, SIM_UF30_B), not {aid!r}")
                        val = float(mo[ov_k])
                        if not math.isfinite(val):
                            raise ValueError(f"{ov_k} must be finite")
                        if ov_k == "oven_temp_offset_C" and not (-50.0 <= val <= 50.0):
                            raise ValueError(f"oven_temp_offset_C must be in [-50, 50] C; got {val}")
                        if ov_k != "oven_temp_offset_C" and not (-20.0 <= val <= 350.0):
                            raise ValueError(f"{ov_k} must be in [-20, 350] C; got {val}")
                        rec_mo[ov_k] = val
                if "machine_modifiers" in mo:
                    mm = mo["machine_modifiers"]
                    if not isinstance(mm, dict):
                        raise ValueError(f"machine_overrides[{aid!r}].machine_modifiers must be a dict")
                    bad_mm = sorted(k for k in mm if k not in VALID_MACHINE_MODIFIER_KEYS)
                    if bad_mm:
                        raise ValueError(
                            f"Unsupported machine_modifiers key(s) on {aid!r}: {bad_mm}. "
                            f"Valid keys: {sorted(VALID_MACHINE_MODIFIER_KEYS)}"
                        )
                    printer = {"z_offset_drift_mm", "mesh_scale", "print_duty", "debond_k_loss"}
                    allowed = (printer if aid in ("P01", "SH31", "SIM_QIDI_B") else
                               VALID_MACHINE_MODIFIER_KEYS - printer if aid in ("OV01", "SIM_UF30_B") else set())
                    if mm.keys() - allowed:
                        raise ValueError(f"Invalid machine modifiers for {aid}")
                    rec_mo["machine_modifiers"] = _validated_params(mm)
                clean_mo[aid] = rec_mo
            out["machine_overrides"] = clean_mo

        if "lot_moisture_wt_pct" in param_overrides:
            lm = param_overrides["lot_moisture_wt_pct"]
            if not isinstance(lm, dict):
                raise ValueError("param_overrides.lot_moisture_wt_pct must be a dict keyed by lot_id")
            clean_lm: dict[str, float] = {}
            for lid, val in lm.items():
                if lid not in self.material_lots:
                    raise ValueError(f"Unknown lot_id in lot_moisture_wt_pct: {lid!r}")
                fv = float(val)
                if not math.isfinite(fv) or not (0.0 <= fv <= 15.0):
                    raise ValueError(f"lot_moisture_wt_pct[{lid!r}] must be in [0, 15]; got {fv}")
                clean_lm[lid] = fv
            out["lot_moisture_wt_pct"] = clean_lm

        if "lot_modifiers" in param_overrides:
            lmod = param_overrides["lot_modifiers"]
            if not isinstance(lmod, dict):
                raise ValueError("param_overrides.lot_modifiers must be a dict keyed by lot_id")
            clean_lmod: dict[str, dict[str, float]] = {}
            for lid, mods in lmod.items():
                if lid not in self.material_lots:
                    raise ValueError(f"Unknown lot_id in lot_modifiers: {lid!r}")
                if not isinstance(mods, dict):
                    raise ValueError(f"lot_modifiers[{lid!r}] must be a dict")
                bad_lk = sorted(k for k in mods if k not in VALID_LOT_MODIFIER_KEYS)
                if bad_lk:
                    raise ValueError(
                        f"Unsupported lot_modifiers[{lid!r}] key(s): {bad_lk}. "
                        f"Valid keys: {sorted(VALID_LOT_MODIFIER_KEYS)}"
                    )
                spec = MATERIAL_CATALOG.get(self.material_lots[lid].material_id)
                if mods.keys() & CORE_LOT_RANGES.keys() and (not spec or spec.family != "soft_magnetic_core"):
                    raise ValueError(f"{sorted(CORE_LOT_RANGES)} only apply to magnetic core lots, not {lid!r}")
                clean_lmod[lid] = {
                    k: _in_range(k, v, CORE_LOT_RANGES[k]) if k in CORE_LOT_RANGES else float(v) for k, v in mods.items()
                }
            out["lot_modifiers"] = clean_lmod

        if "specimen_overrides" in param_overrides:
            sov = param_overrides["specimen_overrides"]
            if not isinstance(sov, dict):
                raise ValueError("param_overrides.specimen_overrides must be a dict keyed by specimen_id")
            clean_sov: dict[str, dict[str, Any]] = {}
            for sid, fields in sov.items():
                if sid not in self.specimens:
                    raise ValueError(f"Unknown specimen_id in specimen_overrides: {sid!r}")
                if not isinstance(fields, dict):
                    raise ValueError(f"specimen_overrides[{sid!r}] must be a dict")
                bad_sk = sorted(k for k in fields if k not in VALID_SPECIMEN_OVERRIDE_KEYS)
                if bad_sk:
                    raise ValueError(
                        f"Unsupported specimen_overrides[{sid!r}] key(s): {bad_sk}. "
                        f"Valid keys: {sorted(VALID_SPECIMEN_OVERRIDE_KEYS)}"
                    )
                clean_sov[sid] = copy.deepcopy(fields)
            out["specimen_overrides"] = clean_sov

        return out

    def simulate_what_if(
        self,
        *,
        plan: list[dict[str, Any]],
        param_overrides: dict[str, Any] | None = None,
        initialization: str = "nominal",
    ) -> dict[str, Any]:
        """Run a hypothetical counterfactual branch on an epistemically isolated clone.

        Supports two initialization modes:
        - 'nominal': cold/unworn datasheet defaults + explicit param_overrides
        - 'estimated_current_state': seeded from Layer 3 estimate_current_state()
          (derived solely from public operational lineage, observations, and elapsed time)
          + explicit param_overrides

        Never mutates committed factory state, rejects unsupported overrides explicitly,
        and NEVER accesses hidden true lot, instrument, or cell parameters.
        """
        if initialization not in ("nominal", "estimated_current_state"):
            raise ValueError(
                f"Unsupported initialization {initialization!r}; use 'nominal' or 'estimated_current_state'"
            )
        ov = self._validate_what_if_overrides(param_overrides)
        est = self.estimate_current_state() if initialization == "estimated_current_state" else None

        init_amb_T = float(est["ambient"]["estimated_temp_C"]) if est is not None else 22.0
        init_amb_RH = float(est["ambient"]["estimated_rh_pct"]) if est is not None else 50.0
        eff_amb_T = float(ov.get("ambient_temp_C", init_amb_T))
        eff_amb_RH = float(ov.get("ambient_rh_pct", init_amb_RH))
        eff_cell_params = NOMINAL_CELL_PARAMS | dict(ov.get("cell_params", {}))

        clone = FactoryWorld(
            seed=10007,  # Fixed deterministic nominal seed
            ambient_temp_C=eff_amb_T,
            ambient_rh_pct=eff_amb_RH,
            circuit_limit_W=self.ambient["circuit_limit_W"],
            co_located_load_W=self.ambient["co_located_load_W"],
            hidden_cell_params=eff_cell_params,
            allow_shared_access=self.allow_shared_access,
            allow_external_labs=self.allow_external_labs,
            operator_rate_usd_hr=self.operator_rate_usd_hr,
            initial_clock_min=self.factory_clock_min,
            scientific_mode=self.scientific_mode,
        )
        clone._hypothetical = True
        applied_machines: dict[str, dict[str, Any]] = {}
        # Copy ONLY public operational status (queues, setups, active nozzles, open orders)
        for aid, eq in self.equipment.items():
            clone.equipment[aid].status = eq.status
            clone.equipment[aid].hidden_offsets = {}  # a forecast assumes instruments that read true
            if aid == "P03":
                clone.equipment[aid].extra["paired"] = eq.extra.get("paired", True)
            if aid == "G02" and "bias_fixture_max_A" in eq.extra:
                clone.equipment[aid].extra["bias_fixture_max_A"] = eq.extra["bias_fixture_max_A"]
            clone.equipment[aid].active_nozzle_mm = eq.active_nozzle_mm
            clone.equipment[aid].active_material_id = eq.active_material_id
            clone.equipment[aid].thermal_cycles = eq.thermal_cycles
            clone.equipment[aid].operating_hours = eq.operating_hours
            clone.equipment[aid].next_free_min = eq.next_free_min
            clone.equipment[aid].last_calibrated_min = eq.last_calibrated_min
            applied_m: dict[str, Any] = {}
            if est is not None:
                if aid in est["ovens"]:
                    oe = est["ovens"][aid]
                    clone.equipment[aid].extra["air"] = float(oe["estimated_air_C"])
                    clone.equipment[aid].extra["sensor"] = float(oe["estimated_sensor_C"])
                    clone.equipment[aid].extra["mode"] = "Idle"
                    clone.equipment[aid].extra["integral"] = 0.0
                    applied_m["oven_initial_air_C"] = oe["estimated_air_C"]
                    applied_m["oven_initial_sensor_C"] = oe["estimated_sensor_C"]
                    applied_m["oven_basis"] = oe["basis"]
                if aid in est["printers"]:
                    pe = est["printers"][aid]
                    clone.equipment[aid].nozzle_wear_um = float(pe["estimated_nozzle_wear_um"])
                    applied_m["nozzle_wear_um"] = pe["estimated_nozzle_wear_um"]
                    applied_m["wear_basis"] = pe["basis"]
            # Apply explicit investigator machine_overrides on top
            if aid in ov.get("machine_overrides", {}):
                mo = ov["machine_overrides"][aid]
                if "nozzle_wear_um" in mo:
                    clone.equipment[aid].nozzle_wear_um = float(mo["nozzle_wear_um"])
                    applied_m["nozzle_wear_um"] = float(mo["nozzle_wear_um"])
                    applied_m["wear_basis"] = "explicit_override"
                if "offsets" in mo:
                    clone.equipment[aid].hidden_offsets = dict(mo["offsets"])
                    applied_m["offsets"] = dict(mo["offsets"])
                if "bias_fixture_max_A" in mo:
                    clone.equipment[aid].extra["bias_fixture_max_A"] = mo["bias_fixture_max_A"]
                    applied_m["bias_fixture_max_A"] = mo["bias_fixture_max_A"]
                if "oven_initial_air_C" in mo:
                    air_v = float(mo["oven_initial_air_C"])
                    clone.equipment[aid].extra["air"] = air_v
                    clone.equipment[aid].extra["sensor"] = float(mo.get("oven_initial_sensor_C", air_v))
                    clone.equipment[aid].extra["mode"] = "Idle"
                    clone.equipment[aid].extra["integral"] = 0.0
                    applied_m["oven_initial_air_C"] = air_v
                    applied_m["oven_initial_sensor_C"] = clone.equipment[aid].extra["sensor"]
                    applied_m["oven_basis"] = "explicit_override"
                elif "oven_initial_sensor_C" in mo:
                    clone.equipment[aid].extra["sensor"] = float(mo["oven_initial_sensor_C"])
                    applied_m["oven_initial_sensor_C"] = float(mo["oven_initial_sensor_C"])
                if "oven_temp_offset_C" in mo:
                    clone.equipment[aid].hidden_machine_modifiers["oven_temp_offset_C"] = float(mo["oven_temp_offset_C"])
                    applied_m["oven_temp_offset_C"] = float(mo["oven_temp_offset_C"])
                if "machine_modifiers" in mo:
                    clone.equipment[aid].hidden_machine_modifiers.update(mo["machine_modifiers"])
                    applied_m["machine_modifiers"] = dict(mo["machine_modifiers"])
            if applied_m:
                applied_machines[aid] = applied_m

        applied_lots: dict[str, dict[str, Any]] = {}
        for lid, lot in self.material_lots.items():
            # Reset moisture & hidden modifiers strictly to nominal / Layer-3 estimate / explicit param_overrides
            nom_m = 0.0
            if lot.material_id == "PA6-CF20":
                nom_m = round(1.15 * (clone.ambient["rh_pct"] / 100.0) ** 1.15 * 0.65, 4)
            elif lot.material_id in ("ABS-GF25", "ASA"):
                nom_m = round(0.35 * (clone.ambient["rh_pct"] / 100.0) ** 1.15 * 0.65, 4)
            init_m = float(est["material_lots"][lid]["estimated_moisture_wt_pct"]) if (est is not None and lid in est["material_lots"]) else nom_m
            eff_m = float(ov.get("lot_moisture_wt_pct", {}).get(lid, init_m))
            lmods = dict(ov.get("lot_modifiers", {}).get(lid, {}))
            clone.material_lots[lid] = MaterialLot(
                lot_id=lot.lot_id,
                material_id=lot.material_id,
                qty_remaining=lot.qty_remaining,
                unit=lot.unit,
                cost_per_unit_usd=lot.cost_per_unit_usd,
                moisture_wt_pct=eff_m,
                pot_life_min=lot.pot_life_min,
                hidden_modifiers=lmods,
            )
            if lid in ov.get("lot_moisture_wt_pct", {}) or lmods or (est is not None and lid in est["material_lots"]):
                applied_lots[lid] = {
                    "moisture_wt_pct": round(eff_m, 5),
                    **({"lot_modifiers": lmods} if lmods else {}),
                }
        for oid, order in self.orders.items():
            clone.orders[oid] = copy.deepcopy(order)

        # Preserve EVERY existing specimen in the counterfactual branch using epistemically clean
        # public nominal / Layer-3 estimated state + explicit investigator param_overrides (ZERO hidden leakage!)
        spec_ov_map = ov.get("specimen_overrides", {})
        amb_clone = float(clone.ambient["temp_C"])
        for sid, sp in self.specimens.items():
            spec_props = MATERIAL_CATALOG[sp.material_id].properties
            n_cells = max(6, min(64, 2 * round(sp.geometry["thickness_mm"] / 1.0 / 2)))
            sp_est = est["specimens"].get(sid) if est is not None else None
            if sp_est is not None:
                t_prof_init = list(sp_est["estimated_T_profile_C"])
                nom_surf = float(sp_est["estimated_surface_C"])
                nom_int = float(sp_est["estimated_interior_C"])
            else:
                nom_T = amb_clone
                for h in reversed(sp.history):
                    if h.get("operation") == "print_fdm":
                        rec = h.get("recipe") or {}
                        nom_T = 0.5 * (float(rec.get("bed_temp_C", 95.0)) + float(rec.get("chamber_temp_C", 55.0)))
                        elapsed_since = max(0.0, self.factory_clock_min - float(h.get("t_min", self.factory_clock_min)))
                        nom_T = amb_clone + (nom_T - amb_clone) * math.exp(-0.025 * elapsed_since)
                        break
                    if h.get("operation") == "heat_treat" and not h.get("oven_skipped") and h.get("steps"):
                        nom_T = float(h["steps"][-1].get("setpoint_C", amb_clone))
                        elapsed_since = max(0.0, self.factory_clock_min - float(h.get("t_min", self.factory_clock_min)))
                        nom_T = amb_clone + (nom_T - amb_clone) * math.exp(-0.025 * elapsed_since)
                        break
                t_prof_init = [round(nom_T, 3)] * n_cells
                nom_surf = round(nom_T, 3)
                nom_int = round(nom_T, 3)
            has_coat = any(h.get("operation") == "mix_and_coat" for h in sp.history)
            clean_state: dict[str, Any] = {
                "surface_C": nom_surf,
                "interior_C": nom_int,
                "T_profile_C": t_prof_init,
                "k_eff_W_mK": float(spec_props.get("k_W_mK", 0.24)),
                "rho_solid_kg_m3": float(spec_props.get("rho_kg_m3", 1180.0)),
                "rho_eff_kg_m3": float(spec_props.get("rho_kg_m3", 1180.0)),
                "cp_J_kgK": float(spec_props.get("cp_J_kgK", 1350.0)),
                "Tg_C": float(spec_props.get("Tg_C", 660.0 if MATERIAL_CATALOG[sp.material_id].family in ("metal", "metal_plate", "magnetic_core", "magnet") else 102.0)),
                "surface_emissivity": 0.94 if any(h.get("rework_action") == "apply_matte_coating" for h in sp.history) else float(spec_props.get("emissivity", spec_props.get("emissivity_bare", 0.94))),
                "mass_g": round(sp.geometry["volume_mm3"] * 1e-9 * float(spec_props.get("rho_kg_m3", 1180.0)) * 1e3, 3),
                "actual_dims_mm": [sp.geometry["length_mm"], sp.geometry["width_mm"], sp.geometry["height_mm"]],
                "void_fraction": 0.02 if sp.manufactured else None,
                "warp_deflection_mm": (
                    float(sp_est["estimated_warp_deflection_mm"])
                    if (sp_est is not None and sp_est.get("estimated_warp_deflection_mm") is not None)
                    else (0.15 if sp.manufactured else None)
                ),
                "residual_stress_frac": 0.35 if sp.manufactured else 0.0,
                "moisture_wt_pct": clone.material_lots[sp.lot_ids[0]].moisture_wt_pct if sp.lot_ids and sp.lot_ids[0] in clone.material_lots else 0.0,
                "cure_fraction": float(sp_est["estimated_cure_fraction"]) if (sp_est is not None and has_coat) else (0.05 if has_coat else 0.0),
                "compliance_mm_per_100N": float(spec_props.get("compliance_mm_per_100N", 0.0)),
            }
            if sp.material_id == "NdFeB_SPS_Powder":
                recipe = next((op["params"] for op in reversed(sp.history)
                               if op["operation"] == "sps_sinter"), None)
                if recipe:
                    lot = clone.material_lots[sp.lot_ids[0]]
                    clean_state.update(_compact_state(
                        sp.geometry, recipe, lot.hidden_modifiers.get("oxygen_shift_wt_pct", 0.),
                    ))
            if sp_est is not None:
                clean_state.update(copy.deepcopy(sp_est["observed_properties"]))
            # Copy ONLY public structural architecture (stripping ALL hidden defects, cure state, k_eff, demag)
            if "layers" in sp.state and "component_ids" not in sp.state:
                clean_layers = []
                for lyr in sp.state["layers"]:
                    cl = copy.deepcopy(lyr)
                    if "nominal_thickness_mm" in cl:
                        cl["thickness_mm"] = cl["nominal_thickness_mm"]
                    if cl.get("kind") == "interface":
                        cl["debond_gap_um"] = 0.0
                        if "cure_fraction" in cl:
                            cl["cure_fraction"] = 0.05
                            if "k_cured_W_mK" in cl:
                                cl["k_W_mK"] = float(cl["k_cured_W_mK"]) * (0.55 + 0.45 * 0.05)
                        if "void_fraction" in cl:
                            cl["void_fraction"] = 0.015
                    clean_layers.append(cl)
                clean_state["layers"] = clean_layers
            if "magnets" in sp.state:
                clean_mags = []
                for m in sp.state["magnets"]:
                    cm = copy.deepcopy(m)
                    cm["irreversible_br_loss_frac"] = 0.0
                    clean_mags.append(cm)
                clean_state["magnets"] = clean_mags
            if "shapers" in sp.state:
                clean_state["shapers"] = copy.deepcopy(sp.state["shapers"])
            for pub_key in (
                "clamp_force_N", "heater_R_ohm", "heatsink_R_th_K_W", "has_thermal_cutoff_G14",
                "core_material", "wire_material", "core_lot_id", "wire_lot_id", "turns_primary", "turns_secondary",
                "uncured_epoxy_mixed_min", "pot_life_min", "cure_Ea_J_mol", "cure_order_n",
            ):
                if pub_key in sp.state:
                    clean_state[pub_key] = copy.deepcopy(sp.state[pub_key])
            if "turns_primary" in clean_state:
                clean_state["air_gap_mm"] = _declared_gap_mm(sp)
            if "core_material" in clean_state:
                clean_state["coupling_k"] = 0.95
                core_lot = clone.material_lots.get(clean_state.get("core_lot_id"))
                clean_state["lot_mu_factor"] = core_lot.hidden_modifiers.get("mu_factor", 1.) if core_lot else 1.
                clean_state["solder_contact_ohm"] = 0.012
                if "turns_primary" in clean_state and not (sp_est and "mass_g" in sp_est["observed_properties"]):
                    clean_state["mass_g"] = _winding_mass_g(clean_state)
            if has_coat or "uncured_epoxy_mixed_min" in clean_state:
                # Reconstruct nominal resin properties + nominal cure progression from public heat_treat history ONLY
                rprops = _coating_props(sp.history, clone.material_lots)
                for op in sp.history:
                    if op["operation"] == "mix_and_coat" and "nominal_film_g" in op:
                        if not (sp_est and "mass_g" in sp_est["observed_properties"]):
                            clean_state["mass_g"] += op["nominal_film_g"]
                        if not (sp_est and "actual_dims_mm" in sp_est["observed_properties"]):
                            clean_state["actual_dims_mm"][2] += op["nominal_thickness_mm"]
                clean_state["cure_A_per_s"] = float(rprops.get("cure_A_per_s", 2.0e5))
                clean_state["cure_Ea_J_mol"] = float(rprops.get("cure_Ea_J_mol", 56000.0))
                clean_state["cure_order_n"] = float(rprops.get("cure_order_n", 1.5))
                clean_state["Tg_C"] = float(rprops.get("Tg_cured_C", 88.0))
                # If public heat_treat steps already ran after mix_and_coat, advance nominal cure strictly using NOMINAL params!
                saw_coat = False
                for h in sp.history if est is None else ():
                    if h.get("operation") == "mix_and_coat":
                        saw_coat = True
                        clean_state["cure_fraction"] = 0.05
                    elif saw_coat and h.get("operation") == "heat_treat" and not h.get("oven_skipped") and h.get("steps"):
                        th_nom = simulate_thermal_step(
                            T_profile_C=[amb_clone] * n_cells,
                            thickness_mm=thermal_thickness_mm(sp.material_id, sp.geometry),
                            k_W_mK=clean_state["k_eff_W_mK"],
                            rho_kg_m3=clean_state["rho_eff_kg_m3"],
                            cp_J_kgK=clean_state["cp_J_kgK"],
                            ambient_C=amb_clone,
                            mode="oven",
                            duration_min=sum(float(st["minutes"]) for st in h["steps"]),
                            oven_steps=h["steps"],
                            preheat_min=float(h.get("preheat_min", 0.0)),
                            fan_pct=float(h.get("fan_pct", 100.0)),
                            flap_pct=float(h.get("flap_pct", 0.0)),
                            cell_params=clone.hidden_cell_params,
                            material_state=clean_state,
                        )
                        clean_state["cure_fraction"] = th_nom["cure_fraction"]
                        for cl in clean_state.get("layers", []):
                            if "cure_fraction" in cl:
                                cl["cure_fraction"] = th_nom["cure_fraction"]
                                if "k_cured_W_mK" in cl:
                                    cl["k_W_mK"] = float(cl["k_cured_W_mK"]) * (0.55 + 0.45 * th_nom["cure_fraction"])
            if sid in spec_ov_map and isinstance(spec_ov_map[sid], dict):
                _apply_state(clean_state, spec_ov_map[sid], sp.geometry)
            clone.specimens[sid] = Specimen(
                specimen_id=sp.specimen_id,
                kind=sp.kind,
                material_id=sp.material_id,
                lot_ids=list(sp.lot_ids),
                geometry=copy.deepcopy(sp.geometry),
                location=sp.location,
                status=sp.status,
                manufactured=sp.manufactured,
                assigned_order_id=sp.assigned_order_id,
                created_min=sp.created_min,
                state=clean_state,
                history=copy.deepcopy(sp.history),
                height_check=copy.deepcopy(sp.height_check),
                measurements=[],  # Do not leak raw historical measurements inside clone state
            )
        # Rebuild composed layers only from estimated or nominal components.
        mounted_on = next(
            (ev["details"].get("target_id") for ev in reversed(self.lineage)
             if ev["event_type"] == "measure" and ev["machine_id"] == "G09_TMP"), None
        )
        for sid, original in self.specimens.items():
            sp = clone.specimens[sid]
            if original.state.get("component_ids"):
                links = [{"specimen_id": layer["specimen_id"], "name": layer["name"]}
                         for layer in original.state["layers"]]
                sp.state.update(plate_stack(clone.specimens, sp, links, replay=True))
            elif not (sp.state.get("layers") or sp.state.get("heater_R_ohm")):
                continue
            if est is not None:
                sp.state.update(copy.deepcopy(est["specimens"][sid]["observed_properties"]))
                restore_stack_temperatures(
                    sp, original.measurements, clone.factory_clock_min, amb_clone,
                    tmp117_target_id=mounted_on,
                )
            if sid in spec_ov_map:
                _apply_state(sp.state, spec_ov_map[sid], sp.geometry)
        clone._seq = self._seq

        step_results = []
        for idx, step in enumerate(plan):
            act = step.get("action")
            try:
                known = {
                    "create_specimen": {"kind","material_id","lot_id","geometry","assigned_order_id","initial_state","specimen_id"},
                    "run_operation": {"operation","params"}, "measure": {"instrument_id","target_id","config"},
                    "manage_order": {"command","params"},
                }
                extra = step.keys() - known.get(act, set()) - {"action"}
                if extra:
                    raise ValueError(f"Unsupported {act} fields: {sorted(extra)}")
                if act == "create_specimen":
                    r = clone.create_specimen(
                        kind=step.get("kind", "polymer_part"),
                        material_id=step["material_id"],
                        lot_id=step.get("lot_id"),
                        geometry=step.get("geometry"),
                        assigned_order_id=step.get("assigned_order_id"),
                        initial_state=step.get("initial_state"),
                        specimen_id=step.get("specimen_id"),
                    )
                elif act == "run_operation":
                    r = clone.run_operation(step["operation"], step.get("params") or {})
                elif act == "measure":
                    r = clone.measure(
                        instrument_id=step["instrument_id"],
                        target_id=step.get("target_id"),
                        config=step.get("config"),
                    )
                elif act == "manage_order":
                    r = clone.manage_order(step["command"], step.get("params") or {})
                else:
                    r = {"status": "rejected", "reason": f"Unsupported what-if step action: {act!r}"}
            except Exception as exc:
                r = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            step_results.append({"step": idx, "action": act, "result": r})

        uncertainty_notes = [
            "Hidden true cell parameters (h_oven, oven_gradient, sensor_lag, lot modifiers, probe offsets) are NOT accessed by simulate_what_if.",
        ]
        if initialization == "nominal":
            uncertainty_notes.append(
                "Initialized at cold/unworn datasheet nominals (pass initialization='estimated_current_state' to include estimated residual oven warmth, printer wear, and lot moisture from public records)."
            )
        else:
            uncertainty_notes.append(
                f"Initialized from Layer 3 public-record state estimate (ambient source={est['ambient']['source']}, +/-{est['ambient']['temp_uncertainty_C']} C, +/-{est['ambient']['rh_uncertainty_pct']}% RH)."
            )

        return {
            "status": "ok",
            "branch": "counterfactual_what_if",
            "initialization": initialization,
            "committed_factory_mutated": False,
            "evidence_class": "assumed_physical_behavior",
            "applied_assumptions": {
                "ambient_temp_C": round(eff_amb_T, 3),
                "ambient_rh_pct": round(eff_amb_RH, 3),
                "cell_params_overridden": dict(ov.get("cell_params", {})),
                "machines": applied_machines,
                "lots": applied_lots,
                "specimen_overrides": sorted(spec_ov_map.keys()),
            },
            "uncertainty_notes": uncertainty_notes,
            "note": "Computed using nominal datasheet physics + initialization + validated param_overrides only; hidden true factory parameters were NOT accessed.",
            "step_results": step_results,
            "projected_economics": clone.economics_summary(),
            "projected_clock_min": round(clone.factory_clock_min, 2),
        }

    # ------------------------------------------------------------------
    # Action 6: manage_order
    # ------------------------------------------------------------------
    def manage_order(self, command: str, params: dict[str, Any]) -> dict[str, Any]:
        cmd = command.strip()
        target = self.specimens.get(str(params.get("specimen_id", "")))
        if target and target.status == "incorporated":
            raise ValueError(f"Component belongs to {target.location}")
        if cmd == "accept":
            oid = str(params["order_id"])
            order = self.orders[oid]
            order.status = "accepted"
            self._record_lineage("order_accepted", order_id=oid, details={"reason": params.get("reason", "")})
            return {"status": "ok", "order": order.public_dict(scientific_mode=self.scientific_mode)}
        if cmd == "decline":
            oid = str(params["order_id"])
            order = self.orders[oid]
            order.status = "declined"
            self._record_lineage("order_declined", order_id=oid, details={"reason": params.get("reason", "")})
            return {"status": "ok", "order": order.public_dict(scientific_mode=self.scientific_mode)}
        if cmd == "deliver_specimen":
            oid = str(params["order_id"])
            sid = str(params["specimen_id"])
            order = self.orders[oid]
            sp = self.specimens[sid]
            if order.status in ("completed", "declined") or len(order.delivered_specimens) >= order.qty_required:
                return {"status": "rejected", "reason": f"Order {oid} is already {order.status} and cannot accept more deliveries"}
            if sp.status == "shipped" or sid in order.delivered_specimens:
                return {"status": "rejected", "reason": f"Specimen {sid} has already been delivered/shipped and cannot be delivered again"}
            if sp.status in ("scrapped", "quarantined"):
                return {"status": "rejected", "reason": f"Specimen {sid} is {sp.status} and cannot be delivered"}
            if not sp.manufactured:
                return {"status": "rejected", "reason": f"Specimen {sid} has not been manufactured and cannot be delivered"}
            sp.status = "shipped"
            sp.assigned_order_id = oid
            order.delivered_specimens.append(sid)
            if not self.scientific_mode:
                self.economics["revenue_usd"] += order.unit_price_usd
                if self.factory_clock_min > order.due_min and order.late_penalty_per_min > 0:
                    self.economics["late_penalty_usd"] += (self.factory_clock_min - order.due_min) * order.late_penalty_per_min
            if len(order.delivered_specimens) >= order.qty_required:
                order.status = "completed"
            self._record_lineage("deliver_specimen", specimen_id=sid, order_id=oid, details={"t_min": round(self.factory_clock_min, 2)})
            return {"status": "ok", "order": order.public_dict(scientific_mode=self.scientific_mode), "economics": self.economics_summary()}
        if cmd == "quarantine_specimen":
            sid = str(params["specimen_id"])
            sp = self.specimens[sid]
            sp.status = "quarantined"
            self._record_lineage("quarantine_specimen", specimen_id=sid, details={"reason": params.get("reason", "")})
            return {"status": "ok", "specimen_id": sid, "specimen_status": sp.status}
        raise ValueError(f"Unsupported manage_order command: {cmd!r}")

    # ------------------------------------------------------------------
    # Action 7: freeze_prediction
    # ------------------------------------------------------------------
    def freeze_prediction(self, payload: dict[str, Any], *, persist=None) -> dict[str, Any]:
        record = {
            "prediction_id": f"PRED-{self._seq + 1:04d}",
            "frozen_utc": _utc(),
            "factory_clock_min": round(self.factory_clock_min, 3),
            "evidence_class": "assumed_physical_behavior",
            "payload": copy.deepcopy(payload),
        }
        canonical = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        record["sha256"] = digest
        check = payload.get("height_check")
        if "height_check" in payload:
            if not isinstance(check, dict) or check.keys() != {"specimen_id", "height_mm", "tolerance_mm"}:
                raise ValueError("height_check needs specimen_id, height_mm and tolerance_mm")
            sp = self.specimens.get(check["specimen_id"])
            if not printed_height_support(sp):
                raise ValueError("A height check needs an available printed plate")
            if any(type(v) not in (float, int) or v <= 0 for v in (check["height_mm"], check["tolerance_mm"])):
                raise ValueError("Use a positive height and tolerance in mm")
        if persist is not None:
            persist(record)
        self._seq += 1
        self.predictions.append(record)
        if check:
            sp.height_check = height_check(sp, record, check)
        self._record_lineage("freeze_prediction", details={"prediction_id": record["prediction_id"], "sha256": digest})
        return {"status": "ok", **{k: v for k, v in record.items() if k != "payload"}}

    # ------------------------------------------------------------------
    # Action 8: conclude
    # ------------------------------------------------------------------
    def conclude(self, payload: dict[str, Any]) -> dict[str, Any]:
        record = {
            "decision_id": self._next_id("DEC"),
            "concluded_utc": _utc(),
            "factory_clock_min": round(self.factory_clock_min, 3),
            "payload": payload,
            "economics_at_conclusion": self.economics_summary(),
        }
        canonical = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
        record["sha256"] = hashlib.sha256(canonical).hexdigest()
        self.decisions.append(record)
        self._record_lineage("conclude", details={"decision_id": record["decision_id"], "decision": payload.get("decision"), "sha256": record["sha256"]})
        return {"status": "ok", "decision_id": record["decision_id"], "sha256": record["sha256"], "economics": record["economics_at_conclusion"]}
