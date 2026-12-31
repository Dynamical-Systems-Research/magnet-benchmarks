"""Typed, JSON-serializable schemas for lab telemetry and process simulation."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Literal, TypeVar, get_args

T = TypeVar("T")

SCHEMA_VERSION = "0.1.0"

AdhesionAid = Literal["none", "nano_polymer", "magigoo_pa"]
FeedPath = Literal["external", "box"]
AvailabilityStatus = Literal[
    "unverified",
    "commissioned",
    "on_hand_uncommissioned",
    "in_transit_unverified",
    "absent",
]

_ADHESION_AIDS = frozenset(get_args(AdhesionAid))
_FEED_PATHS = frozenset(get_args(FeedPath))
_AVAILABILITY_STATUSES = frozenset(get_args(AvailabilityStatus))


def require_finite(value: Any, name: str) -> float:
    """Validate that value is a real finite number (rejecting bool, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def require_positive(value: Any, name: str) -> float:
    """Validate that value is a strictly positive finite float."""
    num = require_finite(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be positive, got {num}")
    return num


def require_non_negative(value: Any, name: str) -> float:
    """Validate that value is a non-negative finite float."""
    num = require_finite(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be non-negative, got {num}")
    return num


def require_fraction(value: Any, name: str) -> float:
    """Validate that value is a finite float in [0.0, 1.0]."""
    num = require_finite(value, name)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {num}")
    return num


def require_non_empty_str(value: Any, name: str) -> str:
    """Validate that value is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _normalize_fields(record: object, validate: Callable[[Any, str], Any], *names: str) -> None:
    """Validate each named field and store its normalized value during frozen dataclass init."""
    for name in names:
        object.__setattr__(record, name, validate(getattr(record, name), name))


def _normalize_str_list(values: Any, name: str) -> list[str]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of strings")
    return [require_non_empty_str(item, f"{name}[]") for item in values]


def _normalize_float_tuple(values: Any, name: str, length: int) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f"{name} must have length {length}")
    return tuple(require_finite(v, f"{name}[]") for v in values)


@dataclass(frozen=True)
class MachineConfig:
    """Hardware kinematics, thermal envelopes, shaper, and facility power limits."""

    machine_id: str
    kinematics: str
    nozzle_diameter_mm: float
    max_nozzle_temp_C: float
    max_bed_temp_C: float
    max_chamber_temp_C: float
    max_accel_mm_s2: float
    max_vel_mm_s: float
    square_corner_velocity_mm_s: float = 8.0
    minimum_cruise_ratio: float = 0.5
    shaper_freq_x_hz: float = 54.4
    shaper_freq_y_hz: float = 48.0
    damping_ratio: float = 0.1
    bed_mesh_ptp_mm: float = 0.602
    z_offset_mm: float = -0.075
    has_active_chamber: bool = True
    has_box_feed: bool = False
    power_circuit_limit_W: float = 1800.0
    shaper_type_x: str = "mzv"
    shaper_type_y: str = "mzv"
    max_z_vel_mm_s: float = 20.0
    max_z_accel_mm_s2: float = 500.0
    pressure_advance_s: float = 0.032
    smooth_time_s: float = 0.03
    filament_diameter_mm: float = 1.75
    bed_mesh_min_mm: tuple[float, float] = (15.0, 15.0)
    bed_mesh_max_mm: tuple[float, float] = (305.0, 305.0)
    axis_min_mm: tuple[float, float, float] = (-7.0, -5.0, -5.0)
    axis_max_mm: tuple[float, float, float] = (326.0, 340.0, 310.0)
    bed_heater_power_W: float = 1050.0
    chamber_heater_power_W: float = 450.0
    melt_zone_length_mm: float = 18.0
    max_extruder_force_N: float = 65.0
    firmware_scaled_max_nozzle_temp_C: float = 370.0
    firmware_scaled_max_bed_temp_C: float = 120.0
    firmware_scaled_max_chamber_temp_C: float = 65.0

    def __post_init__(self) -> None:
        _normalize_fields(
            self,
            require_non_empty_str,
            "machine_id",
            "kinematics",
            "shaper_type_x",
            "shaper_type_y",
        )
        _normalize_fields(
            self,
            require_positive,
            "nozzle_diameter_mm",
            "max_nozzle_temp_C",
            "max_bed_temp_C",
            "max_chamber_temp_C",
            "max_accel_mm_s2",
            "max_vel_mm_s",
            "square_corner_velocity_mm_s",
            "shaper_freq_x_hz",
            "shaper_freq_y_hz",
            "damping_ratio",
            "power_circuit_limit_W",
            "max_z_vel_mm_s",
            "max_z_accel_mm_s2",
            "smooth_time_s",
            "filament_diameter_mm",
            "bed_heater_power_W",
            "chamber_heater_power_W",
            "melt_zone_length_mm",
            "max_extruder_force_N",
            "firmware_scaled_max_nozzle_temp_C",
            "firmware_scaled_max_bed_temp_C",
            "firmware_scaled_max_chamber_temp_C",
        )
        _normalize_fields(self, require_fraction, "minimum_cruise_ratio")
        _normalize_fields(self, require_non_negative, "bed_mesh_ptp_mm", "pressure_advance_s")
        _normalize_fields(self, require_finite, "z_offset_mm")
        if not isinstance(self.has_active_chamber, bool) or not isinstance(self.has_box_feed, bool):
            raise TypeError("has_active_chamber and has_box_feed must be booleans")
        object.__setattr__(
            self,
            "bed_mesh_min_mm",
            _normalize_float_tuple(self.bed_mesh_min_mm, "bed_mesh_min_mm", 2),
        )
        object.__setattr__(
            self,
            "bed_mesh_max_mm",
            _normalize_float_tuple(self.bed_mesh_max_mm, "bed_mesh_max_mm", 2),
        )
        object.__setattr__(
            self, "axis_min_mm", _normalize_float_tuple(self.axis_min_mm, "axis_min_mm", 3)
        )
        object.__setattr__(
            self, "axis_max_mm", _normalize_float_tuple(self.axis_max_mm, "axis_max_mm", 3)
        )


@dataclass(frozen=True)
class FeedstockSpec:
    """Thermophysical, rheological, moisture-transport, and feed compatibility properties."""

    material_id: str
    polymer_family: str
    filler_type: str
    filler_wt_frac: float
    filler_fiber_length_mm: float
    rho_solid_kg_m3: float
    k_th_W_mK: float
    cp_J_kgK: float
    cte_xy_ppm_K: float
    cte_z_ppm_K: float
    Tg_C: float
    Tm_C: float | None
    E_modulus_GPa: float
    sigma_yield_MPa: float
    power_law_K_Pa_sn: float
    power_law_n: float
    moisture_diffusivity_m2_s: float
    rh_saturation_wt_pct: float
    box_supported: bool
    cost_usd_per_kg: float

    def __post_init__(self) -> None:
        _normalize_fields(
            self, require_non_empty_str, "material_id", "polymer_family", "filler_type"
        )
        _normalize_fields(self, require_fraction, "filler_wt_frac")
        _normalize_fields(
            self,
            require_non_negative,
            "filler_fiber_length_mm",
            "moisture_diffusivity_m2_s",
            "rh_saturation_wt_pct",
            "cost_usd_per_kg",
        )
        _normalize_fields(
            self,
            require_positive,
            "rho_solid_kg_m3",
            "k_th_W_mK",
            "cp_J_kgK",
            "cte_xy_ppm_K",
            "cte_z_ppm_K",
            "E_modulus_GPa",
            "sigma_yield_MPa",
            "power_law_K_Pa_sn",
            "power_law_n",
        )
        _normalize_fields(self, require_finite, "Tg_C")
        if self.Tm_C is not None:
            object.__setattr__(self, "Tm_C", require_positive(self.Tm_C, "Tm_C"))
        if not isinstance(self.box_supported, bool):
            raise TypeError("box_supported must be a bool")


@dataclass(frozen=True)
class ProcessRecipe:
    """Controllable QIDI Plus5 thermal, kinematic, extrusion, and conditioning recipe."""

    nozzle_temp_C: float
    bed_temp_C: float
    chamber_temp_C: float
    volumetric_flow_mm3_s: float
    print_speed_mm_s: float
    accel_mm_s2: float
    layer_height_mm: float
    first_layer_height_mm: float
    line_width_mm: float
    part_cooling_fan_frac: float
    aux_fan_frac: float
    chamber_circ_fan_frac: float
    pressure_advance_s: float
    smooth_time_s: float = 0.03
    adhesion_aid: AdhesionAid = "none"
    feed_path: FeedPath = "external"
    pre_dry_hours: float = 0.0
    pre_dry_temp_C: float = 25.0

    def __post_init__(self) -> None:
        _normalize_fields(
            self,
            require_positive,
            "nozzle_temp_C",
            "volumetric_flow_mm3_s",
            "print_speed_mm_s",
            "accel_mm_s2",
            "layer_height_mm",
            "first_layer_height_mm",
            "line_width_mm",
            "smooth_time_s",
        )
        _normalize_fields(
            self,
            require_non_negative,
            "bed_temp_C",
            "chamber_temp_C",
            "pressure_advance_s",
            "pre_dry_hours",
        )
        _normalize_fields(
            self, require_fraction, "part_cooling_fan_frac", "aux_fan_frac", "chamber_circ_fan_frac"
        )
        if self.adhesion_aid not in _ADHESION_AIDS:
            raise ValueError(
                f"adhesion_aid must be one of {sorted(_ADHESION_AIDS)}, got {self.adhesion_aid!r}"
            )
        if self.feed_path not in _FEED_PATHS:
            raise ValueError(
                f"feed_path must be one of {sorted(_FEED_PATHS)}, got {self.feed_path!r}"
            )
        _normalize_fields(self, require_finite, "pre_dry_temp_C")


@dataclass(frozen=True)
class ObservabilityChannel:
    """Physical instrument channel, uncertainty model, readiness state, and known blind spots."""

    asset_id: str
    measurand: str
    units: str
    sampling_hz: float
    noise_sigma: float
    calibration_bias_sigma: float
    availability: AvailabilityStatus
    blind_spots: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _normalize_fields(self, require_non_empty_str, "asset_id", "measurand", "units")
        _normalize_fields(
            self, require_non_negative, "sampling_hz", "noise_sigma", "calibration_bias_sigma"
        )
        if self.availability not in _AVAILABILITY_STATUSES:
            raise ValueError(
                f"availability must be one of {sorted(_AVAILABILITY_STATUSES)}, got {self.availability!r}"
            )
        _normalize_fields(self, _normalize_str_list, "blind_spots")


@dataclass(frozen=True)
class SimulationOutcome:
    """Coupled physics simulation output for one machine-feedstock-recipe evaluation."""

    material_id: str
    nozzle_diameter_mm: float
    feasible: bool
    failure_modes: list[str]
    melt_capacity_mm3_s: float
    nozzle_pressure_drop_MPa: float
    graetz_number: float
    interlayer_weld_strength_frac: float
    void_fraction: float
    warp_deflection_mm: float
    adhesion_margin_ratio: float
    moisture_wt_pct_printed: float
    peak_power_W: float
    ringing_overshoot_frac: float
    heat_creep_margin_C: float
    dimensionless_groups: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _normalize_fields(self, require_non_empty_str, "material_id")
        _normalize_fields(self, require_positive, "nozzle_diameter_mm")
        if not isinstance(self.feasible, bool):
            raise TypeError("feasible must be a bool")
        _normalize_fields(self, _normalize_str_list, "failure_modes")
        _normalize_fields(
            self,
            require_non_negative,
            "melt_capacity_mm3_s",
            "nozzle_pressure_drop_MPa",
            "graetz_number",
            "void_fraction",
            "warp_deflection_mm",
            "adhesion_margin_ratio",
            "moisture_wt_pct_printed",
            "peak_power_W",
            "ringing_overshoot_frac",
        )
        _normalize_fields(self, require_fraction, "interlayer_weld_strength_frac")
        _normalize_fields(self, require_finite, "heat_creep_margin_C")
        if not isinstance(self.dimensionless_groups, dict):
            raise TypeError("dimensionless_groups must be a dict")
        cleaned_groups = {
            require_non_empty_str(k, "dimensionless_groups key"): require_finite(
                v, f"dimensionless_groups[{k!r}]"
            )
            for k, v in self.dimensionless_groups.items()
        }
        object.__setattr__(self, "dimensionless_groups", cleaned_groups)
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict")


@dataclass(frozen=True)
class McpControlSurface:
    """Mapped MCP / REST capability surface with explicit read-only vs gated actuation split."""

    server_id: str
    source_repo: str
    transport: str
    target_scope: str
    read_only_tools: list[str]
    gated_actuation_tools: list[str]
    firmware_guards: list[str]
    allow_write_in_campaign: bool = False

    def __post_init__(self) -> None:
        _normalize_fields(
            self, require_non_empty_str, "server_id", "source_repo", "transport", "target_scope"
        )
        _normalize_fields(
            self, _normalize_str_list, "read_only_tools", "gated_actuation_tools", "firmware_guards"
        )
        if not isinstance(self.allow_write_in_campaign, bool):
            raise TypeError("allow_write_in_campaign must be a bool")
        self.assert_campaign_readonly()

    def assert_campaign_readonly(self) -> None:
        """Enforce read-only campaign guard at instantiation and serialization boundaries."""
        if self.allow_write_in_campaign:
            raise ValueError("allow_write_in_campaign must be False during read-only campaigns")


def _validate_json_tree(value: Any, path: str = "root") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return value
    if isinstance(value, tuple):
        return [_validate_json_tree(v, f"{path}[]") for v in value]
    if isinstance(value, list):
        return [_validate_json_tree(v, f"{path}[]") for v in value]
    if isinstance(value, dict):
        return {
            require_non_empty_str(k, f"{path} key")
            if isinstance(k, str)
            else str(k): _validate_json_tree(v, f"{path}.{k}")
            for k, v in value.items()
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _validate_json_tree(asdict(value), path)
    raise TypeError(f"Unsupported value at {path}: {type(value).__name__}")


def to_dict(obj: Any) -> dict[str, Any]:
    """Convert a schema dataclass to a finite-validated JSON-serializable dict."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"to_dict expects a dataclass instance, got {type(obj).__name__}")
    out = _validate_json_tree(asdict(obj), type(obj).__name__)
    assert isinstance(out, dict)
    return out


def from_dict(cls: type[T], payload: dict[str, Any]) -> T:
    """Reconstruct and validate a schema dataclass from a dict payload."""
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass type")
    if not isinstance(payload, dict):
        raise TypeError(f"from_dict expects a dict payload, got {type(payload).__name__}")

    unknown = set(payload) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown field(s) for {cls.__name__}: {sorted(unknown)}")

    if cls is MachineConfig:
        for name in ("bed_mesh_min_mm", "bed_mesh_max_mm", "axis_min_mm", "axis_max_mm"):
            if name in payload and not isinstance(payload[name], (list, tuple)):
                raise TypeError(f"{name} must be a list or tuple")
    return cls(**payload)


def dumps_json(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize a schema dataclass (or JSON tree) strictly with allow_nan=False."""
    data = (
        to_dict(obj)
        if is_dataclass(obj) and not isinstance(obj, type)
        else _validate_json_tree(obj)
    )
    return json.dumps(data, indent=indent, allow_nan=False) + "\n"


def loads_json(cls: type[T], text: str) -> T:
    """Deserialize a JSON string into a validated schema dataclass."""
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object for {cls.__name__}, got {type(payload).__name__}")
    return from_dict(cls, payload)


__all__ = [
    "SCHEMA_VERSION",
    "AdhesionAid",
    "AvailabilityStatus",
    "FeedPath",
    "FeedstockSpec",
    "MachineConfig",
    "McpControlSurface",
    "ObservabilityChannel",
    "ProcessRecipe",
    "SimulationOutcome",
    "dumps_json",
    "from_dict",
    "loads_json",
    "require_finite",
    "require_fraction",
    "require_non_empty_str",
    "require_non_negative",
    "require_positive",
    "to_dict",
]
