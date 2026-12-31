"""What each simulated item is for, with a worked example in public API requests.

Every example starts from an empty lab and ends on the item it describes.
tests/test_factory_zero_usage.py runs all of them.
"""

from __future__ import annotations

import copy
from typing import Any


def _make(sid, kind, material, *dims, **extra):
    return {"action": "create_specimen", "specimen_id": sid, "kind": kind, "material_id": material,
            "geometry": dict(zip(("length_mm", "width_mm", "height_mm"), dims)), **extra}


def _run(operation, **params):
    return {"action": "run_operation", "operation": operation, "params": params}


def _read(instrument, target=None, **config):
    out: dict[str, Any] = {"action": "measure", "instrument_id": instrument}
    if target:
        out["target_id"] = target
    if config:
        out["config"] = config
    return out


def _print(machine="P01"):
    material, heat = "ABS-GF25", {"nozzle_temp_C": 270, "bed_temp_C": 100, "chamber_temp_C": 60}
    if machine != "P01":  # open printers have no heated chamber
        material, heat = "Conductive-PLA", {"nozzle_temp_C": 220, "bed_temp_C": 60}
    return [_make("plate", "polymer_part", material, 30, 25, 2),
            _run("print_fdm", specimen_id="plate", machine_id=machine, **heat,
                 print_speed_mm_s=60, adhesion_aid="nano_polymer")]


_PLATE = _print()
_COIL = [_make("coil", "wound_inductor", "KoolMu_0070932A7", 24, 24, 9),
         _run("wind_coil", specimen_id="coil", turns_primary=20, turns_secondary=10)]
_HEATER = [_make("heater", "thermal_stack", "MIC6_Al", 50, 50, 10),
           _run("assemble_stack", specimen_id="heater", clamp_force_N=50, heater_R_ohm=10)]
_PLACED = [_make("block", "magnet_assembly", "NdFeB_SPS_Powder", 10, 10, 10),
           _run("assemble_stack", specimen_id="block", magnets=[
               {"center_mm": [0, 0, -5], "dims_mm": [10, 10, 10], "Br_T": 1.2, "polarity": 1}])]
_MAGNET = _make("magnet", "magnet_assembly", "NdFeB_SPS_Powder", 1.5, 1.5, 1.5,
                initial_state={"Br_T": 1.2, "Hci_kOe": 12.0})
_COMPACT = _make("compact", "sps_compact", "NdFeB_SPS_Powder", 3, 3, 3)


def _sinter(machine):
    return [_COMPACT, _run("sps_sinter", specimen_id="compact", machine_id=machine, temp_C=750, hold_min=5, pressure_MPa=50)]


# role, purpose, worked example
_USES: dict[str, tuple[str, str, list[dict[str, Any]]]] = {
    "P01": ("make", "Print a polymer part. The heated chamber suits ABS and nylon.", _PLATE),
    "SH31": ("make", "Print a small part in PLA or similar. The open frame has no heated chamber.", _print("SH31")),
    "SIM_QIDI_B": ("make", "Repeat a print on a different, worn printer to see whether a recipe transfers.", _print("SIM_QIDI_B")),
    "C05": ("make", "Mix and dispense resin. Runs together with C06.", [_make("film", "polymer_part", "EpoxAmite_103_SLOW", 40, 40, 1), _run("mix_and_coat", specimen_id="film", machine_id="C05", gap_um=250)]),
    "C06": ("make", "Draw a wet resin film at a set gap. Runs together with C05.", [_make("film", "polymer_part", "EpoxAmite_103_SLOW", 40, 40, 1), _run("mix_and_coat", specimen_id="film", machine_id="C06", gap_um=250)]),
    "X02": ("make", "Wind a coil, or change its turns and solder joints.", _COIL),
    "FIX01": ("make", "Clamp a stack, place magnets, or rework an assembled part.", _HEATER),
    "H01_RPI_SPS": ("make", "Sinter a powder compact at an outside lab. Adds ten days.", _sinter("H01_RPI_SPS")),
    "SIM_SPS_A": ("make", "Sinter a powder compact in the reference virtual press.", _sinter("SIM_SPS_A")),
    "SIM_SPS_B": ("make", "Repeat a sinter on a press whose temperature reading is offset.", _sinter("SIM_SPS_B")),
    "P03": ("process", "Dry a filament lot before printing.", [_run("dry_feedstock", lot_id="LOT-ABS-GF25-01", machine_id="P03", temp_C=65, hours=4)]),
    "OV01": ("process", "Heat a part, or dry a filament lot, in a fan oven.", [*_PLATE, _run("heat_treat", specimen_id="plate", machine_id="OV01", steps=[{"setpoint_C": 60, "minutes": 30}])]),
    "SIM_UF30_B": ("process", "Repeat an oven run in a less even oven to see whether a recipe transfers.", [*_PLATE, _run("heat_treat", specimen_id="plate", machine_id="SIM_UF30_B", steps=[{"setpoint_C": 60, "minutes": 30}])]),
    "G01": ("measure", "Record its own terminal temperature, or the power reaching a heater through a shunt.", [_read("G01", mode="internal_cjc", samples=30)]),
    "G03": ("measure", "Read surface, interior and air temperature with up to five probes.", [*_PLATE, _read("G03", "plate")]),
    "G04": ("measure", "Read room temperature and humidity.", [_read("G04")]),
    "SH68": ("measure", "Read the shared room's temperature and humidity.", [_read("SH68")]),
    "G09_TMP": ("measure", "Read one contact temperature more finely than a thermocouple.", [*_PLATE, _read("G09_TMP", "plate", thermal_paste=True)]),
    "G09_HALL": ("measure", "Map the field around placed magnets in three axes at chosen points.", [*_PLACED, _read("G09_HALL", "block", position_mm=[0, 0, 10])]),
    "G02": ("measure", "Read inductance and impedance of a wound coil against frequency.", [*_COIL, _read("G02", "coil", frequencies_Hz=[10000])]),
    "G06": ("measure", "Drive a heater or winding and read the voltage and current shown.", [*_HEATER, _read("G06", "heater", load="heater", voltage_V=5, current_limit_A=1, duration_s=60)]),
    "G08": ("measure", "Read the capacitance of a thin insulating part.", [*_PLATE, _read("G08", "plate")]),
    "G10": ("measure", "Read the clamp force on an assembled stack, up to 445 N.", [*_HEATER, _read("G10", "heater")]),
    "G13": ("measure", "Read a very small force, below 0.98 N.", [*_HEATER, _read("G13", "heater", applied_force_N=0.5)]),
    "B01": ("measure", "Weigh a part, or find its density.", [*_PLATE, _read("B01", "plate")]),
    "SH17": ("measure", "Weigh a part on the shared balance to check B01.", [*_PLATE, _read("SH17", "plate")]),
    "F01": ("measure", "Read thickness up to 25.4 mm.", [*_PLATE, _read("F01", "plate")]),
    "F02": ("measure", "Read length, width, height and overall warp.", [*_PLATE, _read("F02", "plate")]),
    "X03": ("measure", "Read warp, or how far a part bends under a load.", [*_PLATE, _read("X03", "plate", applied_load_N=5)]),
    "F03": ("measure", "Inspect a printed surface for bead width, pits and lifting edges.", [*_PLATE, _read("F03", "plate", scale_calibrated=True)]),
    "G15": ("measure", "Read apparent surface temperature without contact.", [*_PLATE, _read("G15", "plate")]),
    "X05": ("measure", "Read the resistance or voltage of a heater or winding.", [*_HEATER, _read("X05", "heater", load="heater", mode="dc_resistance")]),
    "H01_CORNELL_MPMS3": ("measure", "Measure a small magnet's strength and coercivity at an outside lab. Adds 14 days.", [_MAGNET, _read("H01_CORNELL_MPMS3", "magnet")]),
    "H01_THERMAL_CT": ("measure", "Look for hidden voids and gaps at an outside lab. Adds 21 days.", [*_PLATE, _read("H01_THERMAL_CT", "plate")]),
    "G05": ("reference", "Known resistor, capacitor and inductor to check G02.", [_read("G02", "G05", component="R_1k", frequencies_Hz=[1000])]),
    "G07": ("reference", "Known 1 and 10 kilohm resistors to check X05 or G02.", [_read("X05", "G07", reference_ohm=1000)]),
    "G08_REFS": ("reference", "Known capacitors to check G08.", [_read("G08", "G08_REFS", reference_pF=10)]),
    "X18": ("reference", "Blades of known thickness to check F01.", [_read("F01", "X18", blade_mm=0.5)]),
    "X19": ("reference", "Ruled slide of known spacing to check F03.", [_read("F03", "X19")]),
    "CAL_ICE": ("reference", "Ice and warm water baths to check G03 or G09_TMP.", [_read("G03", "CAL_ICE", bath_temp_C=0)]),
}


def use(asset_id: str) -> dict[str, str] | None:
    """Role and purpose of a simulated item. None for inventory-only items."""
    found = _USES.get(asset_id)
    return found and {"role": found[0], "for": found[1]}


def example(asset_id: str) -> list[dict[str, Any]]:
    """Requests that lead from an empty lab to this item in use."""
    return copy.deepcopy(_USES[asset_id][2])


def by_role() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for key, (role, purpose, _) in _USES.items():
        out.setdefault(role, {})[key] = purpose
    return out


def no_reading(asset_id: str) -> str:
    """Point a measure request at what the item actually does."""
    role, purpose, steps = _USES[asset_id]
    if role == "reference":
        return f"{asset_id} takes no readings. It is a target: {purpose} Measure it with {steps[-1]['instrument_id']}."
    return f"{asset_id} takes no readings. {purpose} Use run_operation {steps[-1]['operation']}."
