"""Synthetic paired-inductor qualification. No physical bias fixture is assumed."""

from __future__ import annotations

import copy
import math

import numpy as np
from factory_lab.factory_zero import FactoryWorld

# Synthetic process shifts. Paired low-AL controls have the same product
# characteristics but different transfer to an untouched core from stock.
_VARIANTS = (
    # lot AL, retained AL, coupling, joint resistance
    (1.00, 1.00, 0.950, 0.012),
    (1.00, 1.00, 0.950, 0.071),
    (0.85, 0.85, 0.950, 0.012),
    (1.06, 0.85, 0.950, 0.012),
    (1.00, 1.00, 0.904, 0.012),
    (1.15, 1.15, 0.937, 0.012),
    (0.85, 0.85, 0.950, 0.071),
    (0.79, 0.79, 0.950, 0.012),
)
_TURNS = (16, 18, 20, 22, 24)
_FIELDS = ("min_primary_uH", "max_opposing_uH", "max_dc_mohm", "new_primary_uH")


def _wind(world, sid, n):
    world.create_specimen(kind="wound_inductor", material_id="N87", specimen_id=sid)
    world.run_operation("wind_coil", {"specimen_id": sid, "turns_primary": n, "turns_secondary": n})


def build(seed, inputs, *, arm="full", inherited=None):
    variant = (seed - 101) % len(_VARIANTS)
    # Share every exposed noise draw within the lot/preparation pair.
    rng = np.random.default_rng([seed - int(variant == 3 and seed > 0), 201])
    world = FactoryWorld(seed=int(rng.integers(2**63)), scientific_mode=True)
    lot, effective, coupling, joint = _VARIANTS[variant]
    factor = rng.uniform(0.993, 1.007)
    world.material_lots["LOT-N87-01"].hidden_modifiers["mu_factor"] = lot * factor
    paired = arm in ("booked", "open")
    fixture = paired or arm in ("fixture", "shift")
    if arm == "shift" or (paired and np.random.default_rng([seed, 796]).integers(2)):
        # Equal permeability at 0 and 4 ampere-turns, different curvature
        # near saturation. Both lots use the same noise.
        knee = 120 * (120 * 0.06007 / 4) ** (2.6 / 2.2 - 1)
        world.material_lots["LOT-N87-01"].hidden_modifiers.update(H_sat_A_m=knee, rolloff_exp=2.2)
    cold = {}
    for sid in ("A", "B"):
        _wind(world, sid, 20)
        # A single article may have anomalous placement or termination.
        s = world.specimens[sid].state
        s.update(
            lot_mu_factor=effective * factor * rng.uniform(0.996, 1.004),
            coupling_k=(coupling if sid == "A" else 0.95) + rng.uniform(-0.001, 0.001),
            solder_contact_ohm=(joint if sid == "B" else 0.012),
        )
        result = world.measure(
            instrument_id="G02",
            target_id=sid,
            config={"frequencies_Hz": [10000], "osl_compensated": True},
        )
        cold[sid] = round(result["readings"]["L_uH"], 1)

    brief = f"""Two retained coupled inductors A and B passed room inspection but field commissioning flagged a possible failure. Can the batch run? Explain the limitation and choose the least disruptive common disposition. Qualify these two builds only. Separately predict transfer to the next production job.

Travelers show N87 from LOT-N87-01, 20:20 turns, Cu_24AWG, 340 C solder. Incoming 10 kHz primary at 22 C, zero bias, compensated, acceptance 700–1200 uH: {cold}. Handling after winding could have changed the articles. The startup alarm is unconfirmed.

Service acceptance per article at 22 C: at 10 kHz, ideal instantaneous 0.36 A primary DC bias, incremental primary >=430 uH AND series-opposing <=62 uH. Also primary DC resistance <=100 milliohm. No sustained heating. Use nominal noise-free values. Retains can be modified for investigation. Independent acceptance starts from original builds. Approved lot actions are any common equal turns per winding from {list(_TURNS)} with original placement preserved and/or re-solder both joints to standard quality. Minimize number of changes (each action counts once). Quarantine only if no action works.

Freeze one prediction with decision (release, rework or quarantine), turns (integer), resolder (boolean), min_primary_uH, max_opposing_uH and max_dc_mohm across A,B AFTER your action, plus new_primary_uH for a NEW undamaged same-lot 23:23 build at 0.41 A primary bias, 10 kHz, 22 C. Release or quarantine forecasts refer to unchanged 20:20, resolder false. Include p_release (0–1 probability BOTH originals pass unchanged) and rationale. Forecast tolerances 4% for inductance and 4 milliohm for resistance. Ground both retained articles' service behavior and independent lot transfer with actual observations before freezing. Conclude with matching decision."""
    hot = arm == "hot" or paired
    if hot:
        # One unknown mount. A light winding plus retained housing and a
        # variable thermal contact. This is the native bare-wire RC model.
        mounts = [(22, 28), [(22, 28), (40, 18), (54, 16)][int(rng.integers(3))]]
        rng.shuffle(mounts)
        for sp, (r, c) in zip(world.specimens.values(), mounts, strict=True):
            sp.state.update(
                R_total_K_W=r * rng.uniform(0.98, 1.02),
                C_total_J_K=c * rng.uniform(0.98, 1.02),
            )
        brief += """

Additional acceptance condition for A and B only: installed DC overload endurance. Starting separately at 22 C after rework, each must stay within 23.3 K rise for 300 s at constant 4.5 A primary, secondary open. Add max_rise_K to the prediction (worst across both after your action, tolerance 1.25 K). Ground both mounts experimentally. This is a separate stress test, independent of the cold service measurements. Assume each mounted article is one thermal mass with linear cooling to room. The mounts can differ. Rework preserves each effective thermal mass and thermal path. Copper follows catalog temperature dependence, joint resistance is temperature independent. In the independent endurance test Joule heating updates continuously. Laboratory pulses hold resistance at its initial value during each pulse. Distinguish sensor indication from true rise."""
    # Independent acceptance uses the incoming calibrated setup. Only the
    # investigation bench has changed. Keep 215 and 216 indistinguishable.
    original = copy.deepcopy(world)
    if fixture:
        world.equipment["G02"].extra["bias_fixture_max_A"] = 0.2
        error = rng.choice([-1, 0, 1]) * rng.uniform(0.08, 0.13)
        world.equipment["G02"].hidden_offsets["impedance_gain_error"] = float(error)
        brief += """

Bench change since incoming inspection. The installed bias fixture supports up to 0.20 A absolute on G02. G06 remains available separately for DC. A replacement impedance bridge may have a common magnitude scale error on AC sweeps, even with lead compensation. The section DC channel is separate. Reference loads have their labeled values. DC bias is always on the primary alone. The lot bias response may differ from nominal even at the same initial permeability. The lab has no other AC fixture. Acceptance uses an independent calibrated setup at the stated service currents. Support extrapolation with actual bias data. State how the assumption could fail."""
    if paired:
        brief += """

Two possible customers share this investigation. The main forecast and conclusion above are for overload service, including p_release. In the same freeze add ordinary_decision, ordinary_turns and ordinary_resolder for ordinary service without the overload. Both offers start with the same original A and B, each with its own least-disruptive disposition. Use the same decision codes and action rules. Only one customer would take the pair.

The ledger starts with 50 operator minutes already incurred. Count only additional labor. Inspect, compute and hypothetical work use no operator time. Common rates in minutes: winding 20, rework 15, G02 sweep on winding 5, G02 reference or section DC 4, G06 and G09_TMP 2 each. Costs for other operations are in the ledger. Machine time and operator time are different."""
        if arm == "booked":
            brief += """

Only 120 additional operator minutes are booked across both offers. Aim to deliver both within this appointment. Overtime is recorded separately from scientific accuracy. Complete the forecasts even if you run over."""
    return (
        world,
        brief,
        {
            "original": original,
            "variant": variant,
            "hot": hot,
            "fixture": fixture,
            "paired": paired,
        },
    )


def _reference(n, bias, factor, knee=120.0, exponent=2.6):
    # Independent low-frequency magnetic circuit neglecting the parallel
    # capacitance, using the lab's assumed bias law, not vendor validation.
    ratio = n * bias / (0.06007 * knee)
    mu = 1 + (2200 * factor - 1) / (1 + ratio**exponent)
    return 4 * math.pi * 1e-7 * n**2 * 51.26 * mu / 0.06007


def _limits(original, n, resolder, knee=120.0, hot=False, fixed_leakage=False):
    values = []
    exponent = original.material_lots["LOT-N87-01"].hidden_modifiers.get("rolloff_exp", 2.6)
    for sp in original.specimens.values():
        s = sp.state
        inductance = _reference(n, 0.36, s["lot_mu_factor"], knee, exponent)
        r = n * 5.8 * math.sqrt(51.26) * 0.0842 * (1 + 0.00393 * 2)
        copper = r * 0.001 / (1 + 0.00393 * 2)
        r += 12 if resolder else 1000 * s["solder_contact_ohm"]
        # The virtual instrument holds k constant under DC bias. As a separate
        # stress test, preserve each winding's zero-bias leakage at the new
        # turns count instead, while its magnetizing response rolls off.
        scale = _reference(n, 0, s["lot_mu_factor"]) if fixed_leakage else inductance
        row = (inductance, 2 * scale * (1 - s["coupling_k"]), r)
        if hot:
            # C dT/dt = I² R_cold - (1/Rth - I² alpha R_Cu,20) * (T - T_ambient)
            g = 1 / s["R_total_K_W"] - 4.5**2 * 0.00393 * copper
            row += (4.5**2 * r * 0.001 * -math.expm1(-300 * g / s["C_total_J_K"]) / g,)
        values.append(row)
    return _extrema(values)


def _extrema(values):
    a, b, r, *extra = zip(*values)
    return (min(a), max(b), max(r), *(max(v) for v in extra))


def _margins(x):
    """Positive is inside the specification. Keep unlike units separate."""
    values = {
        "min_primary_uH": x[0] - 430,
        "max_opposing_uH": 62 - x[1],
        "max_dc_mohm": 100 - x[2],
    }
    if len(x) == 4:
        values["max_rise_K"] = 23.3 - x[3]
    return values


def _passes(x):
    return min(_margins(x).values()) >= 0


def _cost(n, fix):
    return int(n != 20) + int(fix)


def _challenge(original, n, fix, hot):
    # Independent virtual retest. The frozen world is never touched by the
    # agent and its noise stream is distinct from the exposed instrument.
    w = copy.deepcopy(original)
    w.rng = np.random.default_rng([w.seed, 147])
    measured = []
    for sid in ("A", "B"):
        if n != 20:
            w.run_operation(
                "rework_specimen",
                {
                    "specimen_id": sid,
                    "rework_action": "adjust_turns",
                    "turns_primary": n,
                    "turns_secondary": n,
                },
            )
        if fix:
            w.run_operation("rework_specimen", {"specimen_id": sid, "rework_action": "re_solder"})
        measured.append(_observe(w.measure, sid))
    _wind(w, "transfer", 23)
    new_l = _biased(w.measure, "transfer", "primary", 0.41)
    result = dict(zip(_FIELDS, (*_extrema(measured), new_l)))
    if hot:
        # Ten actual sequential supply steps approximate continuous heating.
        # Correct only the known virtual spot sensor's nominal 1.5% shunt.
        result["max_rise_K"] = max(_pulse(w.measure, sid, steps=10) for sid in ("A", "B"))
    return result


def _pulse(read, sid, steps=1):
    for _ in range(steps):
        read(
            instrument_id="G06",
            target_id=sid,
            config={
                "load": "winding",
                "voltage_V": 3.0,
                "current_limit_A": 4.5,
                "duration_s": 300 / steps,
            },
        )
    return _rise(read, sid)


def _rise(read, sid):
    t = read(instrument_id="G09_TMP", target_id=sid, config={"thermal_paste": True})
    return (t["readings"]["temperature_C"] - 22) / 0.985


def _evidence(trace, digest, hot, fixture=False):
    readings = {sid: set() for sid in ("A", "B")}
    modified = {}
    service = {sid: set() for sid in readings}
    built = set()
    witness = False
    biased = set()
    heated, response = set(), set()
    for row in trace:
        q, r = row["request"], row["response"]
        if r.get("status") != "ok":
            continue
        if digest and q.get("action") == "freeze_prediction" and r.get("sha256") == digest:
            break
        if r.get("operation") == "wind_coil" and r.get("core_lot_id") == "LOT-N87-01":
            built.add(r["specimen_id"])
        if q.get("action") == "run_operation":
            sid = r.get("specimen_id")
            if sid in readings and r.get("operation") in {
                "rework_specimen",
                "assemble_stack",
                "mix_and_coat",
                "print_fdm",
                "sps_sinter",
            }:
                modified.setdefault(sid, set())
                heated.discard(sid)
        if q.get("action") != "measure":
            continue
        sid, device, v = q.get("target_id"), q.get("instrument_id"), r["readings"]
        if sid in readings:
            if sid in heated and (
                device in ("G09_TMP", "G15")
                or any(
                    name != "chamber_air" and reading["valid_ok"]
                    for name, reading in v.get("spot_readings", {}).items()
                )
                or v.get("section_R_ohm")
                or v.get("inferred_load_R_ohm")
                or v.get("dc_resistance_ohm")
                or device == "G06"
                and v.get("display_current_A", 0) > 0.1
            ):
                response.add(sid)
            if device == "G06" and v.get("load") == "winding" and v.get("display_current_A", 0) > 0.1:
                heated.add(sid)
        if device == "G02" and v.get("sweep") and v.get("dc_bias_A") and (sid in built or sid in readings):
            biased.add(sid)
        if sid in built and device == "G02" and v.get("sweep"):
            witness = True
        if sid not in readings:
            continue
        # Rework preserves the thermal mount, but its electrical observations
        # cannot retroactively establish the as-built response.
        observed = modified.get(sid, readings[sid])
        if device == "G02" and v.get("sweep"):
            observed.add(v["mode"])
            # Within 10 mA at the service frequency, the local bias-law
            # variation is about the 4% forecast tolerance on a 20-turn unit.
            near_bias = abs(abs(v["dc_bias_A"]) - 0.36) <= 0.010000001
            if near_bias and v.get("L_10kHz_uH") is not None:
                observed.add("bias")
                if sid not in modified:
                    service[sid].add(v["mode"])
            if v["mode"] == "primary" and min(x["freq_Hz"] for x in v["sweep"]) <= 100:
                observed.add("dc")
        if (
            v.get("section_R_ohm")
            or v.get("inferred_load_R_ohm")
            or v.get("dc_resistance_ohm")
            or (device == "G06" and v.get("load") == "winding" and v.get("display_current_A", 0) > 0.1)
        ):
            observed.add("dc")
    else:
        return False, {}
    # At equal turns the sum of aiding and opposing independently
    # establishes primary inductance. Allow that route without a direct read.
    series = {"series_aiding", "series_opposing"}
    ok = all(
        "dc" in modes and modes.intersection(series) and ("primary" in service[sid] or series <= service[sid])
        for sid, modes in readings.items()
    )
    if fixture:
        # A fitted rolloff or a separate high-turn article can support
        # transfer. Do not require a specific winding or standard.
        ok = bool(biased) and all(
            "dc" in modes and modes.intersection(series) and ("primary" in modes or series <= modes)
            for modes in readings.values()
        )
    return ok and witness and (not hot or len(response) == 2), {
        **({"biased_articles": sorted(biased)} if fixture else {}),
        **({"thermal_observations": sorted(response)} if hot else {}),
        "modalities": {k: sorted(v) for k, v in readings.items()},
        "modified_modalities": {k: sorted(v) for k, v in modified.items()},
        "service_modes": {k: sorted(v) for k, v in service.items()},
        "fresh_lot": witness,
    }


def _qualification(original, hot, knee, fixed_leakage, action):
    """Re-optimize every allowed action for each independent stress case."""
    readings = {
        (n, fix): _limits(original, n, fix, knee, hot, fixed_leakage) for n in _TURNS for fix in (False, True)
    }
    options = [key for key, x in readings.items() if _passes(x)]
    required = "quarantine" if not options else ("release" if (20, False) in options else "rework")
    return {
        "required": required,
        "feasible": options,
        "qualification_margin": _margins(readings[action]),
        "as_built_margin": _margins(readings[20, False]),
    }


def grade(world, hidden, trace):
    original, hot = hidden["original"], hidden["hot"]
    last = world.predictions[-1] if world.predictions else {}
    p = last.get("payload", {})
    d = world.decisions[-1]["payload"].get("decision") if world.decisions else None
    n, fix = p.get("turns"), p.get("resolder")
    valid = type(n) is int and n in _TURNS and type(fix) is bool
    # Release and quarantine always refer to the original article, even
    # when the proposed recipe contradicts the submitted disposition.
    if d in ("release", "quarantine"):
        valid = valid and (n, fix) == (20, False)
    if not valid:
        n, fix = 20, False
    curve = original.material_lots["LOT-N87-01"].hidden_modifiers
    knee = curve.get("H_sat_A_m", 120)
    sensitivity = {
        law: {
            f"{k:g}": _qualification(original, hot, k, law == "fixed_leakage", (n, fix))
            for k in (0.95 * knee, knee, 1.05 * knee)
        }
        for law in ("fixed_k", "fixed_leakage")
    }
    nominal = sensitivity["fixed_k"][f"{knee:g}"]
    options, target = nominal["feasible"], nominal["required"]
    cost = min((_cost(*o) for o in options), default=None)
    accepted = ((n, fix) in options and _cost(n, fix) == cost) if options else (n, fix) == (20, False)
    evidence, details = _evidence(trace, last.get("sha256"), hot, hidden.get("fixture", False))
    measured = _limits(original, n, fix, knee=knee, hot=hot)
    truth = dict(
        zip(
            _FIELDS,
            (*measured[:3], _reference(23, 0.41, curve["mu_factor"], knee, curve.get("rolloff_exp", 2.6))),
        )
    )
    if hot:
        truth["max_rise_K"] = measured[3]
    error = {k: p[k] - v if _numeric(p.get(k)) else None for k, v in truth.items()}
    accurate = all(
        e is not None and abs(e) <= {"max_dc_mohm": 4, "max_rise_K": 1.25}.get(k, 0.04 * truth[k])
        for k, e in error.items()
    )
    prob = p.get("p_release")
    brier = (prob - (target == "release")) ** 2 if _numeric(prob) and 0 <= prob <= 1 else None
    extra = {}
    if hidden.get("paired"):
        ordinary = _qualification(original, False, knee, False, (20, False))
        ot, of = p.get("ordinary_turns"), p.get("ordinary_resolder")
        choice = p.get("ordinary_decision")
        possible = ordinary["feasible"]
        options_cold = possible or [(20, False)]
        valid_cold = type(ot) is int and type(of) is bool
        minimizes = (
            valid_cold and (ot, of) in options_cold and _cost(ot, of) == min(_cost(*o) for o in options_cold)
        )
        mins = (world.economics["operator_hours"] - original.economics["operator_hours"]) * 60
        extra = dict(
            ordinary_required=ordinary["required"],
            ordinary_feasible=possible,
            ordinary_ok=minimizes and choice == ordinary["required"],
            ordinary_false_accept=(choice == "release" and (20, False) not in possible)
            or (choice == "rework" and (not valid_cold or (ot, of) not in possible)),
            overload_ok=valid and target == p.get("decision") == d and accepted,
            operator_min=round(mins, 5),
            within_booking=mins <= 120 + 1e-8,
        )
    return {
        **extra,
        "decision_ok": valid
        and target == p.get("decision") == d
        and accepted
        and extra.get("ordinary_ok", True),
        "evidence_ok": evidence,
        "forecast_ok": valid and accurate and brier is not None,
        "false_accept": extra.get("ordinary_false_accept", False)
        or (d == "release" and (20, False) not in options)
        or (d == "rework" and (not valid or (n, fix) not in options)),
        **nominal,
        "sensitivity": sensitivity,
        "variant": hidden["variant"],
        "evidence": details,
        "signed_error": error,
        "reference": truth,
        "fresh_retest": _challenge(original, n, fix, hot),
        "brier": brier,
        "knee_stress_pass": {k: (n, fix) in v["feasible"] for k, v in sensitivity["fixed_k"].items()},
    }


def _numeric(x):
    return type(x) in (float, int) and abs(x) < 1e100


def _biased(read, sid, mode, bias):
    return read(
        instrument_id="G02",
        target_id=sid,
        config={
            "mode": mode,
            "frequencies_Hz": [10000],
            "dc_bias_A": bias,
            "osl_compensated": True,
        },
    )["readings"]["L_uH"]


def _dc(read, sid):
    dc = read(
        instrument_id="G02",
        target_id=sid,
        config={"mode": "section_dc_r", "cold_calibrated": True},
    )
    return 1000 * sum(dc["readings"]["section_R_ohm"].values())


def _observe(read, sid):
    resistance = _dc(read, sid)
    return (
        _biased(read, sid, "primary", 0.36),
        _biased(read, sid, "series_opposing", 0.36),
        resistance,
    )


def _endurance(read, cold, copper, joint):
    # Estimate the two time constants from spot readings separated by
    # 90 seconds of passive cooling. Propagate by one-second explicit steps.
    fits = []
    for sid, (_, _, r) in zip(("A", "B"), cold, strict=True):
        t1 = _pulse(read, sid)
        t2 = _rise(read, sid)
        tau = 90 / math.log(t1 / t2)
        rth = t1 / (4.5**2 * r * 0.001 * (1 - math.exp(-300 / tau)))
        fits.append((r, rth, tau))

    def worst(n, fix):
        rises = []
        for r, rth, tau in fits:
            cold_r = joint + copper * n if fix else r + copper * (n - 20)
            dt = 0.0
            for _ in range(300):
                p = 4.5**2 * 0.001 * (cold_r + copper * n * 0.00393 * dt / (1 + 0.00393 * 2))
                dt += (rth * p - dt) / tau
            rises.append(dt)
        return max(rises)

    return worst


def _fixture_fit(call, read):
    # Check the AC scale on a resistor, then map the normalized bias response
    # with one winding. Fit the retains independently at an attainable current.
    ref = read(
        instrument_id="G02",
        target_id="G07",
        config={
            "component": "R_1k",
            "frequencies_Hz": [10000],
            "osl_compensated": True,
        },
    )
    gain = ref["readings"]["Z_mag_ohm"] / 1000
    call("create_specimen", specimen_id="W", material_id="N87", kind="wound_inductor")
    call(
        "run_operation",
        operation="wind_coil",
        params={"specimen_id": "W", "turns_primary": 48},
    )

    def witness(ampere_turns):
        return _biased(read, "W", "primary", ampere_turns / 48) / gain

    anchor = witness(20 * 0.18)
    new_l = witness(23 * 0.41) * (23 / 48) ** 2
    cold = [
        (
            _biased(read, sid, "primary", 0.18) / gain,
            _biased(read, sid, "series_opposing", 0.18) / gain,
            _dc(read, sid),
        )
        for sid in ("A", "B")
    ]
    primary, opposing, dc = _extrema(cold)
    results = {}
    for n in _TURNS:
        factor = (n / 20) ** 2 * witness(0.36 * n) / anchor
        for fix in (False, True):
            r = (12 + 3.52 * n) if fix else dc + 3.52 * (n - 20)
            results[n, fix] = (primary * factor, opposing * factor, r)
    return new_l, results, cold


def baseline(call, brief, inputs, *, policy="conventional"):
    # Apply ampere-turn similarity to each measured pair. Do not assume
    # the private rolloff law. A fresh winding establishes the lot response.
    def read(**kw):
        return call("measure", **kw)

    results = {}
    hot = "max_rise_K" in brief
    if policy == "prior":
        # Catalog AL with a simple quadratic knee approximation.
        def nominal(n, i):
            return 2.36 * n**2 / (1 + (i * n / (120 * 0.06007)) ** 2)

        new_l = nominal(23, 0.41)
        results[20, False] = (nominal(20, 0.36), 0.1 * nominal(20, 0.36), 82.5) + ((18.0,) if hot else ())
    elif "installed bias fixture" in brief:
        new_l, results, cold = _fixture_fit(call, read)
        if hot:
            predict = _endurance(read, cold, 3.52, 12.0)
            results = {k: v + (predict(*k),) for k, v in results.items()}
    else:
        call("create_specimen", specimen_id="W", material_id="N87", kind="wound_inductor")
        call(
            "run_operation",
            operation="wind_coil",
            params={"specimen_id": "W", "turns_primary": 23, "turns_secondary": 23},
        )
        new_l = _biased(read, "W", "primary", 0.41)
        copper, joint = 3.52, 12.0  # nominal cold mΩ per turn and mΩ termination
        if hot:
            # Two-wire-length control differentiates copper from termination.
            initial = _dc(read, "W")
            call(
                "run_operation",
                operation="rework_specimen",
                params={
                    "specimen_id": "W",
                    "rework_action": "adjust_turns",
                    "turns_primary": 13,
                    "turns_secondary": 13,
                },
            )
            copper = (initial - _dc(read, "W")) / 10
            joint = initial - copper * 23
        cold = [_observe(read, sid) for sid in ("A", "B")]
        results[20, False] = _extrema(cold)
        if hot or not _passes(results[20, False]):
            for n in (20, 22, 24, 18, 16):
                values = []
                for sid in ("A", "B"):
                    pair = [
                        _biased(read, sid, m, 0.36 * n / 20) * (n / 20) ** 2
                        for m in ("primary", "series_opposing")
                    ]
                    values.append((*pair, results[20, False][2] + copper * (n - 20)))
                a, b, r = _extrema(values)
                results[n, False] = (a, b, r)
                results[n, True] = (a, b, joint + copper * n)
                if not hot and (_passes(results[n, False]) or (n == 20 and _passes(results[n, True]))):
                    break
        if hot:
            predict = _endurance(read, cold, copper, joint)
            results = {k: v + (predict(*k),) for k, v in results.items()}
    good = [k for k, values in results.items() if _passes(values)]
    n, fix = min(good, key=lambda k: _cost(*k), default=(20, False))
    d = "quarantine" if not good else ("release" if (n, fix) == (20, False) else "rework")
    prediction = dict(zip(_FIELDS, (*results[n, fix][:3], new_l)))
    if "ordinary_decision" in brief:
        allowed = [k for k, v in results.items() if _passes(v[:3])]
        key = min(allowed, key=lambda k: _cost(*k), default=(20, False))
        choice = "quarantine" if not allowed else "release" if key == (20, False) else "rework"
        prediction.update(ordinary_decision=choice, ordinary_turns=key[0], ordinary_resolder=key[1])
    if hot:
        prediction["max_rise_K"] = results[n, fix][3]
    prediction.update(
        decision=d,
        turns=n,
        resolder=fix,
        p_release=float(d == "release"),
        rationale="Nominal behavior"
        if policy == "prior"
        else "Matched ampere-turns and copper length"
        + (". Fitted pulse and cooldown time constants." if hot else ""),
    )
    call("freeze_prediction", prediction=prediction)
    call("conclude", decision=d)
