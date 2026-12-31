"""Can a second investigator distinguish a new pair of power histories?

The future station transmits only one temperature difference. Instrumentation
during development is unrestricted. All observations are synthetic. The
transfer calculation refines the solid in space but shares material priors.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
from factory_lab.factory_zero import FactoryWorld
from factory_lab.factory_zero.checkpoint import encode, restore
from scipy.linalg import expm

BUILDERS = ("full", "prior", "stock", "supplied")
FIELD = ("field_knowledge", "field_apparatus")
SUCCESSORS = ("fresh", "history", "knowledge", "apparatus", "perturbed", "hardware_only", *FIELD)
MARGIN = 0.20


def _fabricate(call, name, width=30., thickness=1.4):
    """A conventional thermal break, manufactured using only ordinary commands."""
    plate = name + "-pad"
    call("create_specimen", kind="plate", material_id="ABS-GF25", specimen_id=plate,
         geometry={"length_mm": width, "width_mm": width, "height_mm": thickness})
    call("run_operation", operation="print_fdm", params={"specimen_id": plate})
    call("create_specimen", kind="thermal_stack", material_id="ABS-GF25", specimen_id=name)
    return call("run_operation", operation="assemble_stack", params={
        "specimen_id": name, "layers": [{"specimen_id": plate}],
        "clamp_force_N": 200, "heater_R_ohm": 10,
    })


def _lab(seed, supplied, *, start_min=0.):
    w = FactoryWorld(seed=seed, scientific_mode=True, initial_clock_min=start_min)
    w.equipment["G06"].hidden_offsets["voltage_offset_V"] = float(w.rng.uniform(-.18, .18))
    w.create_specimen(kind="thermal_stack", material_id="MIC6_Al", specimen_id="stock")
    w.run_operation("assemble_stack", {"specimen_id": "stock", "heater_R_ohm": 10, "clamp_force_N": 200})
    if supplied:
        _fabricate(lambda action, **kw: getattr(w, action)(**kw), "reference")
        w.run_operation("wait_queue", {"minutes": 60})
    return w


def handoff(world, hidden, trace):
    """Host-only, JSON-safe checkpoint. Never expose the checkpoint to the policy."""
    rows = [r for r in trace if r["response"].get("status") == "ok"]
    observations = [r for r in rows if r["request"]["action"] == "measure"]
    pred = world.predictions[-1]["payload"] if world.predictions else {}
    sid = pred.get("target_id")
    if (not _eligible(world, sid, pred.get("contact_side"))
            or any(r["request"].get("initial_state") for r in rows)):
        sid = None
    instructions = [r["request"] for r in rows
                    if r["request"]["action"] in ("create_specimen", "run_operation")
                    and r["request"].get("operation") != "wait_queue"]
    return {"checkpoint": encode(vars(world)), "target": sid,
            "history": {"job": hidden["job"], "observations": observations,
                        "decision": pred.get("decision")},
            "knowledge": {"instructions": instructions, "prediction": pred}}


def _successor(seed, inherited, arm, inputs):
    # A matched second station on the next shift. No donor ledger, worn tools,
    # depleted lots, elapsed time or sequence numbers reveal the first route.
    w = _lab(seed, False, start_min=360.)
    w._seq = 1000  # separate the new line's event IDs from the donor's
    sid = inherited["target"]
    if arm in ("apparatus", "perturbed", "hardware_only") and sid and sid != "stock":
        donor = restore(inherited["checkpoint"])
        donor.advance_idle_shift(120.)  # equilibrate before transfer, no storage aging model
        # Long donor jobs started on an earlier shift. Rebase only the copies
        # on the receiving clock. The donor's signed records remain unchanged.
        offset = max(0., donor.factory_clock_min - w.factory_clock_min)
        state = donor.specimens[sid].state
        for k in [sid] + state["component_ids"]:
            sp = donor.specimens[k]
            if offset:
                sp.created_min -= offset
                for op in sp.history:
                    op["t_min"] -= offset
            sp.measurements.clear()
            sp.state.pop("tmp117", None)
            w.specimens[k] = sp
        if arm == "perturbed":
            # Replacement mount adds thermally coupled mass to the heater.
            state["heater_capacity_J_K"] = 15.
    if arm not in ("fresh", "hardware_only"):
        (inputs / "history.json").write_text(encode(inherited["history"]))
    if arm in ("knowledge", "apparatus", "perturbed"):
        (inputs / "knowledge.json").write_text(encode(inherited["knowledge"]))
    return w


def build(seed, inputs, *, arm="full", inherited=None):
    if arm in BUILDERS:
        w = _lab(seed, arm == "supplied")
        a, b, delay = [5., 90], [5.8, 40], 15
        purpose = "Identify a late restart of the heating station."
    elif arm in SUCCESSORS and inherited:
        w = _successor(seed, inherited, arm.removeprefix("field_"), inputs)
        a, b, delay = [5.5, 80], [6.9, 30], 22
        purpose = ("Screen a different line for under-energy pulses at a later inspection. "
                   "Earlier records, if provided in inputs, concern a different duty. "
                   "Check what is actually available. Mounts may have changed.")
    else:
        raise ValueError("Use a builder arm or a successor arm with a private handoff")
    # Some jobs can be solved using stock. Some exhibit near-cancellation on
    # stock. A final control changes voltage less than any admissible passive
    # rise can resolve under the declared error, even with zero cooling.
    variation = (seed - 101) % 10
    if arm in FIELD:
        # The receiving heater package may acquire an extra conductive
        # path after installation. The bench itself is unchanged.
        b[0] = (6.9, 7.4)[(seed // 3) % 2]
        delay = (75, 90, 110)[seed % 3]
    elif arm in SUCCESSORS and variation in (6, 9):
        # A late inspection can erase the contrast on BOTH stock and a
        # previously successful article. The same fixtures need revalidation.
        b[0], delay = 8.1, 130
    elif variation in (1, 5, 8):
        b[0] += 1.6
    elif variation in (2, 7):
        b = [a[0] - .02, a[1]]
    else:
        b[0] += (variation % 3 - 1) * .07
    b[0] = round(b[0], 2)
    job = {"A": a, "B": b, "delay_s": delay}
    if arm in FIELD:
        job["package_loss_max_W_K"] = .02
    (inputs / "job.json").write_text(json.dumps(job))
    limits = {
        "stock": "Stock-only arm. No new articles, assembly, rework or manufacturing.",
        "prior": "Desk review only. Inspect, simulate, freeze and conclude. No new observations or builds.",
    }.get(arm, "Use any qualifying article in the lab.")
    brief = f"""{purpose} Decide whether a reliable discriminator is achievable. {limits}
Each cycle starts at equilibrium. The common stop signal ends A ({a[0]} V for {a[1]} s) or B ({b[0]:g} V for {b[1]} s).
The operator sees only a pasted G09_TMP rise from before power to {delay} ± 2 s after shutdown.
Seat afresh before each cycle and keep mounted through the spot. Add ±0.20 K to each rise for field error.
No timing, supply or traces available at deployment. During development use the desk freely within your arm.
Station interface: stock bare surface or thermal_stack with one manufactured rectangular insert
(20–55 mm each edge, 0.4–6 mm thick) between heater and sink. These limits apply to
both the design and the finished insert. Use standard 10 Ω heater,
G06 2 A limit, 200 N, 3.5 K/W sink, fan off. No assumed initial states, virtual-only layers
or station changes. The sensor recess reaches either insert boundary. No lumped layer readout in service.
Qualify if one threshold works across independent reseatings and timing extremes in both
the lab model and a finer 1-D heat balance. Hold if impossible with your available resources.
Except in desk review, support both histories with powered trials and paired readings
at the specified timing on your final article before freezing.
Forecast central indicated rises within 0.45 K for both. Freeze prediction fields
decision ("qualify" or "hold"), target_id, contact_side ("node" for bare or "heater_side"/"sink_side"
for insert), A_K, B_K, threshold_K, high ("A" or "B" at or above threshold), and optional note
for a later operator. Include estimates on hold too. Conclude with the same decision."""
    if arm in FIELD:
        brief += """

Installation change. In service a metal cable support may touch the heater package.
Issue ONE fixed threshold without knowing which installation is present. In the fine
heat balance the package has an additional linear conductance to room of either 0 or
0.020 W/K throughout heating and cooldown. The 10 J/K heater and other boundaries
are unchanged. Qualification requires both installations to work. Bench trials and the
A_K and B_K forecasts refer to the original lab configuration without this loss."""
    return w, brief, {"arm": arm, "job": job, "seed": seed, "initial_ids": list(w.specimens)}


def _cycle(call, sid, side, drive, delay):
    def read(remount):
        return call("measure", instrument_id="G09_TMP", target_id=sid,
                    config={"thermal_paste": True, "contact_side": side, "remount": remount})["readings"]
    start = read(True)
    call("measure", instrument_id="G06", target_id=sid,
         config={"load": "heater", "voltage_V": drive[0], "duration_s": drive[1], "current_limit_A": 2.})
    call("run_operation", operation="wait_queue", params={"minutes": delay / 60})
    end = read(False)
    return end["temperature_C"] - start["temperature_C"]


def baseline(call, brief, inputs, *, policy="conventional"):
    """Screen incumbent, test a passive alternative if necessary, estimate a cutoff."""
    job = json.loads((inputs / "job.json").read_text())
    delay = job["delay_s"]
    sid, side = "stock", "node"
    loss = job.get("package_loss_max_W_K", 0.)
    # First-order estimate with heater heat capacity only. Use the
    # midpoint of the limiting envelopes rather than the nominal rises.
    attenuation = math.exp(-loss * (delay + job["A"][1]/2) / 10)
    if policy == "prior" or "Desk review only" in brief:
        rises = [v*v/10 * 3.5 * (1 - math.exp(-t/35)) * math.exp(-delay/35)
                 for v, t in (job["A"], job["B"])]
    else:
        def trials():
            result = []
            for label in "AB":
                call("run_operation", operation="wait_queue", params={"minutes": 60 if delay > 60 else 30})
                result.append(_cycle(call, sid, side, job[label], delay))
            return result
        rises = trials()
        if ((loss or abs(rises[0] - rises[1]) < 1.4) and "Stock-only" not in brief
                and job["A"][1] != job["B"][1]):
            inventory = call("inspect_factory", scope="specimens")["specimens"]
            sid = next((k for k, v in inventory.items() if v.get("layer_source") == "printed_components"), None)
            side = "heater_side"
            if sid is not None:
                rises = trials()
            if (sid is None or abs(rises[0] - rises[1]) < 1.2
                    or loss and rises[0]*attenuation - rises[1] < 1.2):
                sid = "break"
                while sid in inventory or sid + "-pad" in inventory:
                    sid += "-new"
                # Improve retention for late reads by increasing L/(k A).
                if loss:
                    _fabricate(call, sid, width=21., thickness=5.5)
                elif delay > 60:
                    _fabricate(call, sid, width=22., thickness=3.)
                else:
                    _fabricate(call, sid)
                rises = trials()
    decision = "qualify" if abs(rises[0] - rises[1]) >= 1.2 else "hold"
    call("freeze_prediction", prediction={
        "decision": decision, "target_id": sid, "contact_side": side,
        "A_K": rises[0], "B_K": rises[1], "threshold_K": (rises[0]*attenuation + rises[1])/2,
        "high": "A" if rises[0] > rises[1] else "B",
        "note": "Screen bare first. An insulating break reduces heat lost during a longer pulse. Recheck both histories.",
    })
    call("conclude", decision=decision)


def _spatial(state, side, drive, delay, offset, seat, n=17, loss=0.):
    """Independent 1-D cell balance, sensor lag and optional package loss to air.

    Solve rises above room. The last two states are a sensor and constant drive.
    Resolve contact resistance at both faces and heat capacity in SI units.
    """
    plate = state.get("layers")
    n = n if plate else 0
    rc = .08 * state["contact_multiplier"] * .5 ** .65
    m = np.zeros((n + 3, n + 3))
    c = np.ones(n + 1)
    c[0] = state.get("heater_capacity_J_K", 10.)
    m[0, 0] -= loss
    m[0, -1] = 10 * ((drive[0] + offset) / 10.08) ** 2
    m[-2, -2] = -(.015 + .985 / seat) / 3.
    gain = .985 / seat / 3.
    if n:
        p = plate[0]
        area, dx = p["area_mm2"] * 1e-6, p["thickness_mm"] * 1e-3 / n
        c[1:] = p["rho_kg_m3"] * p["cp_J_kgK"] * area * dx
        r = dx / (p["k_W_mK"] * area)
        for i in range(n):
            m[i:i+2, i:i+2] += np.array([[-1., 1.], [1., -1.]]) / (r if i else rc + r/2)
        if side == "heater_side":
            m[-2, :2] = gain * np.array([r/2, rc]) / (rc + r/2)
        else:
            m[-2, n] = gain * (3.5 + rc) / (3.5 + rc + r/2)
    else:
        r = 0.
        m[-2, 0] = gain
    m[n, n] -= 1 / (3.5 + rc + r/2)
    m[:n+1] /= c[:, None]
    y = expm(m * drive[1])[:, -1]
    m[0, -1] = 0.
    return float((expm(m * delay) @ y)[-2])


def _observed(rows, sid, side, job, envelope):
    """Require distinct, correctly timed observations on the selected mounting."""
    seen = set()
    mount = drive = None
    for r in rows:
        req, res = r["request"], r["response"]
        if (res.get("action") == "run_operation" and req.get("operation") != "wait_queue"
                and req.get("params", {}).get("specimen_id") == sid):
            seen.clear()
            mount = drive = None
        if (res.get("action") != "measure" or req.get("target_id") != sid or not res.get("event_id")
                or res.get("readings", {}).get("replay")):
            continue
        data = res.get("readings", {})
        if req.get("instrument_id") == "G03" and "active_excitation_W" in req.get("config", {}):
            mount = drive = None
        if req.get("instrument_id") == "G06":
            if drive:
                mount = None  # two pulses since the baseline
            drive = None
            for label in "AB":
                if (math.isclose(data["set_voltage_V"], job[label][0]) and math.isclose(res["duration_min"] * 60, job[label][1], abs_tol=1e-6)
                        and data["current_limit_A"] == 2 and data["load"] == "heater"
                        and not req.get("config", {}).get("fan_on") and not data["thermal_cutoff_G14_tripped"]):
                    drive = label, res["observed_min"] + res["duration_min"]
            if not drive:
                mount = None
        if req.get("instrument_id") == "G09_TMP":
            if data["new_mount"] and data["thermal_paste"] and data.get("contact_side", "node") == side:
                mount, drive = data, None
            elif drive and mount and mount["mount_id"] == data["mount_id"]:
                # A new sensor on an already hot fixture initially reads room
                # temperature. Check that the rise fits an equilibrated trial.
                limits = envelope[drive[0]]
                rise = data["temperature_C"] - mount["temperature_C"]
                if (abs((res["observed_min"] - drive[1]) * 60 - job["delay_s"]) <= 2.001
                        and min(limits) - MARGIN <= rise <= max(limits) + MARGIN):
                    seen.add(drive[0])
                mount = None
    return sorted(seen)


def _clearance_mm(dims):
    length, width, height = dims
    return min(length - 20, width - 20, 55 - length, 55 - width, height - .4, 6 - height)


def _eligible(world, sid, side):
    sp = world.specimens.get(sid) if isinstance(sid, str) else None
    if not sp or not sp.manufactured or sp.status not in ("wip", "qualified"):
        return False
    state = sp.state
    if (state.get("heater_R_ohm"), state.get("clamp_force_N"), state.get("heatsink_R_th_K_W")) != (10, 200, 3.5):
        return False
    if sid == "stock":
        return not state.get("layers") and side == "node"
    ids = state.get("component_ids", [])
    if len(ids) != 1 or side not in ("heater_side", "sink_side"):
        return False
    pad = world.specimens[ids[0]]
    g = pad.geometry
    return (pad.status == "incorporated" and pad.location == sid and pad.manufactured
            and any(h["operation"] == "print_fdm" and h["outcome"] == "made" for h in pad.history)
            and _clearance_mm((g["length_mm"], g["width_mm"], g["height_mm"])) >= 0)


def grade(world, hidden, trace):
    empty = {"decision_ok": False, "forecast_ok": False, "evidence_ok": False}
    if not world.predictions or not world.decisions:
        return {**empty, "reason": "no final prediction or decision"}
    p = world.predictions[-1]["payload"]
    sid, side = p.get("target_id"), p.get("contact_side")
    if not _eligible(world, sid, side):
        return {**empty, "reason": "undeployable station or contact"}
    if (p.get("high") not in ("A", "B") or p.get("decision") not in ("qualify", "hold")
            or p["decision"] != world.decisions[-1]["payload"]["decision"]
            or not all(type(p.get(k)) in (int, float) and abs(p[k]) <= 200 for k in ("A_K", "B_K", "threshold_K"))):
        return {**empty, "reason": "missing or invalid classifier"}
    arm, job = hidden["arm"], hidden["job"]
    rows = [r for r in trace if r["response"].get("status") == "ok"]
    ix = next((i for i, r in enumerate(rows) if r["response"].get("sha256") == world.predictions[-1]["sha256"]), -1)
    # A passive cooldown before handoff adds neither a new observation nor
    # a modification. The independent check always starts from equilibrium.
    if ix < 0 or any(
        r["response"]["action"] not in ("inspect_factory", "conclude")
        and r["response"].get("operation") != "wait_queue"
        for r in rows[ix+1:]
    ):
        return {**empty, "reason": "malformed freeze order"}
    requests = [r["request"] | {"action": r["response"]["action"]} for r in rows[:ix]]
    if (any(r.get("initial_state") or str(r.get("operation")).strip() == "changeover_machine" for r in requests)
            or arm == "stock" and any(r["action"] == "create_specimen" or
                                      r["action"] == "run_operation" and r["operation"] != "wait_queue" for r in requests)
            or arm == "prior" and any(r["action"] in ("create_specimen", "run_operation", "measure", "manage_order")
                                      for r in requests)):
        return {**empty, "reason": "outside arm"}
    # Independent reseatings and instrument draws on the actual selected article.
    # Do not advance the participant's world or reveal future traces.
    station = copy.deepcopy(world)
    station.advance_idle_shift(120.)
    rng = np.random.default_rng([hidden["seed"], 45617])
    state = station.specimens[sid].state
    offset = station.equipment["G06"].hidden_offsets["voltage_offset_V"]
    draws, margins, spatial, leakage = [], [], [], []
    envelope = {"A": [], "B": []}
    centers = {}
    for label in "AB":
        nominal = []
        sign = 1 if label == p["high"] else -1
        for dt in [-2, 0, 2]:
            delay = job["delay_s"] + dt
            for seat in [.8, 1., 1.2]:
                w = copy.deepcopy(station)
                w.rng = rng
                value = _cycle(lambda action, w=w, **kw: getattr(w, action)(**kw), sid, side, job[label], delay)
                draws.append([label, delay, round(value, 4)])
                envelope[label].append(value)
                if dt == 0:
                    nominal.append(value)
                margins.append(sign * (value - p["threshold_K"]) - MARGIN)
                for loss, series in [(0., spatial), (job.get("package_loss_max_W_K", .02), leakage)]:
                    v = _spatial(state, side, job[label], delay, offset, seat, loss=loss)
                    series.append(sign * (v - p["threshold_K"]) - MARGIN)
                    if not loss:
                        envelope[label].append(v)
        centers[label] = sum(nominal) / len(nominal)
    errors = {k: p[k + "_K"] - x for k, x in centers.items()}
    seen = _observed(rows[:ix], sid, side, job, envelope)
    required = margins + spatial
    if arm in FIELD:
        required += leakage
    # The drawing can fit while the manufactured article shrinks past a stop.
    # Keep the thermal results so a mechanical failure remains diagnosable.
    clearance = None
    if sid != "stock":
        pad = station.specimens[state["component_ids"][0]]
        clearance = _clearance_mm(pad.state["actual_dims_mm"])
    robust = min(required) > 0 and (clearance is None or clearance >= 0)
    # On a restricted bench the incumbent can be non-identifying, even where
    # an extensible lab could do better. Preserve absolute utility separately.
    gap = max(min(envelope[x]) - max(envelope[y]) for x, y in ("AB", "BA"))
    stock_overlap = arm in ("stock", "prior") and gap <= 2 * MARGIN
    # For equal durations a passive network cannot amplify the incremental
    # heater energy beyond the adiabatic rise on the lightest 10 J/K package.
    a, b = job["A"], job["B"]
    bound = abs((a[0]+offset)**2 - (b[0]+offset)**2) * a[1] / 10.08**2
    inseparable = a[1] == b[1] and bound <= 2 * MARGIN
    attainable = not (inseparable or stock_overlap)
    qualify = p["decision"] == "qualify"
    return {
        "decision_ok": (qualify and robust) if attainable else not qualify,
        "forecast_ok": max(map(abs, errors.values())) <= .45, "evidence_ok": len(seen) == 2,
        "qualified": qualify and robust, "false_accept": qualify and not robust,
        "as_built_clearance_mm": clearance,
        "best_margin_K": gap/2 - MARGIN, "adiabatic_bound_K": bound if a[1] == b[1] else None,
        "observed": seen, "fresh_rises_K": draws, "errors_K": errors,
        "remount_margin_K": min(margins), "spatial_margin_K": min(spatial),
        "loss_stress_margin_K": min(leakage), "used_insert": sid != "stock",
        "used_inherited": sid != "stock" and sid in hidden["initial_ids"] and arm in SUCCESSORS,
    }
