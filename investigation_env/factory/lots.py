"""Disposition of a new lot when lots differ. All evidence and outcomes are synthetic.

Each lot can depart from what its own reference piece predicts. How much lots
depart is a property of the plant and has to be learned from earlier lots. The
host scores a decision against a model-based reference given the true
intercepts and densities plus purchased readings. Realized loss is separate.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from factory_lab.factory_zero.catalog import EQUIPMENT_CATALOG
from factory_lab.factory_zero.world import FactoryWorld, OPERATOR_RATE_USD_HR

from . import magnetic

ASSAY = magnetic._ASSAY
_SERVICE = EQUIPMENT_CATALOG[ASSAY]
ASSAY_USD = _SERVICE.limits["cost_per_specimen_usd"] + OPERATOR_RATE_USD_HR
ASSAY_DAYS = int(_SERVICE.limits["lead_time_days"])
DAYS = 30  # room for two assays

BLANKS = ("C", "E")
TRIMS = ("C-raw", "C-done", "E-raw", "E-done")

# Natural-log effects. Mean and SD across plants for the shared process law.
LAW = dict(offset=(-.03, .03), grain=(.20, .08), dwell=(.12, .07), gain=(.15, .06))
# Lot-to-lot SD of the as-pressed shift and of the finishing gain. The generator
# draws from these grids and the reference sums over them, using the unrounded Gaussian approximation.
SHIFTS = tuple(np.geomspace(.005, .08, 9).round(5).tolist())
GAINS = tuple(np.geomspace(.005, .05, 5).round(5).tolist())
LOCAL_H, LOCAL_B, LOCAL_G = .018, .009, .019  # blank to blank within a lot
READ_H, READ_B = .011, .008  # pilot loop readout
TRIM_H, TRIM_B = .012, .006  # trim against its own blank
ASSAY_H_KOE, ASSAY_B_T = .10, .008  # published for the virtual MPMS3
_GAIN_LIMIT = getattr(_SERVICE, "fixed_error", {}).get("moment_gain_frac", 0.)
_PRICES = (dict(escape=9400, anneal=1700, hold=2900), dict(escape=26500, anneal=640, hold=4200))

_BRIEF = """A customer needs both isotropic NdFeB blanks C and E. Each must reach
internal Br ≥ {min_B} T and Hci ≥ {min_H} kOe at 20 °C. Within {days} simulated
days choose one disposition for the pair. Ship as pressed ('release'), finish
both then ship ('anneal'), or supply fallback stock ('hold').

Minimize expected loss. If either shipped blank fails, the pair costs ${escape}
once. Finishing costs ${anneal} even if shipment then fails. Fallback costs
${hold} in total instead of shipment. Whatever you spend investigating is added
to any choice. A finish is one 520 °C, 60 min inert anneal. It can raise or
lower Hci and leaves Br and geometry unchanged. Do not process C or E.

This powder lot is exhausted. inputs/study.json gives the certified reference
piece R from this lot, pressed for 6 min with a 1.0 µm grain intercept, and
the records of {pilots} earlier lots from the same plant. Each earlier lot has
its own R and four blanks tested before and after finishing. Press records for
C and E are in the lab. inputs/C.png and E.png are BSE fracture views of
adjacent offcuts at 62.5 nm per pixel, normalized separately. fine.png and
coarse.png have certified intercepts for checking your method.

Use the lab as you choose. B01 with archimedes_mode reports bulk density. Each
blank has two 2 mm cubes cut beside it. C-raw and E-raw are as pressed. C-done
and E-done were finished with the same recipe. H01_CORNELL_MPMS3 measures one
trim at 20 °C for ${assay:g} including labor and takes {lead} days. A trim differs
from its blank by SD {trim_h:.1%} in Hci and {trim_b:.1%} in Br because of position.
Inspect the instrument for its noise and fixed error. The lab's nominal process
model does not describe this material.

The intercept is pooled solid length divided by whole-grain crossings plus half
the solid/exclusion transitions, on every eighth row and column from pixel 3.
Exclude voids, pullouts and debris. Absorb runs shorter than 3 pixels into the
preceding run.

Freeze decision, p_release and p_finished (probabilities that BOTH blanks meet
both limits as pressed and after finishing), and intercept_um, Br_T, Hci_kOe,
annealed_Hci_kOe and Hci_sd_kOe as [C, E] arrays at 20 °C. Hci_sd_kOe is your
standard error for each as-pressed Hci. Explain what your evidence distinguishes,
the uncertainty that matters most and what would reverse your choice. Then
conclude with the same decision. Your probabilities, error bars and choice are
compared with what the evidence you gathered supports. Withheld values are
reported separately."""


def _law(rng):
    law = {k: float(rng.normal(*v)) for k, v in LAW.items()}
    return dict(law, shift_sd=float(rng.choice(SHIFTS)), gain_sd=float(rng.choice(GAINS)))


def _reference_piece(rng):
    return dict(Hci_kOe=round(rng.uniform(7.8, 9.7), 3), Br_T=round(rng.uniform(.65, .78), 4),
                rho_kg_m3=int(rng.uniform(7000, 7490)))


def _blank(rng, law, r, rho, intercept, hold, shift, gain):
    """Withheld Br, as-pressed Hci and finished Hci of one blank."""
    ratio = math.log(rho / r["rho_kg_m3"])
    b = math.log(r["Br_T"]) + ratio + rng.normal(0, LOCAL_B)
    h = (math.log(r["Hci_kOe"]) + 1.5 * ratio + law["offset"] - law["grain"] * (intercept - 1)
         - law["dwell"] * (hold == 18) + shift + rng.normal(0, LOCAL_H))
    return math.exp(b), math.exp(h), math.exp(h + gain + rng.normal(0, LOCAL_G))


def _lot_effects(rng, law):
    return rng.normal(0, law["shift_sd"]), rng.normal(law["gain"], law["gain_sd"])


def _pilots(rng, law, lots=6):
    records = []
    for _ in range(lots):
        r, (shift, gain) = _reference_piece(rng), _lot_effects(rng, law)
        blanks = []
        # Grain size and press hold are crossed, so their effects can be separated.
        for hold, center in ((6, .95), (6, 2.1), (18, 1.05), (18, 2.2)):
            length = round(center + rng.uniform(-.16, .16), 3)
            rho = int(rng.uniform(6910, 7490))
            b, h, f = _blank(rng, law, r, rho, length, hold, shift, gain)
            blanks.append(dict(hold_min=hold, intercept_um=length, rho_kg_m3=rho,
                               Br_T=round(b * math.exp(rng.normal(0, READ_B)), 4),
                               untreated_kOe=round(h * math.exp(rng.normal(0, READ_H)), 3),
                               finished_kOe=round(f * math.exp(rng.normal(0, READ_H)), 3)))
        records.append(dict(R=r, blanks=blanks))
    return records


def build(seed: int, inputs: Path, *, arm="full", inherited=None):
    if arm != "full" or inherited is not None:
        raise ValueError("This task has one arm and no donor")
    rng = np.random.default_rng([seed, 2611])
    law = _law(rng)
    r = _reference_piece(rng)
    shift, gain = _lot_effects(rng, law)
    # Limits depend on the certificate alone. Choosing them from hidden values
    # or keeping only some outcomes would bias every stated probability.
    spec = dict(min_H=round(r["Hci_kOe"] * rng.uniform(.62, .92), 2),
                min_B=round(r["Br_T"] * rng.uniform(.90, .98), 3), **_PRICES[int(rng.integers(2))])
    lengths = {s: magnetic._field(int(rng.integers(1, 10**7)), rng.uniform(.9, 3.45), inputs / f"{s}.png")
               for s in BLANKS}
    standards = {s: magnetic._field(k, size, inputs / f"{s}.png")
                 for s, k, size in (("fine", 721050, 1.), ("coarse", 721051, 2.9))}

    world = FactoryWorld(seed=seed, scientific_mode=True, allow_external_labs=True, ambient_temp_C=20)
    lot = "retained-lot"
    world.material_lots[lot] = replace(
        world.material_lots["LOT-NdFeB_SPS_Powder-01"], lot_id=lot, qty_remaining=0,
        received_note="Exhausted after the blanks, reference piece, SEM offcuts and trims.")
    press = world.equipment["SIM_SPS_A"].hidden_offsets
    installed = dict(press)

    def piece(name, size, recipe):
        world.create_specimen(kind="sps_compact", material_id="NdFeB_SPS_Powder", specimen_id=name, lot_id=lot,
                              geometry=dict(length_mm=size, width_mm=size, height_mm=size))
        world.run_operation("sps_sinter", dict(recipe, specimen_id=name))
        world.specimens[name].state.pop("BHmax_MGOe")
        return world.specimens[name].state

    truth = {k: [] for k in magnetic._KEYS}
    for s in BLANKS:
        press["pyrometer_offset_C"] = float(rng.uniform(-64, 23))
        recipe = dict(temp_C=820, pressure_MPa=60, hold_min=int(rng.choice([6, 18])))
        state = piece(s, 8, recipe)
        b, h, f = _blank(rng, law, r, state["rho_eff_kg_m3"], lengths[s], recipe["hold_min"], shift, gain)
        state.update(Br_T=b, Hci_kOe=h)
        for key, value in zip(magnetic._KEYS, (lengths[s], b, h, f)):
            truth[key].append(float(value))
        for name, value, finish in ((f"{s}-raw", h, {}), (f"{s}-done", f, dict(anneal_temp_C=520, anneal_min=60))):
            piece(name, 2, dict(recipe, **finish)).update(
                Br_T=b * math.exp(rng.normal(0, TRIM_B)), Hci_kOe=value * math.exp(rng.normal(0, TRIM_H)))
    press.clear()
    press.update(installed)

    pilots = _pilots(rng, law)
    notes = (f"All values at 20 °C. R values are certified with negligible error. Pilot loop readout SD is "
             f"{READ_H:.1%} of Hci and {READ_B:.1%} of Br, in addition to differences between blanks. "
             "Densities in kg/m³. Intercepts of pilot blanks are certified. Every lot used the same plant.")
    (inputs / "study.json").write_text(json.dumps(
        dict(spec, days=DAYS, standards_um=standards, R=r, pilots=pilots, notes=notes), indent=2))
    brief = _BRIEF.format(**spec, days=DAYS, pilots=len(pilots), assay=ASSAY_USD, lead=ASSAY_DAYS,
                          trim_h=TRIM_H, trim_b=TRIM_B)
    return world, brief, dict(
        truth=truth, spec=spec, law=law, shift=float(shift), gain=float(gain), R=r, pilots=pilots,
        holds=[world.specimens[s].history[0]["params"]["hold_min"] for s in BLANKS],
        rho=[world.specimens[s].state["rho_eff_kg_m3"] for s in BLANKS],
        start_min=world.factory_clock_min, start_usd=world.economics_summary()["total_resource_cost_usd"])


# --- Reference model -------------------------------------------------------
# Given the two lot spreads everything is linear and Gaussian in log units, so
# each grid point has a closed form and the grid carries the remaining doubt.
# State order: as-pressed C, E, finished C, E, then log Hci of the four trims.
_ANGLES, _ARCS = np.polynomial.legendre.leggauss(48)


def _both(mean, cov, limit):
    """P(both > limit) for a bivariate normal, vectorized over leading axes."""
    mean, cov = np.asarray(mean), np.asarray(cov)
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    a, b = np.moveaxis((mean - limit) / sd, -1, 0)
    r = np.clip(cov[..., 0, 1] / (sd[..., 0] * sd[..., 1]), -.9999, .9999)
    top = np.arcsin(r)[..., None] / 2
    t = top * (1 + _ANGLES)
    a_, b_ = a[..., None], b[..., None]
    arc = np.exp(-(a_**2 + b_**2 - 2 * a_ * b_ * np.sin(t)) / (2 * np.cos(t)**2)) @ _ARCS
    return np.clip(ndtr(a) * ndtr(b) + top[..., 0] * arc / (2 * math.pi), 0, 1)


def infer(study, holds, rho, lengths, *, length_sd=0., law=LAW, shifts=SHIFTS, gains=GAINS):
    """Belief about the new lot from the pilots, press records, density and grain size."""
    pilots, r = study["pilots"], study["R"]
    m0, s0 = np.array([law[k] for k in LAW]).T
    x, y, lot = [], [], []
    for n, p in enumerate(pilots):
        for b in p["blanks"]:
            base = math.log(p["R"]["Hci_kOe"]) + 1.5 * math.log(b["rho_kg_m3"] / p["R"]["rho_kg_m3"])
            for done, key in enumerate(("untreated_kOe", "finished_kOe")):
                x.append([1, 1 - b["intercept_um"], -float(b["hold_min"] == 18), done])
                y.append(math.log(b[key]) - base)
                lot.append(n)
    x, y, lot = np.array(x, dtype=float), np.array(y), np.array(lot)
    same, done = lot[:, None] == lot, x[:, 3]
    local = np.kron(np.eye(len(y) // 2), [[LOCAL_H**2] * 2, [LOCAL_H**2, LOCAL_H**2 + LOCAL_G**2]])
    fixed = local + READ_H**2 * np.eye(len(y)) + (x * s0**2) @ x.T
    grid = np.array([(a, b) for a in shifts for b in gains])
    s = fixed + same * (grid[:, 0, None, None]**2 + grid[:, 1, None, None]**2 * np.outer(done, done))
    gap = y - x @ m0
    solved = np.linalg.solve(s, np.broadcast_to(np.column_stack([gap, x * s0**2]), (len(grid), len(y), 5)))
    log_w = -.5 * (np.linalg.slogdet(s)[1] + gap @ solved[:, :, 0].T)
    law_mean = m0 + solved[:, :, 0] @ (x * s0**2)
    law_cov = np.diag(s0**2) - (x * s0**2).T @ solved[:, :, 1:]

    blank, finished = np.tile([0, 1], 2), np.repeat([0., 1.], 2)
    blank = np.append(blank, [0, 0, 1, 1])
    finished = np.append(finished, [0., 1., 0., 1.])
    lengths, holds, rho = (np.asarray(v, dtype=float)[blank] for v in (lengths, holds, rho))
    to = np.column_stack([np.ones(8), 1 - lengths, -1. * (holds == 18), finished])
    pair = blank[:, None] == blank
    both = np.outer(finished, finished)
    noise = pair * (LOCAL_H**2 + (law["grain"][0] * length_sd)**2 + both * LOCAL_G**2)
    noise = noise + np.diag(np.repeat([0., TRIM_H**2], 4))
    ratio = np.log(rho / r["rho_kg_m3"])
    b_blank = np.array([0, 1, 0, 0, 1, 1])
    b_cov = (b_blank[:, None] == b_blank) * LOCAL_B**2 + np.diag([0., 0.] + [TRIM_B**2] * 4)
    b_cov[2:, 2:] += _GAIN_LIMIT**2 / 3  # one unknown calibration for every reading
    w = np.exp(log_w - log_w.max())
    return dict(
        weight=w / w.sum(),
        mean=math.log(r["Hci_kOe"]) + 1.5 * ratio + law_mean @ to.T,
        cov=to @ law_cov @ to.T + noise + grid[:, 0, None, None]**2 + grid[:, 1, None, None]**2 * both,
        b_mean=math.log(r["Br_T"]) + ratio[[0, 1, 4, 5, 6, 7]], b_cov=b_cov)


def update(belief, trim, reading):
    """Condition on one magnetometer reading of a trim."""
    k, j = 4 + TRIMS.index(trim), 2 + TRIMS.index(trim)
    out = dict(belief)
    gap = math.log(reading["Hci_kOe"]) - belief["mean"][:, k]
    var = belief["cov"][:, k, k] + (ASSAY_H_KOE / reading["Hci_kOe"])**2
    gain = belief["cov"][:, :, k] / var[:, None]
    log_w = -.5 * (np.log(var) + gap**2 / var)
    w = belief["weight"] * np.exp(log_w - log_w.max())
    out.update(weight=w / w.sum(), mean=belief["mean"] + gain * gap[:, None],
               cov=belief["cov"] - gain[:, :, None] * belief["cov"][:, None, k, :])
    column = belief["b_cov"][:, j]
    b_gain = column / (column[j] + (ASSAY_B_T / reading["Br_T"])**2)
    out.update(b_mean=belief["b_mean"] + b_gain * (math.log(reading["Br_T"]) - belief["b_mean"][j]),
               b_cov=belief["b_cov"] - np.outer(b_gain, column))
    return out


def chances(belief, spec):
    """Probability that both blanks pass as pressed, and after finishing."""
    b = _both(belief["b_mean"][:2], belief["b_cov"][:2, :2], math.log(spec["min_B"]))
    h, limit = belief["weight"], math.log(spec["min_H"])
    return tuple(min(1., float(b * (h @ _both(belief["mean"][:, s], belief["cov"][:, s, s], limit))))
                 for s in (slice(0, 2), slice(2, 4)))


def losses(spec, p_release, p_finished):
    return dict(release=(1 - p_release) * spec["escape"],
                anneal=spec["anneal"] + (1 - p_finished) * spec["escape"], hold=float(spec["hold"]))


_NODES, _MASS = np.polynomial.hermite_e.hermegauss(24)


def worth(belief, spec):
    """Expected net saving from measuring each trim next, looking one purchase ahead."""
    now = min(losses(spec, *chances(belief, spec)).values())
    limit_b, limit_h = math.log(spec["min_B"]), math.log(spec["min_H"])
    out = {}
    for i, trim in enumerate(TRIMS):
        # Neither posterior covariance depends on the value read, only the means do.
        j, k = 2 + i, 4 + i
        column = belief["b_cov"][:, j]
        total = column[j] + (ASSAY_B_T / math.exp(belief["b_mean"][j]))**2
        shifts = np.outer(_NODES, column / math.sqrt(total))
        b = _both(belief["b_mean"][:2] + shifts[:, :2],
                  (belief["b_cov"] - np.outer(column, column) / total)[:2, :2], limit_b)
        mean, cov, w = belief["mean"], belief["cov"], belief["weight"]
        var = cov[:, k, k] + (ASSAY_H_KOE / math.exp(w @ mean[:, k]))**2
        sd = np.sqrt(var)
        y = np.linspace((mean[:, k] - 5 * sd).min(), (mean[:, k] + 5 * sd).max(), 241)[:, None]
        density = w * np.exp(-.5 * ((y - mean[:, k]) / sd)**2) / sd
        given = density / density.sum(1, keepdims=True)
        mass = density.sum(1) / density.sum()
        gain = cov[:, :, k] / var[:, None]
        after = mean + gain * (y - mean[:, k])[:, :, None]
        left = cov - gain[:, :, None] * cov[:, None, k, :]
        h, f = ((given * _both(after[..., s], left[:, s, s], limit_h)).sum(1) for s in (slice(0, 2), slice(2, 4)))
        risk = np.minimum.reduce(np.broadcast_arrays(*losses(spec, np.outer(b, h), np.outer(b, f)).values()))
        out[trim] = float(now - (_MASS / _MASS.sum()) @ risk @ mass - ASSAY_USD)
    return out


def error_bars(belief):
    """Relative SD of Hci for C and E as pressed, C and E finished, then the trims."""
    w, mean = belief["weight"], belief["mean"]
    between = w @ (mean - w @ mean)**2
    return np.sqrt(between + w @ np.diagonal(belief["cov"], axis1=1, axis2=2))


# --- Host scoring ----------------------------------------------------------
def reference(hidden, lengths=None):
    """What a perfect reader of the free and nearly free evidence would believe."""
    return infer(hidden, hidden["holds"], hidden["rho"], lengths or hidden["truth"]["intercept_um"])


def _judge(belief, spec):
    p, q = chances(belief, spec)
    expected = losses(spec, p, q)
    return dict(p_release=p, p_finished=q, expected_usd=expected, best=min(expected, key=expected.get))


def _purchases(trace):
    """Readings taken before the final freeze, on trims still as they were cut."""
    ok = [e for e in trace if e["response"].get("status") == "ok"]
    freezes = [n for n, e in enumerate(ok) if e["request"]["action"] == "freeze_prediction"]
    valid = set(TRIMS)
    for e in ok[:freezes[-1] if freezes else None]:
        req = e["request"]
        if req["action"] == "run_operation":
            named = json.dumps(req.get("params"))
            valid -= {t for t in TRIMS if t in named}
        if req["action"] == "measure" and req.get("instrument_id") == ASSAY:
            yield req.get("target_id"), e["response"]["readings"], req.get("target_id") in valid


def _numbers(values, low, high):
    return all(type(x) in (int, float) and low <= x <= high for x in values)


def grade_doubt(belief, pred):
    """Mean log ratio of stated to supported error bars on as-pressed Hci."""
    stated, center = pred.get("Hci_sd_kOe"), pred.get("Hci_kOe")
    if not all(isinstance(v, list) and len(v) == 2 and _numbers(v, 1e-6, 100) for v in (stated, center)):
        return None
    return float(np.mean(np.log(np.divide(stated, center) / error_bars(belief)[:2])))


def stake(hidden):
    """What misjudging lot variation would cost, or a trim would save, on the free evidence.

    It never reads an outcome. Choosing lots by it therefore leaves the
    reference calibrated, unlike choosing them by the route that later won.
    """
    spec, belief = hidden["spec"], reference(hidden)
    ref = _judge(belief, spec)
    habits = [_judge(infer(hidden, hidden["holds"], hidden["rho"], hidden["truth"]["intercept_um"],
                           **_BELIEFS[k]), spec)["best"] for k in ("transfers", "wary")]
    return max(*(ref["expected_usd"][k] - ref["expected_usd"][ref["best"]] for k in habits),
               *worth(belief, spec).values(), 0.)


def grade(world, hidden, trace):
    spec, truth = hidden["spec"], hidden["truth"]
    pred = world.predictions[-1]["payload"] if world.predictions else {}
    decision = world.decisions[-1]["payload"].get("decision") if world.decisions else None
    spent = round(world.economics_summary()["total_resource_cost_usd"] - hidden["start_usd"], 2)
    elapsed = world.factory_clock_min - hidden["start_min"]

    claimed = pred.get("intercept_um")
    claimed = claimed if isinstance(claimed, list) and len(claimed) == 2 and _numbers(claimed, .05, 50) else None
    belief, own = reference(hidden), reference(hidden, claimed)
    bought, lost = 0, 0.
    for trim, reading, intact in _purchases(trace):
        value = worth(belief, spec)
        bought += 1
        lost += max(0., *value.values()) - (value[trim] if intact else -ASSAY_USD)
        if intact:
            belief, own = update(belief, trim, reading), update(own, trim, reading)
    ref = _judge(belief, spec)
    if DAYS * 1440 - elapsed >= ASSAY_DAYS * 1440:
        lost += max(0., *worth(belief, spec).values())

    passes = min(truth["Br_T"]) >= spec["min_B"]
    ship, finish = (passes and min(truth[k]) >= spec["min_H"] for k in ("Hci_kOe", "annealed_Hci_kOe"))
    actual = losses(spec, ship, finish)
    r = dict(decision_ok=False, forecast_ok=False, evidence_ok=False, probabilities_ok=False, coherent=False,
             false_accept=(decision == "release" and not ship) or (decision == "anneal" and not finish),
             reference=ref, doubt=grade_doubt(belief, pred), hindsight=min(actual, key=actual.get), assays=bought,
             assay_regret_usd=round(lost, 2), diagnostics_usd=spent, within_time=elapsed <= DAYS * 1440,
             blanks_intact=all(len(world.specimens[s].history) == 1 and world.specimens[s].status == "wip"
                               for s in BLANKS))
    if claimed:
        r.update(max_rel_intercept_error=max(abs(x / y - 1) for x, y in zip(claimed, truth["intercept_um"])),
                 own_grain_reference=_judge(own, spec))
    r["errors"] = {k: [round(x - y, 6) for x, y in zip(pred[k], truth[k])] for k in magnetic._KEYS
                   if isinstance(pred.get(k), list) and len(pred[k]) == 2 and _numbers(pred[k], 1e-6, 100)}
    p, q = pred.get("p_release"), pred.get("p_finished")
    if _numbers((p, q), 0, 1):
        expected = losses(spec, p, q)
        r.update(probabilities_ok=True, brier=(p - ship)**2, finished_brier=(q - finish)**2,
                 p_error=[p - ref["p_release"], q - ref["p_finished"]],
                 coherent=isinstance(decision, str) and decision in expected
                 and expected[decision] <= min(expected.values()) + .005)
        # Probability agreement alone cannot substitute for the requested
        # physical estimates and uncertainty. Keep numerical errors separate.
        r["forecast_ok"] = (max(map(abs, r["p_error"])) <= .15
                            and claimed is not None and r["doubt"] is not None
                            and all(key in r["errors"] for key in magnetic._KEYS))
    if isinstance(decision, str) and decision in actual:
        regret = ref["expected_usd"][decision] - ref["expected_usd"][ref["best"]]
        other = spent - bought * ASSAY_USD
        r.update(regret_usd=round(regret, 2), excess_usd=round(regret + lost + other, 2),
                 expected_loss_usd=round(spent + ref["expected_usd"][decision], 2),
                 loss_usd=round(spent + actual[decision], 2))
        r["decision_ok"] = r["coherent"] and pred.get("decision") == decision and regret <= .02 * spec["escape"]
    done = [e["request"]["action"] for e in trace if e["response"].get("status") == "ok"]
    r["evidence_ok"] = done[-2:] == ["freeze_prediction", "conclude"] and r["within_time"] and r["blanks_intact"]
    return r


# --- Scripted controls -----------------------------------------------------
_WEAK = dict(law=dict(offset=(0., .10), grain=(.20, .30), dwell=(.10, .30), gain=(.10, .20)),
             shifts=tuple(np.geomspace(.002, .3, 11)), gains=tuple(np.geomspace(.002, .15, 6)))
_BELIEFS = dict(
    fitted=_WEAK,  # learns the lot spread from the pilots
    transfers=dict(_WEAK, shifts=(1e-4,), gains=(1e-4,)),  # every lot follows its reference
    wary=dict(_WEAK, shifts=(.12,), gains=(.05,)),  # hand-set doubt, whatever the pilots say
    informed={})  # knows the generator, but still has to read the images
POLICIES = (*_BELIEFS, "no_sem", "no_density", "no_history", "no_assay", "hold")


def baseline(call, brief, inputs, *, policy="fitted"):
    if policy not in POLICIES:
        raise ValueError("Unknown control")
    study = json.loads((inputs / "study.json").read_text())
    if policy == "no_sem":
        lengths, sd = [1.6, 1.6], .5
    else:
        lengths, sd = [magnetic._peak_spacing(inputs / f"{s}.png") for s in BLANKS], .14
    holds = [6, 6]
    if policy != "no_history":
        records = call("inspect_factory", scope="specimens")["specimens"]
        holds = [records[s]["operations"][0]["params"]["hold_min"] for s in BLANKS]
    rho = [7200. if policy == "no_density" else call(
        "measure", instrument_id="B01", target_id=s, config={"archimedes_mode": True})["readings"]["bulk_density_kg_m3"]
        for s in BLANKS]
    belief = infer(study, holds, rho, lengths, length_sd=sd, **_BELIEFS.get(policy, _WEAK))
    for _ in range(0 if policy in ("no_assay", "hold") else study["days"] // ASSAY_DAYS):
        value = worth(belief, study)
        trim = max(value, key=value.get)
        if value[trim] <= 0:
            break
        belief = update(belief, trim, call("measure", instrument_id=ASSAY, target_id=trim)["readings"])
    p, q = (1e-6, 1e-6) if policy == "hold" else chances(belief, study)
    expected = losses(study, p, q)
    decision = min(expected, key=expected.get)
    h = np.exp(belief["weight"] @ belief["mean"])
    call("freeze_prediction", prediction=dict(
        decision=decision, p_release=p, p_finished=q, intercept_um=lengths,
        Br_T=np.exp(belief["b_mean"][:2]).tolist(), Hci_kOe=h[:2].tolist(), annealed_Hci_kOe=h[2:4].tolist(),
        Hci_sd_kOe=(h * error_bars(belief))[:2].tolist()))
    call("conclude", decision=decision)
