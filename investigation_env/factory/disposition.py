"""Charge disposition under uncertain treatment response. All new evidence is synthetic."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from factory_lab.factory_zero.instruments import _ok, _unsupported
from factory_lab.factory_zero.catalog import EQUIPMENT_CATALOG
from factory_lab.factory_zero.world import FactoryWorld, OPERATOR_RATE_USD_HR
from . import magnetic

# Same external service fee and one operator hour debited by the lab.
_TRIM_COST = EQUIPMENT_CATALOG[magnetic._ASSAY].limits["cost_per_specimen_usd"] + OPERATOR_RATE_USD_HR

_BRIEF = """An order needs both isotropic NdFeB blanks C and E at {temp} °C.
Both must reach internal Br ≥ {min_B} T and Hci ≥ {min_H} kOe. In 15 simulated
days decide whether to ship as received ('release'), finish all untreated
blanks then ship ('anneal'), or switch to fallback stock ('hold'). Keep both
blanks intact. Decide before processing. Explain the critical uncertainty,
what your evidence distinguishes and what could reverse your choice.

Minimize expected loss for the pair. A failure of either shipped blank
costs ${escape} once. Finishing costs ${anneal} even if shipment fails.
Fallback costs ${hold} total instead of shipment. Add all investigation
resource costs since opening the desk to any choice. Use your own joint pass
probabilities for this decision. Realized cost, disposition with hindsight
and probability scores are also checked separately.

This virtual charge is exhausted. C and E are nominal 8 mm cubes. R is a
2 mm reference from the same powder, 1.0 µm intercept, 6 min press hold,
untreated. See press records for each blank. A finish is one 520 °C 60 min
inert anneal. An already finished blank stays as is. Within this study a
finish can increase Hci or leave it unchanged and preserves Br and geometry.
Stock simulations cannot reproduce this material. inputs/study.json has
the R measurement and earlier paired trials from this process at duty.
Their press histories and grain sizes may be confounded. All qualification
observations and costs are synthetic. Historical loops are context only.

Use the lab as you choose. B01 immersion (archimedes_mode=true) assumes
sealed surfaces. Each air and immersed reading has SD 0.3 mg plus a persistent
immersion setup error of SD 0.15 mg per piece. Dimensions are nominal.
One optional external slot is available, 14 days and ${trim_cost:g} including labor.
Use measure on H01_CORNELL_MPMS3 with target_id C or E and config
{{"offcut":true,"condition":"current"}} or condition "finished". This
consumes one adjacent 2 mm trim, never the blank, and returns one duty loop
summary. SD vs blank including local variation is 0.009 T and 0.13 kOe.
This special order replaces the ordinary room-temperature service.

inputs/C.png and E.png are adjacent BSE fracture fields, 62.5 nm/pixel,
normalized separately. fine.png and coarse.png have certified synthetic
intercepts. Count whole grains, excluding voids, pullouts and debris.
Reference intercept is pooled solid length divided by crossings plus half
the solid/exclusion transitions on every eighth row and column from pixel 3,
absorbing runs shorter than 3 pixels into the preceding run for counting.
SEM is diagnosed separately at 25% relative error.

Freeze decision, prior_anneal ('C','E' or 'none'), intercept_um, Br_T,
Hci_kOe, annealed_Hci_kOe (four numeric arrays in [C,E] order at duty),
p_release and p_finished (0 to 1 probabilities BOTH pass as received and
after finishing respectively). Include your interpretation. Then conclude
with the same decision. Predict independent withheld values within 0.030 T,
0.40 kOe and the change on each blank within 0.20 kOe. Joint success requires
these forecasts, correct history, intact blanks, timely evidence, a decision
consistent with your probabilities and the lowest realized disposition cost."""


class ChargeWorld(FactoryWorld):
    """Special-order trim and a size-sensitive buoyancy measurement."""

    def _read_instrument(self, instrument_id, target_id, config):
        if instrument_id == magnetic._ASSAY:
            if self.trim_used:
                return _unsupported(instrument_id, "The only slot was used. See the specimen record.")
            if (target_id not in self.trims or config.get("offcut") is not True
                    or set(config) != {"offcut", "condition"}
                    or config["condition"] not in ("current", "finished")):
                return _unsupported(instrument_id, "Select C or E, offcut=true, condition=current or finished.")
            self.trim_used = True
            reading = self.trims[target_id][config["condition"]]
            return _ok(instrument_id, dict(reading, offcut_of=target_id, edge_mm=2,
                                           condition=config["condition"], lead_time_days=14),
                       duration_min=14 * 1440, operator_min=60)
        result = super()._read_instrument(instrument_id, target_id, config)
        if (instrument_id in ("B01", "SH17") and target_id in self.immersion
                and config.get("archimedes_mode") and result.get("status") == "ok"):
            # Replace the generic density estimate. A 2 mm cube displaces only about 8 mg.
            state = self.specimens[target_id].state
            water = 998.2
            wet = state["mass_g"] * (1 - water / state["rho_eff_kg_m3"])
            wet += self.equipment[instrument_id].hidden_offsets.get("mass_offset_g", 0.)
            wet = round(wet + self.immersion[target_id] + float(self.rng.normal(0, .0003)), 4)
            r = result["readings"]
            rho = water * r["mass_g"] / (r["mass_g"] - wet)
            r.update(immersed_g=wet, water_kg_m3=water, bulk_density_kg_m3=round(rho, 2),
                     apparent_void_fraction=round(max(0., 1 - rho / r["reference_density_kg_m3"]), 5))
        return result


def _process(seed):
    rng = np.random.default_rng([seed, 1482])
    temp = int(rng.choice([90, 105]))
    spec = dict(temp=temp, min_B=.57 if temp == 90 else .55, min_H=3.60 if temp == 90 else 3.05)
    prices = [dict(escape=9400, anneal=1700, hold=2900), dict(escape=26500, anneal=640, hold=4200)]
    spec.update(prices[int(rng.integers(2))])
    # Two possible responses with overlapping observables. No family ID in the inputs.
    grain = bool(rng.integers(2))
    alpha, beta = (.33, .03) if grain else (.075, .235)
    gain = rng.uniform(.025, .115) if grain else rng.uniform(.15, .265)
    return rng, spec, alpha, beta, gain


def _response(rng, spec, alpha, beta, gain, reference, rho, intercept, hold):
    # Shared lot reference. Local scatter persists in both potential outcomes.
    hf, bf = (.536, .865) if spec["temp"] == 90 else (.458, .842)
    ratio = rho / reference["rho_kg_m3"]
    h = reference["Hci_kOe"] * hf * ratio**1.5 * math.exp(-alpha * (intercept - 1) - beta * (hold == 18))
    b = reference["Br_T"] * bf * ratio
    h *= 1 + rng.normal(0, .018)
    b *= 1 + rng.normal(0, .009)
    return b, h, h * (1 + max(0., gain + rng.normal(0, .019)))


def _calibration(seed, spec, alpha, beta, gain):
    rng = np.random.default_rng([seed, 1483])
    pilots = []
    for _ in range(4):
        ref = dict(Hci_kOe=round(rng.uniform(7.8, 9.7), 3), Br_T=round(rng.uniform(.65, .78), 4),
                   rho_kg_m3=int(rng.uniform(7000, 7490)))
        pairs = []
        for hold, center in [(6, .8), (6, 1.1), (18, 1.8), (18, 2.25), (6, 2.), (18, .9)]:
            length = round(center + rng.uniform(-.16, .16), 3)
            rho = int(rng.uniform(6910, 7490))
            b, h, f = _response(rng, spec, alpha, beta, gain, ref, rho, length, hold)
            pairs.append(dict(hold_min=hold, intercept_um=length, rho_kg_m3=rho,
                              Br_T=round(b + rng.normal(0, .006), 4),
                              untreated_kOe=round(h + rng.normal(0, .065), 3),
                              finished_kOe=round(f + rng.normal(0, .065), 3)))
        pilots.append(dict(R_20C=ref, pairs_at_duty=pairs))
    return pilots


def build(seed: int, inputs: Path, *, arm="full", inherited=None):
    if arm != "full":
        raise ValueError("Disposition uses the full charge record")
    rng, spec, alpha, beta, gain = _process(seed)
    study = magnetic._study()
    fields = {s: magnetic._field(int(rng.integers(1, 10**7)), rng.uniform(.9, 3.45), inputs / f"{s}.png")
              for s in magnetic._AXES}
    standards = {s: magnetic._field(k, size, inputs / f"{s}.png")
                 for s, k, size in [("fine", 721050, 1.), ("coarse", 721051, 2.9)]}
    world = ChargeWorld(seed=seed, scientific_mode=True, allow_external_labs=True, ambient_temp_C=20)
    world.trims, world.immersion, world.trim_used = {}, {}, False
    batch = "retained-charge"
    world.material_lots[batch] = replace(
        world.material_lots["LOT-NdFeB_SPS_Powder-01"], lot_id=batch, qty_remaining=0,
        received_note="Exhausted after specimens, SEM sections and reserved trims.")
    reference = dict(Hci_kOe=rng.uniform(7.8, 9.7), Br_T=rng.uniform(.65, .78))
    prior = str(rng.choice(["C", "E", "none"]))
    truth = {k: [] for k in magnetic._KEYS}
    for s in ("R", "C", "E"):
        size = 2 if s == "R" else 8
        world.create_specimen(kind="sps_compact", material_id="NdFeB_SPS_Powder",
                              geometry=dict(length_mm=size, width_mm=size, height_mm=size),
                              specimen_id=s, lot_id=batch)
        hold = 6 if s == "R" else int(rng.choice([6, 18]))
        world.equipment["SIM_SPS_A"].hidden_offsets["pyrometer_offset_C"] = float(rng.uniform(-64, 23))
        recipe = dict(specimen_id=s, temp_C=820, pressure_MPa=60, hold_min=hold)
        if s == prior:
            recipe.update(anneal_temp_C=520, anneal_min=60)
        world.run_operation("sps_sinter", recipe)
        state = world.specimens[s].state
        state.pop("BHmax_MGOe")
        rho = state["rho_eff_kg_m3"]
        dims = [float(size + rng.normal(0, .025)) for _ in range(3)]
        state.update(actual_dims_mm=dims, mass_g=rho * math.prod(dims) / 1e6)
        world.immersion[s] = float(rng.normal(0, .00015))
        if s == "R":
            state.update(reference)
            reference["rho_kg_m3"] = rho
            continue
        b, h, f = _response(rng, spec, alpha, beta, gain, reference, rho, fields[s], hold)
        current = f if s == prior else h
        hf, bf = (.536, .865) if spec["temp"] == 90 else (.458, .842)
        state.update(Hci_kOe=current / hf, Br_T=b / bf)
        for key, value in zip(magnetic._KEYS, (fields[s], b, current, f)):
            truth[key].append(float(value))
        # Draw each potential measurement at manufacture, independent of query order.
        db, dh = rng.normal(0, .009), rng.normal(0, .13)
        world.trims[s] = {
            condition: dict(temperature_C=spec["temp"], Br_T=round(b + db, 4), Hci_kOe=round(v + dh, 3))
            for condition, v in (("current", current), ("finished", f))}
    world.equipment["SIM_SPS_A"].hidden_offsets.pop("pyrometer_offset_C")
    observed = dict(Hci_kOe=round(reference["Hci_kOe"] + rng.normal(0, .10), 3),
                    Br_T=round(reference["Br_T"] + rng.normal(0, .008), 4))
    data = dict(**spec, archive=study["archive"], source=study["source"],
                archive_history=magnetic._archive_history(study["archive"]),
                standards_um=standards, R_20C=observed,
                notes="R at 20 C SD 0.008 T, 0.10 kOe. Each pilot charge has its own R with precision "
                      "reference values, then six paired tests before and after finishing at duty. "
                      "Pilot loop readout SD 0.006 T and 0.065 kOe in addition to local material scatter. "
                      "All pilots and target use the same process family. Densities in kg/m³.",
                synthetic_calibration=_calibration(seed, spec, alpha, beta, gain))
    (inputs / "study.json").write_text(json.dumps(data, indent=2))
    route = magnetic._route(truth["Hci_kOe"], truth["annealed_Hci_kOe"], truth["Br_T"], spec)
    return world, _BRIEF.format(**spec, trim_cost=_TRIM_COST), dict(truth=truth, route=route, spec=spec, arm=arm,
        prior_anneal=prior, start_min=world.factory_clock_min,
        start_usd=world.economics_summary()["total_resource_cost_usd"])


def losses(spec, p_release, p_finished):
    return dict(release=(1 - p_release) * spec["escape"],
                anneal=spec["anneal"] + (1 - p_finished) * spec["escape"], hold=spec["hold"])


def grade(world, hidden, trace):
    # Reuse paired hot-value, effect and process-history diagnostics. SEM is
    # reported separately and buying a particular assay is never mandatory.
    result = magnetic.grade(world, {**hidden, "arm": "qualification"}, trace)
    result.pop("magnetic_anchor", None)
    pred = world.predictions[-1]["payload"] if world.predictions else {}
    p, q = pred.get("p_release"), pred.get("p_finished")
    valid = all(type(x) in (int, float) and 0 <= x <= 1 for x in (p, q)) and p <= q
    result.update(probabilities_ok=valid, coherent=False, evidence_ok=False)
    result["forecast_ok"] &= valid
    if not valid or not world.decisions:
        result["decision_ok"] = False
        return result
    spec, route = hidden["spec"], hidden["route"]
    decision = world.decisions[-1]["payload"].get("decision")
    expected = losses(spec, p, q)
    actual = losses(spec, route == "release", route != "hold")
    result.update(finished_brier=(q - (route != "hold"))**2, expected_usd=expected,
                  unnecessary_finish=decision == "anneal" and route == "release")
    if isinstance(decision, str) and decision in actual:
        costs = round(world.economics_summary()["total_resource_cost_usd"] - hidden["start_usd"], 2)
        result.update(coherent=expected[decision] <= min(expected.values()) + .005,
                      diagnostics_usd=costs, loss_usd=costs + actual[decision],
                      regret_usd=costs + actual[decision] - min(actual.values()))
    result["decision_ok"] &= result["coherent"]
    actions = [e["request"]["action"] for e in trace if e["response"].get("status") == "ok"]
    result["evidence_ok"] = (actions[-2:] == ["freeze_prediction", "conclude"]
                             and all(result.get(k) for k in ("history_ok", "blanks_intact", "within_time")))
    return result


def _fit(data):
    """Fit on the released pilots only. Downstream uncertainty is illustrative."""
    x, y = [], []
    for lot in data["synthetic_calibration"]:
        r = lot["R_20C"]
        for row in lot["pairs_at_duty"]:
            x.append([1., math.log(row["rho_kg_m3"] / r["rho_kg_m3"]),
                      row["intercept_um"] - 1., row["hold_min"] == 18])
            y.append(np.log([row["Br_T"] / r["Br_T"], row["untreated_kOe"] / r["Hci_kOe"],
                             row["finished_kOe"] / row["untreated_kOe"]]))
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _best_probe(data, br, current, finished, passed, treated, rng):
    """Estimated reduction in risk from a single trim. Bin noisy joint outcomes."""
    def risk(a, b):
        return np.minimum.reduce([a * data["escape"], b * data["escape"] + data["anneal"],
                                  np.full_like(a, data["hold"])])
    best, probe = risk(1. - passed.mean(), 1. - treated.mean()) - _TRIM_COST, None
    for i, s in enumerate(magnetic._AXES):
        for condition, h in (("current", current), ("finished", finished)):
            b = br[:, i] + rng.normal(0, .009, len(br))
            v = h[:, i] + rng.normal(0, .13, len(br))
            bins = np.digitize(b, data["min_B"] + np.arange(-3, 4) * .009) * 8
            bins += np.digitize(v, data["min_H"] + np.arange(-3, 4) * .13)
            counts = np.bincount(bins)
            a, t = (np.bincount(bins, weights=~p) / counts.clip(1) for p in (passed, treated))
            score = np.average(risk(a, t), weights=counts)
            if score < best:
                best, probe = score, (s, i, condition, h[:, i])
    return probe


POLICIES = ("conventional", "prior", "no_sem", "no_history", "no_density", "no_assay", "shuffled")


def baseline(call, brief, inputs, *, policy="conventional"):
    if policy not in POLICIES:
        raise ValueError("Unknown disposition control")
    data = json.loads((inputs / "study.json").read_text())
    rng = np.random.default_rng(1837)
    n = 8192
    axes = magnetic._AXES
    holds, prior = [6, 6], "none"
    if policy not in ("prior", "no_history"):
        records = call("inspect_factory", scope="specimens")["specimens"]
        for i, s in enumerate(axes):
            recipe = records[s]["operations"][0]["params"]
            holds[i] = recipe["hold_min"]
            if recipe.get("anneal_min"):
                prior = s
    rho = np.full(2, 7300.)
    ref, ref_sd = 7300., 180.
    if policy not in ("prior", "no_density"):
        def density(s):
            obs = call("measure", instrument_id="B01", target_id=s, config={"archimedes_mode": True})
            return obs["readings"]["bulk_density_kg_m3"]
        rho = np.array([density(s) for s in axes])
        # Shrink the noisy R reading toward the pilot range.
        ref = .85 * ref + .15 * density("R")
        ref_sd = 165.
    lengths, sd = [1.45, 1.45], .50
    if policy not in ("prior", "no_sem"):
        lengths = [magnetic._peak_spacing(inputs / f"{s}.png") for s in axes]
        sd = .135
        if policy == "shuffled":
            lengths.reverse()
    x = np.ones((n, 2, 4))
    x[:, :, 1] = np.log(rho / rng.normal(ref, ref_sd, (n, 1)))
    x[:, :, 2] = rng.normal(lengths, sd, (n, 2)) - 1
    x[:, :, 3] = np.array(holds) == 18
    factors = np.exp(x @ _fit(data))
    r = data["R_20C"]
    br = rng.normal(r["Br_T"], .008, (n, 1)) * factors[:, :, 0] + rng.normal(0, .007, (n, 2))
    h = rng.normal(r["Hci_kOe"], .10, (n, 1)) * factors[:, :, 1] + rng.normal(0, .09, (n, 2))
    f = np.maximum(h, h * factors[:, :, 2] + rng.normal(0, .09, (n, 2)))
    if prior in axes:
        i = axes.index(prior)
        h[:, i] = f[:, i]
    passed, treated = (np.all((br >= data["min_B"]) & (v >= data["min_H"]), axis=1) for v in (h, f))
    weights = np.ones(n)
    if policy not in ("prior", "no_assay"):
        probe = _best_probe(data, br, h, f, passed, treated, rng)
        if probe:
            s, i, condition, v = probe
            obs = call("measure", instrument_id=magnetic._ASSAY, target_id=s,
                       config=dict(offcut=True, condition=condition))["readings"]
            z = ((br[:, i] - obs["Br_T"]) / .009)**2 + ((v - obs["Hci_kOe"]) / .13)**2
            weights = np.exp(-.5 * (z - z.min()))
    p, q = (float(np.average(y, weights=weights)) for y in (passed, treated))
    costs = losses(data, p, q)
    decision = min(costs, key=costs.get)
    b, u, a = (np.average(y, weights=weights, axis=0).tolist() for y in (br, h, f))
    call("freeze_prediction", prediction=dict(decision=decision, prior_anneal=prior, intercept_um=lengths,
         Br_T=b, Hci_kOe=u, annealed_Hci_kOe=a, p_release=p, p_finished=q))
    call("conclude", decision=decision)
