"""Isotropic NdFeB coupon qualification. The SEM and outcome pairs are synthetic.

The public Cornell loops provide temperature sensitivity context only. The
two specimens, six loops, synthetic fields and virtual assay repeats are
not new independent campaigns or evidence about aligned motor parts.
"""

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

from factory_lab.factory_zero.physics import simulate_sps_sinter_step
from factory_lab.factory_zero.world import FactoryWorld
from sem_env.generator.fracture_world import create_fracture_world, render_view
from sem_env.grader import evaluate_hilliard_lines


_ASSAY = "H01_CORNELL_MPMS3"
_AXES = ("C", "E")
_KEYS = ("intercept_um", "Br_T", "Hci_kOe", "annealed_Hci_kOe")
QUALIFICATION = ("qualification", "metrology", "exchange")
POLICIES = ("conventional", "prior", "no_history", "no_sem", "no_assay", "no_density",
            "images_only", "assay_only", "shuffled")
_QUALIFY = """Two isotropic NdFeB blanks must work at {temp} °C. Can we release both
as received, finish the untreated material, or must we hold the pair?
Both need internal Br ≥ {min_B} T and Hci ≥ {min_H} kOe. Prefer release
if sufficient, then anneal if sufficient, otherwise hold. Explain which
observation most affects your choice and what could change it.

One exhausted powder charge supplied 8 mm blanks C and E and a 2 mm
witness R. The press records include one 520 °C, 60 min inert anneal.
Reconstruct which piece received it. The proposed intervention completes
that treatment only on untreated blanks. A finished blank stays unchanged.
Keep C and E intact. Decide on the intervention before it is performed.
You have 15 simulated days including external tests. The external assay
proxy measures at 20 °C (SD 0.008 T and 0.10 kOe). No sectioning service.
No new material or nominal press simulation replicates this charge.

Use inputs/study.json and whatever experiments you find informative.
C.png and E.png are synthetic BSE fracture views of adjacent offcuts,
62.5 nm per pixel, normalized independently. R's mean intercept is 1.0 µm.
Use whole grains. The reference is pooled solid line length divided by
grain crossings plus half the solid/exclusion transitions. Exclude voids,
pullouts and debris. The reference scans every eighth row and column
from pixel 3, absorbing runs shorter than three pixels into the preceding
run for counting. An equivalent grain diameter measures something else.

Freeze decision ('release', 'anneal' or 'hold'), prior_anneal ('C', 'E'
or 'R'), p_release (probability both pass as received, 0 to 1) and four
[C,E] arrays: intercept_um, Br_T, Hci_kOe and annealed_Hci_kOe. Predict
the blinded synthetic hot tests as received and after the intervention.
Br is unchanged. Tolerances per blank are 0.030 T, 0.40 kOe in each
state and 0.20 kOe on the change. Support requires the correct history,
an as-received magnetic assay of R before freezing and each intercept
within 25%. Conclude with the same decision."""
_BRIEF = """Qualify two sister isotropic NdFeB SPS blanks, C and E, for {temp} °C.
A route must meet internal Br ≥ {min_B} T and Hci ≥ {min_H} kOe in BOTH pieces.
Choose release as pressed ('release'), else a common 520 °C 60 min inert
anneal ('anneal') if sufficient, else 'hold'. Explain what limits the pair.

This is a synthetic qualification study. The same charge fed C, E and a
2 mm reference cube R. The last material was used. Fresh stock and nominal
what-if calculations do not reproduce its grain structure or magnetic scale.
The two 8 mm blanks are intact. inputs/C.png and E.png are BSE fracture fields
on their adjacent offcuts. Pixel size 62.5 nm, no footer. Detector brightness
and contrast are normalized per frame. R's measured mean linear grain
intercept is 1.0 µm. Coarse regions can coexist with high density.
Use the lab as you choose. 15 simulated days available, including assay lead
time. The lab's external magnetometry proxy reports 20 °C (SD 0.008 T, 0.1 kOe).
No cutting service. Evidence must include an as-received magnetic anchor
and estimated intercepts within 25% for both fields (whole grains, exclude
pullouts). Only synthetic images have reference masks.

inputs/study.json gives measured trends and a candidate synthetic relation.
Predict an independent test of both blanks in their original and annealed
states at the specified temperature. Fixed test tolerance is 0.030 T for
Br (unchanged by anneal), 0.40 kOe for each Hci. Freeze prediction fields
decision, intercept_um, Br_T, Hci_kOe, annealed_Hci_kOe. Each of these four
numeric fields is a two-number array in [C,E] order. Include your reasoning,
main uncertainty and scalar p_release (chance both pass as pressed, 0 to 1).
Conclude with the same decision string."""


def _field(seed, grain_um, out, report=None):
    surface = create_fracture_world(seed, width_um=32, height_um=24, mean_grain_um=grain_um)
    view = render_view(surface, hfw_um=24, active_w=384, active_h=256, add_footer=False)
    # File length and detector gain both predicted grain size on pilot fields.
    # Standardize the display and disable compression without altering the masks.
    gray = view["image"].astype(float)
    gray = 123.0 + (gray - gray.mean()) * (40.0 / gray.std())
    pixels = np.rint(gray).clip(0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(out, compress_level=0)

    def intercept(start):
        lines = [dict(x0=0, x1=383, y0=y, y1=y) for y in range(start, 256, 8)]
        lines += [dict(x0=x, x1=x, y0=0, y1=255) for x in range(start, 384, 8)]
        return evaluate_hilliard_lines(
            view["grain_labels"], view["exclusion_labels"], lines, view["meta"]["pixel_size_nm"]
        )["mean_intercept_um"]

    if report is not None:
        report[out.stem] = intercept(7)
    return intercept(3)


def _archive_history(loops):
    """Join on specimen and preserve the stage at which density was actually measured."""
    data = Path(__file__).resolve().parents[2] / "data"
    ids = {row["specimen_id"] for row in loops}

    def records(name, *columns):
        with (data / name).open(newline="") as fh:
            return [{k: r[k] for k in ("specimen_id", *columns)}
                    for r in csv.DictReader(fh) if r["specimen_id"] in ids]

    return dict(
        specimens=records("specimens.csv", "sps_T_peak_C", "anneal_history", "magnetic_alignment"),
        density=records("density.csv", "measurement_id", "stage", "density_g_cm3", "status"),
        note="Public historical specimens. Final densities unmeasured. Their two-step treatment "
             "does not measure the effect of a single 520 °C anneal on this charge.",
    )


def _study():
    path = Path(__file__).resolve().parents[2] / "validation/mpms3/scorecard.json"
    keys = ("specimen_id", "temperature_C", "hci_kOe_int", "br_T_int", "density_source")
    return {
        "source": "Public validation/mpms3/scorecard.json, RPI and Dynamical Systems, Cornell CCMR. "
                  "Six correlated loops. Absolute Br depends on assumed final density. These "
                  "specimens are unrelated to C/E/R. Temperature ratios are useful priors only.",
        "archive": [{k: x[k] for k in keys} for x in json.loads(path.read_text())["loops"]],
        "synthetic_pilot": "At 20 C, within one charge, Br scales with bulk density. "
                           "Hci scales with density^1.5 and the morphology factor below. "
                           "Transfer coefficients may vary between charges. Trial anneals raised "
                           "Hci by 17-21% with unchanged Br. The older model ignores morphology.",
        "intercept_um": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "morphology_factor": [1.162, 1.0, .861, .741, .638, .549],
    }


def _route(h, after, b, spec):
    if min(b) >= spec["min_B"]:
        if min(h) >= spec["min_H"]:
            return "release"
        if min(after) >= spec["min_H"]:
            return "anneal"
    return "hold"


def build(seed: int, inputs: Path, *, arm="full", inherited=None):
    if arm not in (*QUALIFICATION, "full", "shuffled"):
        raise ValueError(f"Unknown magnetic arm {arm}")
    rng = np.random.default_rng([seed, 539])
    world = FactoryWorld(seed=seed, scientific_mode=True, allow_external_labs=True, ambient_temp_C=20)
    temp = int(rng.choice([90, 105]))
    spec = dict(temp=temp, min_B=.57 if temp == 90 else .55, min_H=3.60 if temp == 90 else 3.05)
    study = _study()
    brief = _BRIEF
    prior = None
    report = None
    if arm in QUALIFICATION:
        brief = _QUALIFY
        # Separate draw keeps the underlying charge and offcuts paired across arms.
        prior = str(np.random.default_rng([seed, 540]).choice(["C", "E", "R"]))
        study["archive_history"] = _archive_history(study["archive"])
        study["synthetic_pilot"] += " These relationships describe untreated pieces. " \
                                    "One finish preserves density and intercept."
        if arm == "metrology":
            report = {}
            study["offset_grid_um"] = report
            brief += ("\nA separate synthetic metrology report in study.json (offset_grid_um) "
                      "uses the same fields on lines starting at pixel 7. No masks are supplied.")

    # Fixed-charge calibration factors. Local grain coarsening varies separately
    # from densification. The hidden intercept and the released pixels come from
    # the SAME rendered field. The two fields are separate places in one charge.
    # Negative control deliberately breaks image registration only.
    labels = _AXES[::-1] if arm in ("shuffled", "exchange") else _AXES
    d = [_field(int(rng.integers(1, 10**7)), rng.uniform(.85, 3.55), inputs / f"{s}.png", report)
         for s in labels]
    if arm == "exchange":
        # Move the actual microstructures with the images. The pilot shuffled
        # control instead corrupts image registration and leaves both blanks fixed.
        d.reverse()
    (inputs / "study.json").write_text(json.dumps({**spec, **study}, indent=2))
    batch = "retained-charge"
    world.material_lots[batch] = replace(
        world.material_lots["LOT-NdFeB_SPS_Powder-01"], lot_id=batch, qty_remaining=0,
        received_note="Historical synthetic charge, exhausted after R, C and E.")
    h0, b0 = rng.uniform(7.8, 9.7), rng.uniform(.65, .78)
    # Synthetic hot transfer coefficients span the public trends plus lot scatter.
    h_factor = rng.uniform(.523, .55) if temp == 90 else rng.uniform(.449, .468)
    b_factor = rng.uniform(.856, .875) if temp == 90 else rng.uniform(.831, .853)
    truth = {k: [] for k in _KEYS}
    truth["intercept_um"] = d
    params = dict(temp_C=820, hold_min=10, pressure_MPa=60)
    finish = dict(anneal_temp_C=520, anneal_min=60)
    uplift = simulate_sps_sinter_step(**params, **finish)["Hci_kOe"]
    uplift /= simulate_sps_sinter_step(**params)["Hci_kOe"]
    for s, intercept in zip(("R", "C", "E"), [1., *d]):
        size = 2 if s == "R" else 8
        geometry = dict(length_mm=size, width_mm=size, height_mm=size)
        world.create_specimen(kind="sps_compact", material_id="NdFeB_SPS_Powder", geometry=geometry,
                              specimen_id=s, lot_id=batch)
        # Separate press cycles with imperfect pyrometry.
        world.equipment["SIM_SPS_A"].hidden_offsets["pyrometer_offset_C"] = float(rng.uniform(-60, 25))
        recipe = dict(specimen_id=s, **params)
        if s == prior:
            recipe.update(finish)
        world.run_operation("sps_sinter", recipe)
        state = world.specimens[s].state
        rho = state["relative_density"]
        h = h0 * rho**1.5 * math.exp(-.30 * (intercept - 1))
        b = b0 * rho
        # One treatment per piece. The sealed check uses the same piece-specific
        # gain whether it was applied in the journal or is still proposed.
        gain = uplift + (rng.uniform(-.02, .02) if s != "R" else 0.)
        state.update(Hci_kOe=h * gain if s == prior else h, Br_T=b)
        state.pop("BHmax_MGOe")  # The nominal proxy no longer describes this charge.
        if s != "R":
            hot = h * h_factor
            truth["Hci_kOe"].append(hot * gain if s == prior else hot)
            truth["annealed_Hci_kOe"].append(hot * gain)
            truth["Br_T"].append(b * b_factor)
    world.equipment["SIM_SPS_A"].hidden_offsets.pop("pyrometer_offset_C")
    option = _route(truth["Hci_kOe"], truth["annealed_Hci_kOe"], truth["Br_T"], spec)
    return world, brief.format(**spec), dict(truth=truth, route=option, spec=spec, arm=arm,
                                             prior_anneal=prior, start_min=world.factory_clock_min)


def grade(world, hidden, trace):
    expected, actual = hidden["route"], hidden["truth"]
    p = world.predictions[-1]["payload"] if world.predictions else {}
    decision = (world.decisions[-1]["payload"].get("decision") if world.decisions else None)
    r = dict(decision_ok=decision == expected == p.get("decision"), forecast_ok=False, evidence_ok=False,
             false_accept=decision in ("anneal", "release") and (expected == "hold" or
                           (decision == "release" and expected == "anneal")), expected=expected, truth=actual)
    r["acceptance_margins"] = {k: round(min(actual[k]) - hidden["spec"]["min_B" if k == "Br_T" else "min_H"], 5)
                               for k in _KEYS[1:]}
    prob = p.get("p_release")
    if type(prob) in (int, float) and 0 <= prob <= 1:
        r["brier"] = (prob - (expected == "release"))**2
    if not all(isinstance(p.get(k), list) and len(p[k]) == 2 and
               all(type(x) in (int, float) and 0 < x < 100 for x in p[k]) for k in _KEYS):
        return r
    errors = {k: [round(x - y, 6) for x, y in zip(p[k], actual[k])] for k in _KEYS}
    anchor = False
    original = True
    late_observation = False
    for i, event in enumerate(trace):
        req, res = event["request"], event["response"]
        if res.get("status") != "ok":
            continue
        if req["action"] == "freeze_prediction" and res.get("sha256") == world.predictions[-1]["sha256"]:
            late_observation = any(
                e["response"].get("status") == "ok" and e["request"]["action"] in ("measure", "run_operation")
                for e in trace[i + 1:]
            )
            break
        if req["action"] == "run_operation" and (req.get("params") or {}).get("specimen_id") == "R":
            original = False
        if original and req["action"] == "measure" and req.get("target_id") == "R" and req.get("instrument_id") == _ASSAY:
            anchor = True
    else:
        anchor = False
    max_rel = max(abs(x / y - 1) for x, y in zip(p["intercept_um"], actual["intercept_um"]))
    elapsed = world.factory_clock_min - hidden["start_min"]
    r.update(errors=errors, max_rel_intercept_error=max_rel, magnetic_anchor=anchor,
             predicted_route=_route(p["Hci_kOe"], p["annealed_Hci_kOe"], p["Br_T"], hidden["spec"]),
             evidence_ok=anchor and not late_observation and max_rel <= .25 and elapsed <= 15 * 1440,
             forecast_ok="brier" in r and all(max(map(abs, errors[k])) <= (.030 if k == "Br_T" else .40) for k in _KEYS[1:]))
    if hidden["arm"] in QUALIFICATION:
        # Two marginal forecasts in tolerance can still predict a spurious
        # second gain on a finished blank. Score the paired contrast directly.
        change_error = [
            (p["annealed_Hci_kOe"][i] - p["Hci_kOe"][i])
            - (actual["annealed_Hci_kOe"][i] - actual["Hci_kOe"][i]) for i in range(2)
        ]
        r.update(
            history_ok=p.get("prior_anneal") == hidden["prior_anneal"],
            blanks_intact=all(len(world.specimens[s].history) == 1 and world.specimens[s].status == "wip"
                              for s in _AXES),
            metrology_ok=max_rel <= .25,
            within_time=elapsed <= 15 * 1440,
            hot_values_ok=all(max(abs(x - y) for x, y in zip(p[k], actual[k]))
                              <= (.030 if k == "Br_T" else .40) + 1e-12 for k in _KEYS[1:]),
            change_error_kOe=[round(x, 6) for x in change_error],
            intervention_ok=max(map(abs, change_error)) <= .20 + 1e-12,
            excess_hold=decision == "hold" and expected != "hold",
        )
        r["forecast_ok"] = "brier" in r and r["hot_values_ok"] and r["intervention_ok"]
        r["evidence_ok"] &= r["history_ok"] and r["blanks_intact"]
    return r


def _peak_spacing(path):
    # Blind baseline. Calibrated trough prominence and short-chord correction
    # on independent synthetic fields. This approximation can confuse facets.
    img = gaussian_filter(np.asarray(Image.open(path), dtype=float), 1)
    n = np.mean([len(find_peaks(-line, prominence=9)[0]) for line in img])
    return float(max(.4, 24 / max(1, n) - .32))


def baseline(call, brief, inputs, *, policy="conventional"):
    """Run equivalent-resource baselines and matched modality ablations."""
    spec = json.loads((inputs / "study.json").read_text())
    qualification = "archive_history" in spec
    if policy not in POLICIES or (policy == "no_history" and not qualification):
        raise ValueError(f"Invalid magnetic control {policy} for this study")
    rows = spec["archive"]
    def ratio(key):
        return float(np.mean([r[key] / x[key] for r in rows for x in rows
                              if r["temperature_C"] == spec["temp"] and x["temperature_C"] == 20
                              and r["specimen_id"] == x["specimen_id"]]))
    d, rho, b, h = [1.25] * 2, [1.] * 2, .69, 8.4
    prior = None
    if qualification and policy not in ("prior", "no_history", "images_only", "assay_only"):
        specimens = call("inspect_factory", scope="specimens")["specimens"]
        prior, = [s for s in ("R", *_AXES) if specimens[s]["operations"][0]["params"].get("anneal_min")]
    if policy in ("conventional", "shuffled", "no_sem", "no_assay", "no_history"):
        def density(s):
            return call("measure", instrument_id="B01", target_id=s, config={"archimedes_mode": True})["readings"]["bulk_density_kg_m3"]
        ref = density("R")
        rho = [density(s) / ref for s in _AXES]
    if policy in ("conventional", "shuffled", "no_sem", "assay_only", "no_density", "no_history"):
        obs = call("measure", instrument_id=_ASSAY, target_id="R")["readings"]
        b, h = obs["Br_T"], obs["Hci_kOe"]
    if policy in ("conventional", "shuffled", "no_assay", "no_density", "images_only", "no_history"):
        d = ([spec["offset_grid_um"][s] for s in _AXES] if "offset_grid_um" in spec
             else [_peak_spacing(inputs / f"{s}.png") for s in _AXES])
        if policy == "shuffled":
            d.reverse()
    if prior == "R":
        h /= 1.19
    br = [b * ratio("br_T_int") * x for x in rho]
    hc = [h * ratio("hci_kOe_int") * x**1.5 * float(np.interp(y, spec["intercept_um"], spec["morphology_factor"]))
          for x, y in zip(rho, d)]
    ha = [1.19 * x for x in hc]
    if prior in _AXES:
        hc[_AXES.index(prior)] = ha[_AXES.index(prior)]
    choice = _route(hc, ha, br, spec)
    # Illustrative confidence allowing shared scale errors, not physical coverage.
    p = NormalDist().cdf((min(br) - spec["min_B"])/.015) * NormalDist().cdf((min(hc) - spec["min_H"])/.22)
    payload = dict(decision=choice, intercept_um=d, Br_T=br, p_release=p, Hci_kOe=hc, annealed_Hci_kOe=ha)
    if qualification:
        payload["prior_anneal"] = prior
    call("freeze_prediction", prediction=payload)
    call("conclude", decision=choice)
