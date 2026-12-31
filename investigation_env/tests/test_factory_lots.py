"""Lots that differ from their own reference, scored against a model-based reference."""

import copy
import json
import math

import numpy as np
import pytest

pytest.importorskip("factory_lab.factory_zero")
pytest.importorskip("cv2")
from investigation_env.factory import lots

ASSAY = "H01_CORNELL_MPMS3"


@pytest.fixture(scope="module")
def lot(tmp_path_factory):
    inputs = tmp_path_factory.mktemp("lot")
    world, brief, hidden = lots.build(31, inputs)
    return inputs, world, brief, hidden


def test_evidence_hides_answers_and_the_lot_spread(lot):
    inputs, world, brief, hidden = lot
    data = json.loads((inputs / "study.json").read_text())
    assert not {"truth", "route", "spread", "shift", "law"} & data.keys()
    assert "spread" not in brief.lower() and "lot-to-lot" not in brief.lower()
    altered = copy.deepcopy(world)
    for s in (*lots.BLANKS, *lots.TRIMS):
        for key in ("Hci_kOe", "Br_T"):
            altered.specimens[s].state[key] *= 1.3
    plan = [dict(action="measure", instrument_id=ASSAY, target_id=t) for t in lots.TRIMS]

    def visible(w):
        branches = [w.simulate_what_if(plan=plan, initialization=i) for i in ("nominal", "estimated_current_state")]
        return json.dumps([w.inspect_factory(), branches], default=str)

    # Free inspection and what-if runs cannot depend on a withheld value.
    assert visible(copy.deepcopy(world)) == visible(altered)
    # The paid measurement does.
    a, b = (w.measure(instrument_id=ASSAY, target_id="C-raw")["readings"]["Hci_kOe"] for w in (copy.deepcopy(world), altered))
    assert b > 1.2 * a


def test_build_is_reproducible(lot, tmp_path):
    inputs, world, brief, hidden = lot
    again, same_brief, same = lots.build(31, tmp_path)
    assert same_brief == brief and same == hidden
    assert (tmp_path / "study.json").read_bytes() == (inputs / "study.json").read_bytes()
    assert (tmp_path / "C.png").read_bytes() == (inputs / "C.png").read_bytes()


def test_the_lab_magnetometer_reads_trims_but_not_blanks(lot):
    world = copy.deepcopy(lot[1])
    start = world.factory_clock_min
    assert world.measure(instrument_id=ASSAY, target_id="C")["status"] == "unsupported"
    raw = world.measure(instrument_id=ASSAY, target_id="C-raw")
    assert raw["status"] == "ok" and raw["costs"]["total_usd"] == lots.ASSAY_USD
    assert world.factory_clock_min == start + lots.ASSAY_DAYS * 1440
    for name, trim in (("C-raw", "Hci_kOe"), ("E-done", "annealed_Hci_kOe")):
        blank = lot[3]["truth"][trim][lots.BLANKS.index(name[0])]
        assert abs(math.log(world.specimens[name].state["Hci_kOe"] / blank)) < 5 * lots.TRIM_H


def test_pilot_lots_differ_by_the_drawn_spread():
    """Remove the drawn law from each pilot blank. What is left per lot is its shift."""
    found = {}
    for spread in (min(lots.SHIFTS), max(lots.SHIFTS)):
        means = []
        for seed in range(60):
            law = dict(offset=-.03, grain=.2, dwell=.12, gain=.15, shift_sd=spread, gain_sd=.01)
            for p in lots._pilots(np.random.default_rng([seed, 9]), law):
                r = p["R"]
                means.append(np.mean([
                    math.log(b["untreated_kOe"] / r["Hci_kOe"]) - 1.5 * math.log(b["rho_kg_m3"] / r["rho_kg_m3"])
                    + .03 + .2 * (b["intercept_um"] - 1) + .12 * (b["hold_min"] == 18) for b in p["blanks"]]))
        found[spread] = np.std(means)
    within = math.hypot(lots.LOCAL_H, lots.READ_H) / math.sqrt(4)
    for spread, sd in found.items():
        assert sd == pytest.approx(math.hypot(spread, within), rel=.12)


def test_requirement_uses_public_facts_only(lot):
    """Selecting lots or limits on hidden outcomes would bias every probability."""
    spec, r = lot[3]["spec"], json.loads((lot[0] / "study.json").read_text())["R"]
    assert .5 < spec["min_H"] / r["Hci_kOe"] < 1 and .85 < spec["min_B"] / r["Br_T"] < 1


def imagined(seed):
    """One lot straight from the generator's own functions, without images or a lab."""
    rng = np.random.default_rng([seed, 77])
    law, r = lots._law(rng), lots._reference_piece(rng)
    effects = lots._lot_effects(rng, law)
    lengths, holds, rho = rng.uniform(.9, 3.4, 2), rng.choice([6, 18], 2), rng.uniform(6910, 7490, 2)
    b, h, f = np.transpose([lots._blank(rng, law, r, *x, *effects) for x in zip(rho, lengths, holds)])
    gain = rng.uniform(-lots._GAIN_LIMIT, lots._GAIN_LIMIT)
    readings = {}
    for i, name in enumerate(lots.TRIMS):
        true_b = b[i // 2] * math.exp(rng.normal(0, lots.TRIM_B)) * (1 + gain)
        true_h = (f if i % 2 else h)[i // 2] * math.exp(rng.normal(0, lots.TRIM_H))
        readings[name] = dict(Br_T=true_b + rng.normal(0, lots.ASSAY_B_T), Hci_kOe=true_h + rng.normal(0, lots.ASSAY_H_KOE))
    study = dict(R=r, pilots=lots._pilots(rng, law))
    return study, dict(holds=holds, rho=rho, lengths=lengths), readings, (b, h, f), law


def test_joint_probability_matches_scipy():
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(4)
    for rho in (0, .3, .9, .99, -.4):
        mean, sd = rng.normal(0, 1, 2), rng.uniform(.5, 2, 2)
        cov = np.outer(sd, sd) * [[1, rho], [rho, 1]]
        exact = multivariate_normal(-mean, cov, seed=1, maxpts=200000, abseps=1e-9).cdf([-.2, -.2])
        assert lots._both(mean, cov, .2) == pytest.approx(exact, abs=2e-6)


def test_posterior_matches_a_direct_covariance_calculation():
    """Condition every observation at once, writing each covariance from the model statement."""
    from scipy.stats import multivariate_normal
    study, facts, readings, _, _ = imagined(3)
    r, rows = study["R"], []
    for n, pilot in enumerate(study["pilots"]):
        for k, x in enumerate(pilot["blanks"]):
            for done in (0, 1):
                base = math.log(pilot["R"]["Hci_kOe"]) + 1.5 * math.log(x["rho_kg_m3"] / pilot["R"]["rho_kg_m3"])
                rows.append((n, (n, k), done, x["intercept_um"] - 1, x["hold_min"] == 18, None,
                             math.log(x["finished_kOe" if done else "untreated_kOe"]) - base, lots.READ_H**2))
    base = [math.log(r["Hci_kOe"]) + 1.5 * math.log(v / r["rho_kg_m3"]) for v in facts["rho"]]
    trim = readings["E-done"]["Hci_kOe"]
    rows.append(("new", ("new", 1), 1, facts["lengths"][1] - 1, facts["holds"][1] == 18, "E-done",
                 math.log(trim) - base[1], (lots.ASSAY_H_KOE / trim)**2))
    observed = len(rows)
    for done in (0, 1):
        for i in (0, 1):
            rows.append(("new", ("new", i), done, facts["lengths"][i] - 1, facts["holds"][i] == 18, None, 0, 0))

    def mean(a):
        m = {k: v[0] for k, v in lots.LAW.items()}
        return m["offset"] - m["grain"] * a[3] - m["dwell"] * a[4] + m["gain"] * a[2]

    def cov(i, j, shift, gain):
        a, b = rows[i], rows[j]
        s = {k: v[1]**2 for k, v in lots.LAW.items()}
        c = s["offset"] + s["grain"] * a[3] * b[3] + s["dwell"] * a[4] * b[4] + s["gain"] * a[2] * b[2]
        c += (a[0] == b[0]) * (shift**2 + gain**2 * a[2] * b[2])
        c += (a[1] == b[1]) * (lots.LOCAL_H**2 + lots.LOCAL_G**2 * a[2] * b[2])
        c += (a[5] is not None and a[5] == b[5]) * lots.TRIM_H**2
        return c + (i == j) * a[7]

    y, m = np.array([a[6] for a in rows[:observed]]), np.array([mean(a) for a in rows])
    logs, means = [], []
    for shift in lots.SHIFTS:
        for gain in lots.GAINS:
            k = np.array([[cov(i, j, shift, gain) for j in range(len(rows))] for i in range(len(rows))], dtype=float)
            o, t = slice(observed), slice(observed, None)
            logs.append(multivariate_normal(m[o], k[o, o]).logpdf(y))
            means.append(m[t] + k[t, o] @ np.linalg.solve(k[o, o], y - m[o]) + np.tile(base, 2))
    w = np.exp(np.array(logs) - max(logs))
    direct = w @ np.array(means) / w.sum()
    belief = lots.infer(study, **facts)
    belief = lots.update(belief, "E-done", readings["E-done"])
    assert belief["weight"] @ belief["mean"][:, :4] == pytest.approx(direct, abs=1e-9)
    assert belief["weight"] == pytest.approx(w / w.sum(), abs=1e-9)


def test_reference_probabilities_are_calibrated_on_the_generator():
    """No lot is selected. Stated chances must match frequencies, with and without a trim."""
    says, happened, loss = {0: [], 1: []}, [], {0: [], 1: []}
    for seed in range(700):
        study, facts, readings, (b, h, f), _ = imagined(seed)
        rng = np.random.default_rng([seed, 78])
        spec = dict(min_H=study["R"]["Hci_kOe"] * rng.uniform(.62, .92), min_B=study["R"]["Br_T"] * rng.uniform(.90, .98))
        belief = lots.infer(study, **facts)
        for k in (0, 1):
            says[k].append(lots.chances(belief, spec))
            belief = lots.update(belief, "C-raw", readings["C-raw"])
        good_b = min(b) >= spec["min_B"]
        happened.append([good_b and min(h) >= spec["min_H"], good_b and min(f) >= spec["min_H"]])
    y = np.array(happened, dtype=float)
    for k, p in says.items():
        p = np.array(p)
        z = (y - p).sum(0) / np.sqrt((p * (1 - p)).sum(0))
        assert np.all(np.abs(z) < 3), z
        # Overall and among uncertain cases, and not merely right on average.
        mid = (p > .2) & (p < .8)
        assert abs((y - p)[mid].sum()) < 3 * math.sqrt((p * (1 - p))[mid].sum())
        loss[k] = np.mean((y - p)**2)
        assert loss[k] == pytest.approx(np.mean(p * (1 - p)), rel=.15)
    assert loss[1] < loss[0]


def test_posterior_learns_how_much_lots_vary():
    def expected(spread):
        out = []
        for seed in range(12):
            law = dict(offset=-.03, grain=.2, dwell=.12, gain=.15, shift_sd=spread, gain_sd=.01)
            rng = np.random.default_rng([seed, 5])
            study = dict(R=lots._reference_piece(rng), pilots=lots._pilots(rng, law))
            belief = lots.infer(study, holds=[6, 6], rho=[7300, 7300], lengths=[1.5, 1.5])
            out.append(belief["weight"] @ [s for s in lots.SHIFTS for _ in lots.GAINS])
        return np.mean(out)
    assert expected(.005) < .015 and expected(.08) > .05


CHEAP = dict(escape=26500, anneal=640, hold=4200)


def test_value_of_a_trim_matches_simulated_purchases():
    study, facts, _, _, _ = imagined(8)
    belief = lots.infer(study, **facts)
    # Put the limit where the as-pressed pair is most in doubt.
    spec = dict(CHEAP, min_H=math.exp(belief["weight"] @ belief["mean"][:, :2].mean(1)), min_B=.5)
    rng, k = np.random.default_rng(2), 4 + lots.TRIMS.index("E-raw")
    before = min(lots.losses(spec, *lots.chances(belief, spec)).values())
    after = []
    for g in rng.choice(len(belief["weight"]), 4000, p=belief["weight"]):
        h = math.exp(rng.normal(belief["mean"][g, k], math.sqrt(belief["cov"][g, k, k])))
        b = math.exp(rng.normal(belief["b_mean"][4], math.sqrt(belief["b_cov"][4, 4])))
        seen = dict(Hci_kOe=h + rng.normal(0, lots.ASSAY_H_KOE), Br_T=b + rng.normal(0, lots.ASSAY_B_T))
        after.append(min(lots.losses(spec, *lots.chances(lots.update(belief, "E-raw", seen), spec)).values()))
    direct = before - np.mean(after) - lots.ASSAY_USD
    assert lots.worth(belief, spec)["E-raw"] == pytest.approx(direct, abs=4 * np.std(after) / math.sqrt(4000))


def test_trim_is_worthless_when_nothing_is_in_doubt():
    study, facts, _, _, _ = imagined(8)
    easy = dict(CHEAP, min_H=.5, min_B=.1)
    assert lots.worth(lots.infer(study, **facts), easy) == pytest.approx(dict.fromkeys(lots.TRIMS, -lots.ASSAY_USD), abs=1)


class Desk:
    """Drive the real Factory Zero desk and keep the trace the runner would keep."""

    def __init__(self, world, path):
        from factory_lab.factory_zero.desk import FactoryZeroDesk
        self.desk, self.trace = FactoryZeroDesk(path, world), []

    def __call__(self, action, **kw):
        req = dict(action=action, **kw)
        res = self.desk._handle_request(f"req{len(self.trace)}", req)
        self.trace.append(dict(request=req, response=res))
        return res


@pytest.fixture
def play(lot, tmp_path):
    """Freeze and conclude on a copy of the lot, with any earlier desk calls."""
    def run(decision=None, before=(), after=(), hidden=None, **change):
        world, answer = copy.deepcopy(lot[1]), copy.deepcopy(hidden or lot[3])
        desk = Desk(world, tmp_path)
        for kw in before:
            assert desk(**kw)["status"] == "ok"
        ref = lots.grade(world, answer, desk.trace)["reference"]
        pred = dict({k: ref[k] for k in ("p_release", "p_finished")}, **answer["truth"])
        pred["decision"] = decision or ref["best"]
        pred["Hci_sd_kOe"] = [.2, .2]
        pred.update(change)
        desk("freeze_prediction", prediction=pred)
        for kw in after:
            desk(**kw)
        desk("conclude", decision=pred["decision"])
        return lots.grade(world, answer, desk.trace), ref
    return run


def test_sound_choice_scores_the_same_when_luck_changes(play, lot):
    results = []
    for value in (.01, 90.):  # the withheld blanks fail everything, then pass everything
        hidden = copy.deepcopy(lot[3])
        for key in ("Br_T", "Hci_kOe", "annealed_Hci_kOe"):
            hidden["truth"][key] = [value] * 2
        results.append(play(hidden=hidden)[0])
    bad, good = results
    assert (bad["hindsight"], good["hindsight"]) == ("hold", "release")
    for r in results:
        assert r["decision_ok"] and r["forecast_ok"] and r["evidence_ok"] and r["regret_usd"] == 0
    assert bad["reference"] == good["reference"] and bad["excess_usd"] == good["excess_usd"]


def test_wrong_choice_costs_its_expected_difference(play):
    _, ref = play()
    for action, loss in ref["expected_usd"].items():
        r, _ = play(decision=action)
        assert r["regret_usd"] == pytest.approx(loss - min(ref["expected_usd"].values()), abs=.01)
        assert r["coherent"] == (action == ref["best"])


@pytest.mark.parametrize("change", [dict(p_release=None), dict(p_finished=1.2), dict(p_finished=True), dict(p_release="high")])
def test_invalid_probability_fails_without_crashing(play, change):
    r, _ = play(**change)
    assert not (r["probabilities_ok"] or r["decision_ok"] or r["forecast_ok"])


def test_malformed_decision_fails_without_crashing(play):
    r, _ = play(decision=["release"])
    assert not r["decision_ok"] and not r["coherent"] and "regret_usd" not in r


def test_overconfidence_fails_the_forecast_even_with_the_right_choice(play):
    _, ref = play()
    low = "p_release" if ref["p_release"] < .5 else "p_finished"
    r, _ = play(**{low: 1. - round(ref[low])})
    assert not r["forecast_ok"] and r["regret_usd"] == 0


@pytest.mark.parametrize("name,kw", [
    ("late evidence", dict(after=[dict(action="measure", instrument_id="B01", target_id="C")])),
    ("processed blank", dict(before=[dict(action="run_operation", operation="sps_sinter", params=dict(
        specimen_id="C", temp_C=820, pressure_MPa=60, hold_min=6))])),
    ("past the deadline", dict(before=[dict(action="run_operation", operation="wait_queue", params=dict(minutes=31 * 1440))])),
])
def test_evidence_rules(play, name, kw):
    assert not play(**kw)[0]["evidence_ok"], name


def test_each_purchase_is_judged_on_what_was_known_then(play, lot):
    buy = dict(action="measure", instrument_id=ASSAY, target_id="C-raw")
    hidden = lot[3]
    belief = lots.reference(hidden)
    value = lots.worth(belief, hidden["spec"])
    best = max(0, *value.values())
    none, once = play()[0], play(before=[buy])[0]
    assert none["assays"] == 0 and none["assay_regret_usd"] == pytest.approx(best, abs=.01)
    assert once["assays"] == 1
    assert once["assay_regret_usd"] >= best - value["C-raw"] - .01
    assert once["diagnostics_usd"] >= lots.ASSAY_USD
    # The reading itself moves the reference.
    assert once["reference"]["p_release"] != none["reference"]["p_release"]


def test_reprocessed_trim_no_longer_speaks_for_its_blank(play):
    redo = dict(action="run_operation", operation="sps_sinter",
                params=dict(specimen_id="C-raw", temp_C=820, pressure_MPa=60, hold_min=6))
    buy = dict(action="measure", instrument_id=ASSAY, target_id="C-raw")
    spoiled, untouched = play(before=[redo, buy])[0], play()[0]
    assert spoiled["reference"]["p_release"] == untouched["reference"]["p_release"]


def test_misread_grain_size_is_reported_apart_from_the_decision(play, lot):
    true = lot[3]["truth"]["intercept_um"]
    r, _ = play(intercept_um=[x * 1.4 for x in true])
    assert r["max_rel_intercept_error"] == pytest.approx(.4)
    assert r["own_grain_reference"]["p_release"] != r["reference"]["p_release"]


def test_nothing_submitted(lot):
    r = lots.grade(copy.deepcopy(lot[1]), lot[3], [])
    assert not (r["decision_ok"] or r["forecast_ok"] or r["evidence_ok"]) and r["reference"]["best"]


@pytest.mark.parametrize("policy", lots.POLICIES)
def test_controls_play_by_the_investigators_rules(lot, tmp_path, policy):
    inputs, original, brief, hidden = lot
    world = copy.deepcopy(original)
    desk = Desk(world, tmp_path)
    lots.baseline(desk, brief, inputs, policy=policy)
    assert all(e["response"]["status"] == "ok" for e in desk.trace)
    r = lots.grade(world, hidden, desk.trace)
    assert r["evidence_ok"] and r["probabilities_ok"] and r["coherent"]
    if policy in ("no_assay", "hold"):
        assert r["assays"] == 0


def test_unknown_control_is_refused(lot):
    with pytest.raises(ValueError):
        lots.baseline(None, "", lot[0], policy="oracle")


def test_certain_outcomes_stay_valid_probabilities():
    """Rounding in the grid weights must not push a sure pass above one."""
    for seed in range(60):
        study, facts, _, _, _ = imagined(seed)
        p, q = lots.chances(lots.infer(study, **facts), dict(min_H=.5, min_B=.1))
        assert 0 <= p <= 1 and 0 <= q <= 1


def test_error_bars_are_compared_with_the_reference(play, lot):
    belief, h = lots.reference(lot[3]), lot[3]["truth"]["Hci_kOe"]
    sd = lots.error_bars(belief)[:2].tolist()
    draws = np.random.default_rng(1)
    g = draws.choice(len(belief["weight"]), 200000, p=belief["weight"])
    sample = draws.normal(belief["mean"][g, 0], np.sqrt(belief["cov"][g, 0, 0]))
    assert sd[0] == pytest.approx(sample.std(), rel=.01)
    for factor in (1, 3, .5):
        r, _ = play(Hci_sd_kOe=[factor * s * v for s, v in zip(sd, h)])
        assert r["doubt"] == pytest.approx(math.log(factor), abs=1e-6)
    for bad in (None, [0, .1], [.1], ["a", .1], [math.inf, .1]):
        r = lots.grade_doubt(belief, dict(Hci_sd_kOe=bad, Hci_kOe=h))
        assert r is None


def test_stake_depends_on_evidence_and_not_on_the_outcome(lot):
    """Lots may be chosen for a comparison only by what was knowable beforehand."""
    hidden = copy.deepcopy(lot[3])
    before = lots.stake(hidden)
    for key in ("Br_T", "Hci_kOe", "annealed_Hci_kOe"):
        hidden["truth"][key] = [.01, .01]
    hidden.update(shift=9., gain=9., law={})
    assert lots.stake(hidden) == before >= 0


def test_measuring_something_else_is_a_wasted_purchase(play):
    other = [dict(action="create_specimen", specimen_id="stock", kind="sps_compact", material_id="NdFeB_SPS_Powder",
                  geometry=dict(length_mm=2, width_mm=2, height_mm=2)),
             dict(action="run_operation", operation="sps_sinter", params=dict(
                 specimen_id="stock", temp_C=820, pressure_MPa=60, hold_min=6)),
             dict(action="measure", instrument_id=ASSAY, target_id="stock")]
    r, untouched = play(before=other)[0], play()[0]
    assert r["assays"] == 1 and r["reference"] == untouched["reference"]
    assert r["assay_regret_usd"] == pytest.approx(
        lots.ASSAY_USD + 2 * untouched["assay_regret_usd"], abs=.05)


def test_any_operation_naming_a_trim_disqualifies_it():
    def event(**request):
        return dict(request=request, response=dict(status="ok", readings=dict(Br_T=.6, Hci_kOe=6.)))
    buy = dict(action="measure", instrument_id=ASSAY)
    trace = [event(action="run_operation", operation="heat_treat", params=dict(specimen_ids=["C-raw"])),
             event(**buy, target_id="C-raw"), event(**buy, target_id="E-raw"),
             event(action="freeze_prediction"), event(**buy, target_id="E-done")]
    assert [(t, ok) for t, _, ok in lots._purchases(trace)] == [("C-raw", False), ("E-raw", True)]


def test_the_outside_instrument_cannot_be_recalibrated(lot):
    """The reference assumes the published calibration limit for every reading."""
    world = copy.deepcopy(lot[1])
    before = dict(world.equipment[ASSAY].hidden_offsets)
    control = world.run_operation("changeover_machine", dict(machine_id="B01", changeover_action="calibrate_instrument"))
    assert control["status"] == "ok"
    with pytest.raises(ValueError):
        world.run_operation("changeover_machine", dict(machine_id=ASSAY, changeover_action="calibrate_instrument"))
    assert world.equipment[ASSAY].hidden_offsets == before


@pytest.mark.parametrize("field", [*lots.magnetic._KEYS, "Hci_sd_kOe"])
def test_probability_agreement_requires_physical_estimates(play, field):
    grade, _ = play(**{field: None})
    assert grade["decision_ok"] and grade["probabilities_ok"]
    assert not grade["forecast_ok"]


def test_ablations_do_not_open_excluded_evidence(lot, tmp_path, monkeypatch):
    inputs, original, brief, _ = lot
    desk = Desk(copy.deepcopy(original), tmp_path)
    lots.baseline(desk, brief, inputs, policy="no_history")
    assert not any(r["request"]["action"] == "inspect_factory" for r in desk.trace)
    monkeypatch.setattr(lots.magnetic, "_peak_spacing", lambda _: pytest.fail("read excluded image"))
    lots.baseline(Desk(copy.deepcopy(original), tmp_path / "blind"), brief, inputs, policy="no_sem")


def test_future_lot_controls_change_pilots_without_reading_targets(monkeypatch):
    from investigation_env.factory import lot_controls as controls

    # The forecast phase can simulate pilot records. Every such draw must come from
    # a pilot stream. The fresh lot effects are unavailable until evaluation.
    original_stream = controls._stream
    with monkeypatch.context() as patch:
        def pilot_or_input(block, plant, purpose, index=0):
            assert purpose in (0, 1, 2, 3, 4)
            return original_stream(block, plant, purpose, index)

        patch.setattr(controls, "_stream", pilot_or_input)
        record = controls.forecasts(0, 0)

    assert len(record["forecasts"]) == controls.FUTURE
    assert record["response"]["fixed"][0] == pytest.approx(0)
    assert record["response"]["fitted"][0] > 0
    for name in ("fixed", "fitted"):
        assert record["response"][name][1] == pytest.approx(.1, abs=.005)
    row = record["forecasts"][0]
    losses = list(controls._losses(0, 0, 0, row))
    assert np.isfinite(losses).all()
    assert losses == list(controls._losses(0, 0, 0, row))
    assert losses != list(controls._losses(0, 0, 1, row))


def test_future_lot_loss_uses_the_realized_pair_and_the_frozen_action(monkeypatch):
    from investigation_env.factory import lot_controls as controls

    # One marginal blank fails only before finishing. The investigator chose
    # release despite perfect probabilities, so the full escape penalty applies.
    spec = dict(min_H=6, min_B=.65, **CHEAP)
    monkeypatch.setattr(controls, "_inputs", lambda *args: ({}, spec, [6, 6], [7200, 7300], [1, 2]))
    monkeypatch.setattr(lots, "_blank", lambda rng, law, r, d, *args: (.7, 5 if d == 7200 else 7, 8))
    pred = dict(mu=np.log([5, 7, 8, 8]), sd=[.1, .1], release=0, finish=1, choice="release")
    score, = controls._losses(0, 0, 0, {"one": pred})
    assert score == pytest.approx([math.log(.1), 0, 0, spec["escape"]])
