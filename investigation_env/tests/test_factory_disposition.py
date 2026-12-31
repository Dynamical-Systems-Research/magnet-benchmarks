"""Scientific and decision controls for the scarce offcut experiment."""

import copy
import json

import numpy as np
import pytest

pytest.importorskip("factory_lab.factory_zero")
pytest.importorskip("cv2")
from factory_lab.factory_zero.desk import FactoryZeroDesk
from investigation_env.factory import disposition as study


@pytest.fixture(scope="module")
def charge(tmp_path_factory):
    inputs = tmp_path_factory.mktemp("charge")
    world, brief, hidden = study.build(6712341, inputs)
    return inputs, world, hidden


def test_no_lookup_or_answer_in_public_evidence(charge):
    inputs, world, _ = charge
    data = json.loads((inputs / "study.json").read_text())
    assert len(data["archive"]) == 6
    assert not {"synthetic_pilot", "morphology_factor", "prior_anneal", "truth", "route"} & data.keys()
    assert set(data["standards_um"]) == {"fine", "coarse"}
    public = json.dumps(world.inspect_factory())
    assert '"trims":' not in public and '"immersion":' not in public
    assert all(json.dumps(loop) not in public for pair in world.trims.values() for loop in pair.values())
    for lot in data["synthetic_calibration"]:
        pairs = lot["pairs_at_duty"]
        # Crossed support at both dwell times, so grain and hold effects are distinguishable.
        for dwell in (6, 18):
            d = [p["intercept_um"] for p in pairs if p["hold_min"] == dwell]
            assert min(d) < 1.25 and max(d) > 1.75
    fit = study._fit(data)
    assert np.isfinite(fit).all() and fit.shape == (4, 3)


def test_one_trim_and_size_dependent_immersion(charge):
    _, original, _ = charge
    world, twin = copy.deepcopy(original), copy.deepcopy(original)
    cfg = dict(offcut=True, condition="finished")
    assay = dict(instrument_id=study.magnetic._ASSAY, target_id="E")
    for bad in ({}, dict(cfg, condition="both"), dict(cfg, offcut=1), dict(cfg, repeat=2)):
        assert world.measure(**assay, config=bad)["status"] == "unsupported"
    assert not world.trim_used
    for target in "RCE":
        r = world.measure(instrument_id="B01", target_id=target, config={"archimedes_mode": True})["readings"]
        rho = r["water_kg_m3"] * r["mass_g"] / (r["mass_g"] - r["immersed_g"])
        assert r["bulk_density_kg_m3"] == round(rho, 2)
        assert (r["mass_g"] - r["immersed_g"] < .01) == (target == "R")
    before = world.factory_clock_min
    res = world.measure(**assay, config=cfg)
    assert res["readings"] == twin.measure(**assay, config=cfg)["readings"]
    assert res["costs"]["total_usd"] == 515
    assert world.measure(instrument_id=study.magnetic._ASSAY, target_id="C", config=cfg)["status"] == "unsupported"
    assert world.factory_clock_min == before + 14 * 1440
    assert len(world.specimens["E"].history) == 1
    assert not original.trim_used


def test_change_in_cost_alone_changes_action():
    cheap = dict(escape=26500, anneal=640, hold=4200)
    dear = dict(escape=9400, anneal=1700, hold=2900)
    def action(spec, p, q):
        loss = study.losses(spec, p, q)
        return min(loss, key=loss.get)
    assert action(cheap, .85, .97) == "anneal"
    assert action(dear, .85, .97) == "release"
    assert action(cheap, .1, .7) == "hold"


@pytest.mark.parametrize("case", ["clean", "incoherent", "inverted", "late", "effect", "sem", "hold"])
def test_forecast_economics_and_history_are_separable(charge, tmp_path, case):
    _, original, hidden = charge
    world = copy.deepcopy(original)
    desk = FactoryZeroDesk(tmp_path, world)
    trace = []

    def call(action, **kw):
        req = dict(action=action, **kw)
        res = desk._handle_request(f"req{len(trace)}", req)
        assert res["status"] == "ok"
        trace.append(dict(request=req, response=res))

    pred = dict(copy.deepcopy(hidden["truth"]), prior_anneal=hidden["prior_anneal"],
                decision="anneal", p_release=0., p_finished=1.)
    if case == "incoherent":
        pred["p_release"] = 1.
    elif case == "inverted":
        pred.update(p_release=.8, p_finished=.6)
    elif case == "effect":
        pred["annealed_Hci_kOe"][0] += .21
    elif case == "sem":
        pred["intercept_um"][1] *= 2.
    elif case == "hold":
        pred.update(decision="hold", p_finished=.1)
    call("freeze_prediction", prediction=pred)
    if case == "late":
        call("measure", instrument_id="B01", target_id="C")
    call("conclude", decision=pred["decision"])
    r = study.grade(world, hidden, trace)
    assert r["decision_ok"] == (case not in ("incoherent", "inverted", "hold"))
    assert r["forecast_ok"] == (case not in ("effect", "inverted"))
    assert r["evidence_ok"] == (case not in ("late", "inverted"))
    assert r["metrology_ok"] == (case != "sem")
    if case == "hold":
        assert r["coherent"] and r["excess_hold"] and r["regret_usd"] == 3560
    if case == "clean":
        assert r["regret_usd"] == r["brier"] == r["finished_brier"] == 0


def test_scorecard_separates_charges_with_missing_decisions(tmp_path):
    from investigation_env.factory.qualification import summarize

    runs = []
    for seed in (0, 1):
        root = tmp_path / str(seed)
        root.mkdir()
        runs.append(root)
        instance = dict(task="disposition", seed=seed, image="image", arm="full",
                        code_sha256={"magnetic.py": "a", "disposition.py": "b"})
        (root / "instance.json").write_text(json.dumps(instance))
        (root / "manifest.json").write_text(json.dumps(dict(policy="conventional")))
        grade = dict(complete=bool(seed), passed=False, parts=dict(expected="hold", loss_usd=50))
        (root / "grade.json").write_text(json.dumps(grade))
    summary = summarize(runs)
    assert summary["charges"] == 2 and summary["complete"] == 1
    assert summary["loss_usd"] == {"charges": 1, "mean": 50}
    assert summary["finished_brier"] == {"charges": 0, "mean": None}
