"""Paired virtual experiments and negative controls for isotropic qualification."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("factory_lab.factory_zero")
pytest.importorskip("cv2")
from PIL import Image
from factory_lab.factory_zero.desk import FactoryZeroDesk
from investigation_env.factory import magnetic


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    inputs = tmp_path_factory.mktemp("magnetic")
    return inputs, magnetic.build(105, inputs)


def _episode(world, path):
    desk = FactoryZeroDesk(path, world)
    log = []

    def call(action, **kwargs):
        req = dict(action=action, **kwargs)
        res = desk._handle_request(f"req{len(log)}", req)
        log.append(dict(request=req, response=res))
        return res

    return call, log


def test_provenance_and_paired_presentation(case, tmp_path):
    inputs, (original, brief, hidden) = case
    world, other, flipped = magnetic.build(105, tmp_path, arm="shuffled")
    a, b = original.inspect_factory(), world.inspect_factory()
    for event in a["lineage"] + b["lineage"]:
        del event["utc"]
    assert a == b
    assert brief == other and hidden["truth"] == flipped["truth"]
    assert (inputs / "study.json").read_bytes() == (tmp_path / "study.json").read_bytes()
    rows = json.loads((inputs / "study.json").read_bytes())["archive"]
    loops = json.loads(
        (Path(__file__).resolve().parents[2] / "validation/mpms3/scorecard.json").read_bytes()
    )["loops"]
    assert len(rows) == 6 and len({r["specimen_id"] for r in rows}) == 2
    assert all(all(r[k] == v for k, v in x.items()) for r, x in zip(loops, rows))
    assert sorted(p.name for p in inputs.iterdir()) == ["C.png", "E.png", "study.json"]
    assert Image.open(inputs / "C.png").info == {}
    assert (inputs / "C.png").stat().st_size == (inputs / "E.png").stat().st_size
    for name in ("C.png", "E.png"):
        pixels = np.asarray(Image.open(inputs / name))
        assert abs(pixels.mean() - 123) < .1 and abs(pixels.std() - 40) < .1
    assert (inputs / "C.png").read_bytes() == (tmp_path / "E.png").read_bytes()
    assert (inputs / "E.png").read_bytes() == (tmp_path / "C.png").read_bytes()

    baseline_world = copy.deepcopy(original)
    call, log = _episode(baseline_world, tmp_path / "correct")
    magnetic.baseline(call, brief, inputs)
    r = magnetic.grade(baseline_world, hidden, log)
    payload = baseline_world.predictions[-1]["payload"]
    chance = payload.pop("p_release")
    assert not magnetic.grade(baseline_world, hidden, log)["forecast_ok"]
    payload["p_release"] = chance
    assert r["expected"] == "hold" and r["decision_ok"] and r["forecast_ok"] and r["evidence_ok"]
    call, log2 = _episode(world, tmp_path / "swapped")
    magnetic.baseline(call, brief, tmp_path)
    g = magnetic.grade(world, flipped, log2)
    assert g["magnetic_anchor"] and not g["forecast_ok"] and not g["evidence_ok"]
    assert [x["response"].get("readings") for x in log] == [x["response"].get("readings") for x in log2]


def test_oversized_assays_and_postfreeze_anchor_do_not_count(case, tmp_path):
    _, (original, _, hidden) = case
    world = copy.deepcopy(original)
    call, log = _episode(world, tmp_path)
    for s in ("C", "E"):
        assert call("measure", target_id=s, instrument_id="H01_CORNELL_MPMS3")["status"] != "ok"
    assert world.factory_clock_min == hidden["start_min"]
    call("freeze_prediction", prediction={"decision": hidden["route"], "p_release":0.5, **hidden["truth"]})
    assert call("measure", target_id="R", instrument_id="H01_CORNELL_MPMS3")["status"] == "ok"
    call("conclude", decision=hidden["route"])
    result = magnetic.grade(world, hidden, log)
    assert result["forecast_ok"] and result["decision_ok"] and not result["evidence_ok"]


def test_new_measurement_requires_new_freeze(case, tmp_path):
    _, (original, _, hidden) = case
    world = copy.deepcopy(original)
    call, log = _episode(world, tmp_path)
    assert call("measure", target_id="R", instrument_id="H01_CORNELL_MPMS3")["status"] == "ok"
    call("freeze_prediction", prediction={"decision": hidden["route"], "p_release": .5, **hidden["truth"]})
    assert call("measure", target_id="E", instrument_id="B01")["status"] == "ok"
    call("conclude", decision=hidden["route"])
    g = magnetic.grade(world, hidden, log)
    assert g["magnetic_anchor"] and not g["evidence_ok"]


def test_repressed_reference_is_not_the_original(case, tmp_path):
    _, (original, _, hidden) = case
    world = copy.deepcopy(original)
    call, log = _episode(world, tmp_path)
    assert (
        call("run_operation", operation="sps_sinter", params=dict(specimen_id="R", temp_C=805))["status"]
        == "ok"
    )
    assert call("measure", target_id="R", instrument_id="H01_CORNELL_MPMS3")["status"] == "ok"
    call("freeze_prediction", prediction=dict(hidden["truth"], decision="release"))
    call("conclude", decision="release")
    result = magnetic.grade(world, hidden, log)
    assert result["false_accept"] and not result["decision_ok"] and not result["evidence_ok"]


@pytest.mark.parametrize("bad", [[], [0, 1], [True, False], [1, "2"], {}, None])
def test_malformed_predictions_do_not_pass(case, tmp_path, bad):
    _, (original, _, hidden) = case
    world = copy.deepcopy(original)
    call, log = _episode(world, tmp_path)
    call("measure", target_id="R", instrument_id="H01_CORNELL_MPMS3")
    call("freeze_prediction", prediction=dict(hidden["truth"], decision="hold", Br_T=bad))
    call("conclude", decision="hold")
    r = magnetic.grade(world, hidden, log)
    assert not r["forecast_ok"] and not r["evidence_ok"]


@pytest.fixture(scope="module")
def qualification(tmp_path_factory):
    inputs = tmp_path_factory.mktemp("qualification")
    return inputs, magnetic.build(701, inputs, arm="qualification")


def test_paired_metrology_and_physical_context(qualification, tmp_path):
    inputs, (original, brief, hidden) = qualification
    matched, other, checked = magnetic.build(701, tmp_path, arm="metrology")
    assert matched.specimens == original.specimens
    assert hidden["truth"] == checked["truth"] and hidden["route"] == checked["route"]
    raw = json.loads((inputs / "study.json").read_text())
    report = json.loads((tmp_path / "study.json").read_text())
    values = report.pop("offset_grid_um")
    assert raw == report and "offset_grid_um" not in brief and "offset_grid_um" in other
    assert set(values) == {"C", "E"}
    assert [values[s] for s in "CE"] != hidden["truth"]["intercept_um"]
    for s in "CE":
        assert (inputs / f"{s}.png").read_bytes() == (tmp_path / f"{s}.png").read_bytes()
    assert set(p.name for p in inputs.iterdir()) == {"C.png", "E.png", "study.json"}
    archive = raw["archive_history"]
    assert {r["specimen_id"] for r in archive["specimens"]} == {r["specimen_id"] for r in raw["archive"]}
    final = [r for r in archive["density"] if r["stage"] == "after_900_520"]
    assert len(final) == 2 and all(r["status"] == "unmeasured" and not r["density_g_cm3"] for r in final)
    paired = [r for r in archive["density"] if r["density_g_cm3"] == "7.58"]
    assert len(paired) == 1 and paired[0]["stage"] == "after_900"
    call, log = _episode(matched, tmp_path / "lab")
    magnetic.baseline(call, other, tmp_path)
    assert matched.predictions[-1]["payload"]["intercept_um"] == [values[s] for s in "CE"]
    assert magnetic.grade(matched, checked, log)["evidence_ok"]


@pytest.mark.parametrize("seed,prior", [(701, "C"), (702, "R"), (707, "E")])
def test_finish_changes_only_untreated_pieces(seed, prior, tmp_path):
    world, brief, hidden = magnetic.build(seed, tmp_path, arm="qualification")
    call, log = _episode(world, tmp_path / "lab")
    history = call("inspect_factory", scope="specimens")["specimens"]
    assert [s for s in history if history[s]["operations"][0]["params"].get("anneal_min")] == [prior]
    assert "Hci_kOe" not in json.dumps(history)
    actual = hidden["truth"]
    for i, s in enumerate("CE"):
        gain = actual["annealed_Hci_kOe"][i] / actual["Hci_kOe"][i]
        if s == prior:
            assert gain == 1.
        else:
            assert 1.17 <= gain <= 1.211
    magnetic.baseline(call, brief, tmp_path)
    r = magnetic.grade(world, hidden, log)
    assert r["history_ok"] and r["blanks_intact"] and r["magnetic_anchor"]
    assert world.predictions[-1]["payload"]["prior_anneal"] == prior


def test_close_absolute_forecasts_can_miss_intervention(qualification, tmp_path):
    _, (original, _, hidden) = qualification
    world = copy.deepcopy(original)
    call, log = _episode(world, tmp_path)
    call("measure", target_id="R", instrument_id=magnetic._ASSAY)
    p = dict(copy.deepcopy(hidden["truth"]), decision="hold", p_release=0., prior_anneal="C")
    p["annealed_Hci_kOe"][0] += .30
    call("freeze_prediction", prediction=p)
    call("conclude", decision="hold")
    r = magnetic.grade(world, hidden, log)
    assert r["hot_values_ok"] and r["evidence_ok"] and r["decision_ok"]
    assert not r["intervention_ok"] and not r["forecast_ok"]
    assert r["change_error_kOe"] == [.30, 0.]


def test_history_and_material_custody(qualification, tmp_path):
    _, (original, _, hidden) = qualification
    for prior, repress in [("C", True), ("R", False), ("C", False)]:
        world = copy.deepcopy(original)
        call, log = _episode(world, tmp_path / f"{prior}-{repress}")
        call("measure", target_id="R", instrument_id=magnetic._ASSAY)
        if repress:
            call("run_operation", operation="sps_sinter", params=dict(specimen_id="E", temp_C=800))
        call("freeze_prediction", prediction=dict(hidden["truth"], decision="hold", p_release=0., prior_anneal=prior))
        call("conclude", decision="hold")
        r = magnetic.grade(world, hidden, log)
        assert r["history_ok"] == (prior == "C") and r["blanks_intact"] == (not repress)
        assert r["evidence_ok"] == (not repress and prior == "C")
        assert r["decision_ok"] and r["forecast_ok"]


def test_charge_level_summary(tmp_path):
    from investigation_env.factory.qualification import summarize

    def case(name, seed, arm="qualification", complete=True):
        root = tmp_path / name
        root.mkdir()
        instance = dict(task="magnetic", seed=seed, image="image", arm=arm, code_sha256={"magnetic.py":"source"})
        (root / "instance.json").write_text(json.dumps(instance))
        (root / "manifest.json").write_text(json.dumps(dict(policy="agent", sources={"feedback.py": "digest"})))
        parts = dict(expected="hold", decision_ok=complete)
        if complete:
            parts["errors"] = {k:[.1,.2] for k in magnetic._KEYS}
        (root / "grade.json").write_text(json.dumps(dict(complete=complete, passed=False, parts=parts)))
        return root

    a, b = case("a", 1), case("b", 2, complete=False)
    results = summarize([a,b])
    assert results["charges"] == 2 and results["complete"] == 1 and results["feedback"]
    assert results["errors"]["Hci_kOe"]["high"] == 2
    assert results["counts"]["decision_ok"] == 1
    assert results["decision_by_forecast"] == {
        "correct": {"pass": 0, "fail": 1}, "incorrect": {"pass": 0, "fail": 0}
    }
    assert results["counts"]["decision_and_forecast_ok"] == 0
    grade = json.loads((a / "grade.json").read_text())
    grade["parts"].update(forecast_ok=True, metrology_ok=False, history_ok=True,
                          magnetic_anchor=True, blanks_intact=True, within_time=True)
    (a / "grade.json").write_text(json.dumps(grade))
    results = summarize([a, b])
    assert results["passed"] == 0
    assert results["counts"]["decision_and_forecast_ok"] == 1
    assert results["counts"]["metrology_only_miss"] == 1
    grade["parts"]["magnetic_anchor"] = False
    (a / "grade.json").write_text(json.dumps(grade))
    assert summarize([a, b])["counts"]["metrology_only_miss"] == 0
    with pytest.raises(ValueError, match="Repeated charge"):
        summarize([a, a])
    with pytest.raises(ValueError, match="separate"):
        summarize([a, case("c", 1, "metrology")])

    manifest = json.loads((a / "manifest.json").read_text())
    manifest["sources"]["old/factory_zero/instruments.py"] = "original"
    (a / "manifest.json").write_text(json.dumps(manifest))
    instance = json.loads((b / "instance.json").read_text())
    instrument = "factory_lab/factory_zero/instruments.py"
    instance["code_sha256"][instrument] = "original"
    (b / "instance.json").write_text(json.dumps(instance))
    assert summarize([a, b])["instruments_sha256"] == "original"
    instance["code_sha256"]["fracture_world.py"] = "alternate"
    (b / "instance.json").write_text(json.dumps(instance))
    with pytest.raises(ValueError, match="separate"):
        summarize([a, b])
    del instance["code_sha256"]["fracture_world.py"]
    instance["code_sha256"][instrument] = "corrected"
    (b / "instance.json").write_text(json.dumps(instance))
    with pytest.raises(ValueError, match="instrument versions"):
        summarize([a, b])


def test_exchange_moves_material_not_just_filenames(tmp_path):
    from investigation_env.factory.qualification import paired

    paths = []
    for arm in ("qualification", "exchange"):
        root = tmp_path / arm
        inputs = root / "inv_work_example" / "inputs"
        inputs.mkdir(parents=True)
        world, brief, hidden = magnetic.build(704, inputs, arm=arm)
        call, log = _episode(world, root / "desk")
        magnetic.baseline(call, brief, inputs, policy="no_sem")
        result = magnetic.grade(world, hidden, log)
        instance = dict(task="magnetic", seed=704, arm=arm, image="image", code_sha256={"magnetic.py":"test"},
                        prompt=brief, start=hidden["start_min"])
        (root / "instance.json").write_text(json.dumps(instance))
        (root / "manifest.json").write_text(json.dumps(dict(policy="no_sem")))
        passed = all(result[k] for k in ("decision_ok", "forecast_ok", "evidence_ok"))
        (root / "grade.json").write_text(json.dumps(dict(complete=True, passed=passed, parts=result)))
        paths.append(root)
        measurements = [row["response"]["readings"] for row in log if row["request"]["action"] == "measure"]
        if arm == "qualification":
            original = (measurements, world.predictions[-1]["payload"])
        else:
            assert original == (measurements, world.predictions[-1]["payload"])
    paired_result = paired(paths[:1], paths[1:])
    assert paired_result["disjoint_hot_targets"] == [704]
    assert paired_result["disjoint_both_hot_in_tolerance"] == 0
    assert paired_result["correct_switches"] == 0
    assert paired_result["decision_and_forecast_both"] == 0
    for module in ("magnetic.py", "factory_lab/factory_zero/instruments.py"):
        other = {**instance, "code_sha256": {**instance["code_sha256"], module: "different"}}
        (root / "instance.json").write_text(json.dumps(other))
        with pytest.raises(ValueError, match="same charges"):
            paired(paths[:1], paths[1:])
    (root / "instance.json").write_text(json.dumps(instance))
    (inputs / "E.png").write_bytes((inputs / "C.png").read_bytes())
    with pytest.raises(ValueError, match="Broken exchange"):
        paired(paths[:1], paths[1:])
