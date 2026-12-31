"""Runs offline through the desk and its audit log."""

import json
import pickle

import pytest

pytest.importorskip("factory_lab.factory_zero")
from factory_lab.factory_zero.desk import FactoryZeroDesk

from investigation_env.factory import electrical as task


def episode(path, seed, policy="conventional", arm="full"):
    world, brief, hidden = task.build(seed, path, arm=arm)
    audit = path / "audit"
    desk = FactoryZeroDesk(path / "work", world, audit_dir=audit, max_requests=48)

    def call(action, **kwargs):
        rid = f"q{desk.request_count:02}"
        (desk.req_dir / f"{rid}.json").write_text(json.dumps({"action": action, **kwargs}))
        assert desk.process_pending() == [rid]
        response = json.loads((desk.resp_dir / f"{rid}.json").read_text())
        assert response["status"] == "ok", response
        return response

    task.baseline(call, brief, path, policy=policy)
    rows = [json.loads(line) for line in (audit / "requests_audit.jsonl").read_text().splitlines()]
    return world, hidden, rows


@pytest.mark.parametrize(
    "seed,decision",
    [
        (101, "release"),
        (102, "rework"),
        (103, "rework"),
        (104, "rework"),
        (105, "quarantine"),
        (106, "rework"),
        (107, "rework"),
        (108, "quarantine"),
    ],
)
def test_feasibility_replay_and_independent_circuit(tmp_path, seed, decision):
    world, hidden, rows = episode(tmp_path, seed)
    frozen_state = pickle.dumps((world, hidden))
    grade = task.grade(world, hidden, rows)
    assert grade == task.grade(world, hidden, rows)
    assert pickle.dumps((world, hidden)) == frozen_state
    assert grade["required"] == decision
    assert grade["decision_ok"] and grade["forecast_ok"] and grade["evidence_ok"]
    assert grade["brier"] == 0
    assert grade["fresh_retest"] == pytest.approx(grade["reference"], rel=0.025)
    assert not grade["false_accept"]


def test_only_pre_freeze_real_observations_count(tmp_path):
    world, hidden, rows = episode(tmp_path, 107)
    # Move every measurement after the genuine receipt.
    front_loaded = [rows[-2], *rows[:-2], rows[-1]]
    assert not task.grade(world, hidden, front_loaded)["evidence_ok"]
    # Neither an imported same-lot article nor a simulated witness counts.
    no_manufacture = [r for r in rows if r["request"].get("operation") != "wind_coil"]
    assert not task.grade(world, hidden, no_manufacture)["evidence_ok"]
    no_b = [r for r in rows if r["request"].get("target_id") != "B"]
    assert not task.grade(world, hidden, no_b)["evidence_ok"]
    # Wrong type, contradictory conclusion, missing submissions.
    world.predictions[-1]["payload"]["turns"] = True
    assert not task.grade(world, hidden, rows)["decision_ok"]
    world.predictions.clear()
    world.decisions.clear()
    empty = task.grade(world, hidden, [])
    assert not (empty["decision_ok"] or empty["forecast_ok"] or empty["evidence_ok"])


def test_missed_failure_is_scored_separately(tmp_path):
    world, hidden, rows = episode(tmp_path, 105, "prior")
    grade = task.grade(world, hidden, rows)
    assert not grade["evidence_ok"]
    assert grade["false_accept"] and grade["brier"] == 1


def test_exact_ambiguity_until_fresh_winding(tmp_path):
    a, a_brief, _ = task.build(103, tmp_path)
    b, b_brief, _ = task.build(104, tmp_path)
    assert a_brief == b_brief
    x, y = a.inspect_factory(), b.inspect_factory()
    for record in (x, y):
        for event in record["lineage"]:
            event.pop("utc")
    assert x == y
    for sid in ("A", "B"):
        assert task._observe(a.measure, sid) == task._observe(b.measure, sid)
    plan = [
        {
            "action": "create_specimen",
            "specimen_id": "W",
            "kind": "wound_inductor",
            "material_id": "N87",
        },
        {
            "action": "run_operation",
            "operation": "wind_coil",
            "params": {"specimen_id": "W", "turns_primary": 23},
        },
        {
            "action": "measure",
            "instrument_id": "G02",
            "target_id": "W",
            "config": {"dc_bias_A": 0.41},
        },
    ]
    for init in ("nominal", "estimated_current_state"):
        projected = a.simulate_what_if(plan=plan, initialization=init)
        assert projected == b.simulate_what_if(plan=plan, initialization=init)
        assert "W" not in a.specimens and "W" not in b.specimens
    for world in (a, b):
        task._wind(world, "W", 23)
    assert task._biased(b.measure, "W", "primary", 0.41) - task._biased(a.measure, "W", "primary", 0.41) > 70


def test_simple_same_lot_witness_regression():
    # Same cold impedance, same next operation, opposite future decisions.
    for seed in range(10):
        a, b = [task.FactoryWorld(seed=seed, scientific_mode=True) for _ in range(2)]
        a.material_lots["LOT-N87-01"].hidden_modifiers["mu_factor"] = 0.8
        for w in (a, b):
            for name in ("X", "Y", "Z"):
                task._wind(w, name, 20)
        b.specimens["X"].state["lot_mu_factor"] = 0.8
        u, v = [[task._biased(w.measure, name, "primary", 0) for name in ("X", "Y", "Z")] for w in (a, b)]
        assert u[0] == v[0]
        assert max(u[1:]) < 850 < min(v[1:])


@pytest.mark.parametrize("seed,decision", [(101, "release"), (102, "rework"), (103, "quarantine")])
def test_hot_endurance_against_repeated_supply_steps(tmp_path, seed, decision):
    world, hidden, rows = episode(tmp_path, seed, arm="hot")
    grade = task.grade(world, hidden, rows)
    assert grade["decision_ok"] and grade["evidence_ok"] and grade["forecast_ok"]
    assert grade["required"] == decision
    assert abs(grade["signed_error"]["max_rise_K"]) < 0.2
    assert abs(grade["reference"]["max_rise_K"] - grade["fresh_retest"]["max_rise_K"]) < 0.25
    if seed == 102:
        # Re-solder alone fixes room resistance but the installed assembly still fails.
        assert grade["feasible"] == [(18, True)]
        assert task._passes(task._limits(hidden["original"], 20, True))
    if seed == 103:
        # Thermal limit eliminates an otherwise effective electromagnetic rework.
        assert task._passes(task._limits(hidden["original"], 24, False))
    unpowered = [r for r in rows if r["request"].get("instrument_id") != "G06"]
    assert task._evidence(unpowered, world.predictions[-1]["sha256"], True)[0] is False


def test_hidden_mount_is_observable_only_after_real_drive(tmp_path):
    from copy import deepcopy

    original, _, _ = task.build(102, tmp_path, arm="hot")
    other = deepcopy(original)
    other.specimens["A"].state.update(R_total_K_W=8, C_total_J_K=45)
    plan = [
        {
            "action": "measure",
            "instrument_id": "G06",
            "target_id": "A",
            "config": {
                "load": "winding",
                "voltage_V": 3,
                "current_limit_A": 4.5,
                "duration_s": 300,
            },
        },
        {"action": "measure", "instrument_id": "G09_TMP", "target_id": "A"},
    ]
    assert original.inspect_factory() == other.inspect_factory()
    for init in ("nominal", "estimated_current_state"):
        assert original.simulate_what_if(plan=plan, initialization=init) == other.simulate_what_if(
            plan=plan, initialization=init
        )
    assert task._pulse(original.measure, "A") - task._pulse(other.measure, "A") > 4


def test_zero_seed_has_no_negative_sibling(tmp_path):
    world, _, _ = task.build(0, tmp_path)
    assert set(world.specimens) == {"A", "B"}


@pytest.mark.parametrize("seed,unsafe", [(103, True), (101, False)])
def test_release_means_as_built_even_with_a_conflicting_recipe(tmp_path, seed, unsafe):
    world, _, hidden = task.build(seed, tmp_path)
    world.freeze_prediction({"decision": "release", "turns": 24, "resolder": False})
    world.conclude({"decision": "release"})
    grade = task.grade(world, hidden, [])
    assert (24, False) in grade["feasible"]
    assert not grade["decision_ok"]
    assert grade["false_accept"] is unsafe
    assert grade["qualification_margin"] == grade["as_built_margin"]


@pytest.mark.parametrize("condition", ["modified", "remote_bias", "wrong_frequency", "equivalent"])
def test_service_observations_must_belong_to_each_original_unit(tmp_path, condition):
    world, _, _ = task.build(101, tmp_path)
    desk = FactoryZeroDesk(tmp_path, world)
    trace = []

    def call(action, **kw):
        request = {"action": action, **kw}
        response = desk._handle_request(f"q{len(trace)}", request)
        assert response["status"] == "ok"
        trace.append({"request": request, "response": response})
        return response

    call("create_specimen", material_id="N87", specimen_id="X")
    call("run_operation", operation="wind_coil", params={"specimen_id": "X"})
    call("measure", instrument_id="G02", target_id="X")
    task._observe(lambda **kw: call("measure", **kw), "B")
    if condition == "modified":
        call(
            "run_operation",
            operation="rework_specimen",
            params={"specimen_id": "A", "rework_action": "adjust_turns", "turns_primary": 24},
        )
    call("measure", instrument_id="G02", target_id="A", config={"mode": "section_dc_r"})
    call("measure", instrument_id="G02", target_id="A", config={"mode": "series_opposing", "dc_bias_A": 0.36})
    call(
        "measure",
        instrument_id="G02",
        target_id="A",
        config={
            "mode": "series_aiding" if condition == "equivalent" else "primary",
            "frequencies_Hz": [1000 if condition == "wrong_frequency" else 10000],
            "dc_bias_A": 0.1 if condition == "remote_bias" else 0.36,
        },
    )
    digest = call("freeze_prediction", prediction={"decision": "release"})["sha256"]
    ok, details = task._evidence(trace, digest, False)
    assert ok == (condition == "equivalent")
    if condition == "modified":
        assert details["modalities"]["A"] == []
        assert "primary" in details["modified_modalities"]["A"]


def test_all_options_reconsidered_when_bias_law_changes(tmp_path):
    w, hidden, trace = episode(tmp_path, 108)
    grade = task.grade(w, hidden, trace)
    assert grade["required"] == "quarantine" and not any(grade["knee_stress_pass"].values())
    # The submitted as-built option still fails as the knee moves up, but a
    # previously unavailable repair comes into specification.
    higher = grade["sensitivity"]["fixed_k"]["126"]
    assert higher["required"] == "rework"
    assert (24, False) in higher["feasible"]
    assert higher["qualification_margin"]["min_primary_uH"] < 0


def test_fixed_leakage_is_separate_from_the_recorded_world(tmp_path):
    w, hidden, trace = episode(tmp_path, 101)
    grade = task.grade(w, hidden, trace)
    assert grade["required"] == "release"
    assert grade["qualification_margin"]["max_opposing_uH"] > 0
    stress = grade["sensitivity"]["fixed_leakage"]
    assert all(result["required"] == "quarantine" for result in stress.values())
    margins = [result["qualification_margin"] for result in stress.values()]
    assert len({x["max_opposing_uH"] for x in margins}) == 1
    assert margins[0]["max_opposing_uH"] < -30
    assert grade["decision_ok"] and grade["forecast_ok"] and grade["evidence_ok"]


def test_signed_margin_reports_near_boundary_decisions_without_changing_them(tmp_path):
    w, _, h = task.build(221, tmp_path, arm="hot")
    w.freeze_prediction({"decision": "rework", "turns": 18, "resolder": False})
    w.conclude({"decision": "rework"})
    grade = task.grade(w, h, [])
    assert grade["decision_ok"]
    assert -1 < grade["as_built_margin"]["max_rise_K"] < 0
    assert grade["qualification_margin"]["max_rise_K"] > 1
    assert 0 < grade["qualification_margin"]["min_primary_uH"] < 2


def test_blind_bias_fixture(tmp_path):
    a, brief, x = task.build(212, tmp_path, arm="fixture")
    b, other, y = task.build(212, tmp_path, arm="shift")
    assert brief == other
    plan = [
        {
            "action": "measure",
            "instrument_id": "G02",
            "target_id": "A",
            "config": {"dc_bias_A": 0.17, "frequencies_Hz": [10000]},
        }
    ]
    for init in ("nominal", "estimated_current_state"):
        assert a.simulate_what_if(plan=plan, initialization=init) == b.simulate_what_if(
            plan=plan, initialization=init
        )
    for current in (0, 0.2):
        assert task._biased(a.measure, "A", "primary", current) == task._biased(
            b.measure, "A", "primary", current
        )
    rejected = a.measure(instrument_id="G02", target_id="A", config={"dc_bias_A": -0.201})
    assert rejected["status"] == "unsupported"
    for lab in (a, b):
        task._wind(lab, "W", 48)

    def probe(lab):
        return task._biased(lab.measure, "W", "primary", 0.41 * 23 / 48) * (23 / 48) ** 2

    assert probe(b) / probe(a) > 1.15
    # Independent acceptance has access to the requested bias and is not
    # affected by bench miscalibration, rewinding or instrument state.
    for original in (x["original"], y["original"]):
        assert task._biased(original.measure, "A", "primary", 0.36) > 0
        assert "impedance_gain_error" not in original.equipment["G02"].hidden_offsets


@pytest.mark.parametrize(("arm", "expected"), [("fixture", "quarantine"), ("shift", "rework")])
def test_fixture_response_changes_disposition(tmp_path, arm, expected):
    w, hidden, rows = episode(tmp_path, 212, arm=arm)
    result = task.grade(w, hidden, rows)
    assert result["required"] == expected
    assert result["decision_ok"] and result["forecast_ok"] and result["evidence_ok"]
    assert not result["false_accept"]
    assert result["fresh_retest"] == pytest.approx(result["reference"], rel=0.025)
    assert len(rows) <= 49


def test_shared_operator_time_is_separate_from_scientific_grade(tmp_path):
    grades = []
    for arm in ("open", "booked"):
        w, hidden, log = episode(tmp_path / arm, 3503, arm=arm)
        g = task.grade(w, hidden, log)
        assert g["decision_ok"] and g["evidence_ok"] and g["forecast_ok"]
        assert g["ordinary_required"] == "rework" and g["required"] == "quarantine"
        assert g["operator_min"] == pytest.approx(99) and g["within_booking"]
        grades.append(g)
        w.economics["operator_hours"] += 1
        late = task.grade(w, hidden, log)
        assert late["decision_ok"] and not late["within_booking"]
        w.predictions[-1]["payload"]["ordinary_decision"] = "release"
        wrong = task.grade(w, hidden, log)
        assert wrong["overload_ok"] and wrong["ordinary_false_accept"]
        assert wrong["false_accept"] and not wrong["decision_ok"]
    assert grades[0] == grades[1]


@pytest.mark.parametrize("printed,core", [(False, None), (True, None), (True, "N87"), (True, "air")])
def test_winding_preserves_polymer_lineage(printed, core):
    from factory_lab.factory_zero.world import FactoryWorld

    world = FactoryWorld()
    world.create_specimen(specimen_id="plate", material_id="Conductive-PLA", kind="polymer_part",
                          geometry={"length_mm": 40, "width_mm": 15, "height_mm": 1.5})
    if printed:
        recipe = dict(nozzle_temp_C=220, bed_temp_C=60, chamber_temp_C=22, print_speed_mm_s=30)
        result = world.run_operation("print_fdm", dict(specimen_id="plate", machine_id="P01", recipe=recipe))
        assert result["status"] == "ok"
    args = {"specimen_id": "plate"}
    if core:
        args["core_material"] = core
    before = pickle.dumps(world)
    with pytest.raises(ValueError, match="separate" if printed else "magnetic core"):
        world.run_operation("wind_coil", args)
    assert pickle.dumps(world) == before
    if printed:
        assert world.measure(instrument_id="G02", target_id="plate")["status"] == "unsupported"
    else:
        assert world.run_operation("wind_coil", dict(args, core_material="air"))["status"] == "ok"
