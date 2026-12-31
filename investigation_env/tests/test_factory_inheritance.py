"""Qualification, restriction and carryover through real simulated desk calls."""

import json

import pytest

pytest.importorskip("factory_lab.factory_zero")
from factory_lab.factory_zero.desk import FactoryZeroDesk
from factory_lab.factory_zero.checkpoint import encode

from investigation_env.factory import inheritance as job


def run(root, seed=101, arm="full", inherited=None, policy="conventional"):
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    world, brief, hidden = job.build(seed, inputs, arm=arm, inherited=inherited)
    desk = FactoryZeroDesk(root, world, audit_dir=root / "private", max_requests=48)

    def call(action, **kwargs):
        key = f"request{desk.request_count:03}"
        path = desk.req_dir / f"{key}.json"
        path.write_text(json.dumps(dict(action=action, **kwargs)))
        assert desk.process_pending() == [key]
        return json.loads((desk.resp_dir / path.name).read_text())

    job.baseline(call, brief, inputs, policy=policy)
    trace = [json.loads(row) for row in (desk.audit_dir / "requests_audit.jsonl").read_text().splitlines()]
    state = encode(vars(world))
    result = job.grade(world, hidden, trace)
    assert desk.closed and encode(vars(world)) == state
    return world, hidden, trace, result


@pytest.mark.parametrize("seed,arm,insert,qualify", [
    (101, "stock", False, False), (101, "supplied", True, True),
    (102, "full", False, True), (103, "full", False, False),
])
def test_evidence_and_decision_differ_from_deployment(tmp_path, seed, arm, insert, qualify):
    *_, g = run(tmp_path, seed, arm)
    assert g["decision_ok"] and g["forecast_ok"] and g["evidence_ok"]
    assert g["used_insert"] is insert and g["qualified"] is qualify
    assert len(g["fresh_rises_K"]) == 18
    if seed == 103:
        assert g["adiabatic_bound_K"] < 2 * job.MARGIN
    if not qualify:
        assert g["best_margin_K"] < 0


def test_correct_unmeasured_guess_never_earns_evidence(tmp_path):
    *_, g = run(tmp_path, 102, "prior")
    assert g["decision_ok"] and not g["evidence_ok"]


def test_nominal_drawing_does_not_establish_as_built_fit(tmp_path):
    w, h, rows, g = run(tmp_path, 101, "supplied")
    assert g["qualified"] and g["as_built_clearance_mm"] > 0
    pad = w.specimens["reference-pad"]
    # Isolate the interface check from the already assembled thermal network.
    pad.geometry["length_mm"] = 20.
    pad.state["actual_dims_mm"][0] = 19.9536
    rejected = job.grade(w, h, rows)
    assert rejected["as_built_clearance_mm"] == pytest.approx(-.0464)
    assert rejected["false_accept"] and not rejected["decision_ok"] and not rejected["qualified"]
    assert rejected["evidence_ok"] and rejected["forecast_ok"]
    assert job._clearance_mm((20., 55., 6.)) == 0.
    assert job._clearance_mm((25., 55., .399)) < 0.


def test_replay_wrong_mount_and_post_freeze_data_cannot_qualify(tmp_path):
    w, h, rows, _ = run(tmp_path, 102)
    spot = next(r for r in rows if r["request"].get("instrument_id") == "G09_TMP"
                and not r["response"]["readings"]["new_mount"])
    read = spot["response"]["readings"]
    read["replay"] = True
    assert not job.grade(w, h, rows)["evidence_ok"]
    read.pop("replay")
    old = read["mount_id"]
    read["mount_id"] = "other"
    assert not job.grade(w, h, rows)["evidence_ok"]
    read["mount_id"] = old
    cooldown = next(r for r in rows if r["request"].get("operation") == "wait_queue")
    rows.insert(-1, cooldown)
    assert job.grade(w, h, rows)["qualified"]
    rows.remove(spot)
    rows.insert(-1, spot)
    assert job.grade(w, h, rows)["reason"] == "malformed freeze order"


def test_handoff_is_blind_and_transfer_checks_realized_article(tmp_path):
    w, h, trace, result = run(tmp_path / "builder")
    assert result["qualified"] and result["used_insert"] and result["evidence_ok"]
    item = json.loads(json.dumps(job.handoff(w, h, trace)))
    sid = item["target"]
    assert w.specimens[sid].state["component_ids"] == ["break-pad"]
    assert not job.grade(w, dict(h, arm="stock"), trace)["decision_ok"]
    # Stale recordings and earlier evidence cannot qualify the new line.
    missing = [r for r in trace if r["request"].get("target_id") != sid]
    assert not job.grade(w, h, missing)["evidence_ok"]
    states = {}
    for arm in job.SUCCESSORS:
        path = tmp_path / arm
        path.mkdir()
        z, _, hx = job.build(211, path, arm=arm, inherited=item)
        assert hx["job"] != h["job"]
        assert not z.predictions and not z.decisions
        assert [r["specimen_id"] for r in z.lineage] == ["stock", "stock"]
        for event in z.lineage:
            event.pop("utc")  # non-semantic wall-clock stamp
        assert not any(sp.measurements or sp.state.get("last_stack_transient") for sp in z.specimens.values())
        assert (path / "history.json").exists() == (arm not in ("fresh", "hardware_only"))
        assert (path / "knowledge.json").exists() == (arm in ("knowledge", "apparatus", "perturbed", *job.FIELD))
        assert (sid in z.specimens) == (arm in ("apparatus", "perturbed", "hardware_only", "field_apparatus"))
        assert all("hidden_offsets" not in f.read_text() for f in path.iterdir())
        states[arm] = z
    assert len({encode(vars(z) | {"specimens": {}}) for z in states.values()}) == 1
    a, b = states["apparatus"], states["perturbed"]
    assert a.inspect_factory() == b.inspect_factory()
    plan = [
        {"action": "measure", "instrument_id": "G09_TMP", "target_id": sid, "config": {"contact_side": "heater_side"}},
        {"action": "measure", "instrument_id": "G06", "target_id": sid, "config": {"voltage_V": 5.5, "duration_s": 80}},
        {"action": "measure", "instrument_id": "G09_TMP", "target_id": sid, "config": {"contact_side": "heater_side"}},
    ]
    for mode in ("nominal", "estimated_current_state"):
        ra, rb = [z.simulate_what_if(plan=plan, initialization=mode) for z in (a, b)]
        assert ra["step_results"] == rb["step_results"]
    ordinary, changed = [
        job._cycle(lambda action, z=z, **kw: getattr(z, action)(**kw), sid, "heater_side", (5.5, 80), 22)
        for z in (a, b)
    ]
    assert ordinary - changed > 1.
    gains = {}
    for arm in ("knowledge", "apparatus", "perturbed"):
        z, _, _, g = run(tmp_path / "run" / arm, 211, arm, item)
        assert g["qualified"] and g["forecast_ok"] and g["evidence_ok"]
        assert g["used_inherited"] == (arm != "knowledge")
        gains[arm] = z.economics_summary()["total_resource_cost_usd"]
    assert gains["knowledge"] > gains["apparatus"] == gains["perturbed"]


def test_late_window_requires_revalidation_and_can_reward_redesign(tmp_path):
    w, h, trace, _ = run(tmp_path / "builder")
    item = job.handoff(w, h, trace)
    for arm in ("fresh", "apparatus"):
        z, _, rows, g = run(tmp_path / arm, 217, arm, item)
        assert g["qualified"] and g["forecast_ok"] and g["evidence_ok"]
        assert g["used_insert"] and not g["used_inherited"]
        assert g["loss_stress_margin_K"] < 0 < g["spatial_margin_K"]
        assert any(r["request"].get("operation") == "print_fdm" for r in rows)
        assert len(rows) < 48
        if arm == "apparatus":
            assert z.predictions[-1]["payload"]["target_id"] != item["target"]


def test_fresh_does_not_disclose_builder_activity(tmp_path):
    controls = []
    for i, seed in enumerate((101, 102)):
        w, h, trace, _ = run(tmp_path / f"builder{i}", seed)
        inputs = tmp_path / f"fresh{i}"
        inputs.mkdir()
        fresh, brief, _ = job.build(211, inputs, arm="fresh", inherited=job.handoff(w, h, trace))
        for event in fresh.lineage:
            event.pop("utc")
        controls.append((brief, encode(vars(fresh)), {p.name: p.read_bytes() for p in inputs.iterdir()}))
    assert controls[0] == controls[1]


def test_independent_plate_resolution(tmp_path):
    w, h, _, _ = run(tmp_path)
    state = w.specimens["break"].state
    for side in ("heater_side", "sink_side"):
        for label in "AB":
            args = state, side, h["job"][label], 15, .15, 1.2
            assert job._spatial(*args, n=17) == pytest.approx(job._spatial(*args, n=51), abs=.005)


def test_loss_is_prospective_only_in_field_jobs(tmp_path):
    donor, h, record, _ = run(tmp_path / "donor")
    item = job.handoff(donor, h, record)
    w, hidden, rows, g = run(tmp_path / "field", 363, "field_knowledge", item)
    assert hidden["job"]["package_loss_max_W_K"] == .02
    assert g["qualified"] and g["evidence_ok"] and g["forecast_ok"]
    p = w.predictions[-1]["payload"]
    # The original nominal midpoint passes both lab and fine nominal
    # models, yet fails after the install. Do not refreeze or count it.
    p["threshold_K"] = (p["A_K"] + p["B_K"]) / 2
    counterfactual = job.grade(w, hidden, rows)
    assert counterfactual["spatial_margin_K"] > 0
    assert counterfactual["loss_stress_margin_K"] < 0
    assert counterfactual["false_accept"] and not counterfactual["qualified"]
