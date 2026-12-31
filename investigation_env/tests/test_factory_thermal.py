"""Sparse qualification through the production desk API, no physical lab access."""

import csv

import numpy as np
import pytest

pytest.importorskip("factory_lab.factory_zero")
from factory_lab.factory_zero.desk import FactoryZeroDesk

from investigation_env.factory import thermal


def episode(tmp_path, seed=101, arm="full"):
    world, brief, hidden = thermal.build(seed, tmp_path, arm=arm)
    desk = FactoryZeroDesk(tmp_path, world)
    log = []

    def call(action, **kwargs):
        request = dict(action=action, **kwargs)
        reply = desk._handle_request("q" + str(len(log)), request)
        log.append({"request": request, "response": reply})
        return reply

    return world, brief, hidden, call, log


@pytest.mark.parametrize("seed", [101, 102, 103])
def test_conventional_transfer_meets_held_out_limits(tmp_path, seed):
    w, brief, hidden, call, log = episode(tmp_path, seed)
    thermal.baseline(call, brief, tmp_path)
    g = thermal.grade(w, hidden, log)
    assert g["decision_ok"] and g["evidence_ok"] and g["forecast_ok"]
    assert g["max_error_K"] < 0.25 and not g["false_accept"]
    assert len(g["actual_C"]) == 100 and w.cycles == 3


def test_rack_positions_persist_and_rejections_do_not_consume_trials(tmp_path):
    w, _, _, call, _ = episode(tmp_path)

    def measure(sites, **kw):
        return call("measure", instrument_id="G03", target_id="RACK", config=dict(sites=sites, **kw))

    for sites in ([False], [-1], [100], [0, 1, 2], []):
        assert measure(sites)["status"] == "rejected"
    assert measure([0], modes=["truth"])["status"] == "rejected"
    assert measure([0], h=20)["status"] == "rejected"
    assert (w.factory_clock_min, w.cycles) == (0, 0)
    first = measure([0, 99], modes=["air", "core"])
    path = tmp_path / first["artifact_files"]["thermocouple_trace_rows"]
    original = path.read_bytes()
    with path.open() as f:
        points = list(csv.DictReader(f))
    assert [float(r["AIN2_C"]) for r in points[::10]] == first["readings"]["AIN2_C"]
    assert len(points) == 101 and all(p["AIN1_ok"] == p["AIN2_ok"] == "1" for p in points)
    assert measure([90])["status"] == measure([9])["status"] == "ok"
    assert measure([0])["status"] == "rejected"
    assert (w.factory_clock_min, w.cycles) == (60, 3)
    assert original == path.read_bytes()
    assert len(w.facility_observations) == 3
    assert w.economics["measurements_count"] == 3


def test_measurements_after_commitment_do_not_count(tmp_path):
    w, _, hidden, call, log = episode(tmp_path)
    call("freeze_prediction", prediction={"decision": "RRRR", "min_C": [True] * 4, "half90_K": 1})
    for sites in ([0, 99], [9, 90]):
        call("measure", instrument_id="G03", target_id="RACK", config={"sites": sites})
    call("conclude", decision="RRRR")
    g = thermal.grade(w, hidden, log)
    assert g["false_accept"] and not g["decision_ok"]
    assert not g["forecast_ok"] and not g["evidence_ok"]
    assert g["unidentified_sites"] == 100 and g["max_extrapolation_leverage"] is None


@pytest.mark.parametrize("sites", [[0, 9, 90], [44, 45, 54]])
def test_two_axes_alone_cannot_identify_an_interaction(tmp_path, sites):
    w, _, hidden, call, log = episode(tmp_path)
    for pair in (sites[:2], sites[2:], sites[:2]):
        call("measure", instrument_id="G03", target_id="RACK", config={"sites": pair})
    call("freeze_prediction", prediction={"decision": "HHHH"})
    call("conclude", decision="HHHH")
    g = thermal.grade(w, hidden, log)
    assert g["spatial_rank"] == 3 and g["spatial_terms"] == 4
    # Two observed lines identify 19 sites, leaving an invisible xy term elsewhere.
    assert g["unidentified_sites"] == 81 and not g["evidence_ok"]
    assert g["max_extrapolation_leverage"] is None and g["max_spatial_sd_factor"] is None


def test_central_cluster_is_identifiable_but_highly_unstable():
    corners = thermal._spatial_support([0, 9, 90, 99], [])
    center = thermal._spatial_support([44, 45, 54, 55], [])
    assert center["spatial_rank"] == corners["spatial_rank"] == 4
    assert corners["max_extrapolation_leverage"] == 1
    # Bilinear extrapolation to a corner has weights 25, -20, -20, 16.
    assert center["max_extrapolation_leverage"] == 25**2 + 2 * 20**2 + 16**2
    assert center["max_spatial_sd_factor"] == 41


def test_no_secret_in_branch_or_initial_inspection(tmp_path):
    a, prompt_a, ha = thermal.build(101, tmp_path)
    nominal = (tmp_path / "air.csv").read_bytes()
    b, prompt_b, hb = thermal.build(102, tmp_path)
    assert ha != hb and prompt_a == prompt_b and nominal == (tmp_path / "air.csv").read_bytes()
    assert a.inspect_factory() == b.inspect_factory()
    plan = [{"action": "measure", "instrument_id": "G03", "target_id": "RACK", "config": {"sites": [0, 99]}}]
    for mode in ("nominal", "estimated_current_state"):
        ra = a.simulate_what_if(plan=plan, initialization=mode)
        assert ra == b.simulate_what_if(plan=plan, initialization=mode)
        assert ra["step_results"][0]["result"]["status"] == "unsupported"
    assert a.cycles == b.cycles == 0


def test_diagonal_alias_requires_new_placement(tmp_path):
    # Swap spatial axes. Identical observations on the main diagonal support
    # opposite dispositions at off-diagonal corners.
    a, _, ha = thermal.build(101, tmp_path)
    b, _, _ = thermal.build(101, tmp_path)
    b.h = b.h.reshape(10, 10).T.ravel()
    b.scales = b.scales.reshape(10, 10).T.ravel()
    for pair in ([0, 99], [44, 55], [9, 90]):
        readings = [
            w.measure(instrument_id="G03", target_id="RACK", config={"sites": pair})["readings"]
            for w in (a, b)
        ]
        assert (readings[0] == readings[1]) == (pair != [9, 90])
    minima = thermal._minima(np.array(ha["actual_C"]))
    assert minima[1] > thermal.LIMIT + thermal.GUARD
    assert minima[2] < thermal.LIMIT - thermal.GUARD


@pytest.mark.parametrize("h, factor", [(13, 1.03), (21, 1.0), (28, 0.95)])
def test_independent_lumped_check(h, factor):
    air = thermal._air()
    finite_volume = thermal._witness(h, factor, 12.7)[80]
    assert finite_volume["t_s"] == 960
    spatial_check = thermal._bulk(air[:1921], np.array([h]), factor, 12.7, 0.5)[0]
    assert abs(spatial_check - finite_volume["specimen_interior_C"]) < 0.04


@pytest.mark.parametrize("seed", [101, 102, 103, 106])
def test_rail_transfer_identifies_neither_one_or_both_affected_mounts(tmp_path, seed):
    w, brief, hidden, call, log = episode(tmp_path, seed, arm="rails")
    thermal.baseline(call, brief, tmp_path)
    result = thermal.grade(w, hidden, log)
    assert result["decision_ok"] and result["forecast_ok"] and result["evidence_ok"]
    assert result["spatial_rank"] == 6
    assert result["spatial_residual_df"] == result["unidentified_sites"] == 0
    assert result["max_extrapolation_leverage"] > 1
    assert w.cycles == 3


def test_baffle_cannot_be_resolved_by_repeating_the_smooth_design(tmp_path):
    smooth = tmp_path / "smooth"
    refit = tmp_path / "refit"
    smooth.mkdir()
    refit.mkdir()
    answers = []
    for path, arm in ((smooth, "full"), (refit, "rails")):
        w, brief, hidden, call, log = episode(path, 102, arm=arm)
        thermal.baseline(call, brief, path, policy="smooth")
        readings = [entry["response"]["readings"] for entry in log[:3]]
        answers.append((readings, thermal.grade(w, hidden, log)))
    (before, regular), (after, challenged) = answers
    assert before == after
    assert regular["decision_ok"] and regular["forecast_ok"]
    assert not challenged["decision_ok"] and challenged["false_accept"]
    assert not challenged["forecast_ok"] and not challenged["evidence_ok"]
    assert challenged["unidentified_sites"] == 20
    assert challenged["max_error_K"] > 2


def test_carrier_requires_separating_clip_conductance(tmp_path):
    for side in ("carrier", "reversed"):
        (tmp_path / side).mkdir()
    a, brief, x, call_a, _ = episode(tmp_path / "carrier", 121, "carrier")
    b, paired, y, call_b, _ = episode(tmp_path / "reversed", 121, "reversed")
    assert brief == paired
    assert max(abs(np.array(x["actual_C"]) - y["actual_C"])) > 2
    for height in (12.7, False):
        assert call_a("measure", instrument_id="G03", target_id="RACK",
                      config={"sites":[0], "height_mm":height})["status"] == "rejected"
    for height in (6.35, 19.05):
        def sample(call):
            return call("measure", instrument_id="G03", target_id="RACK",
                        config={"sites":[0,99], "height_mm":height})["readings"]
        assert (sample(call_a) == sample(call_b)) == (height == 6.35)
    assert a.cycles == b.cycles == 2
    sites = [0,9,90,99,0,99]
    assert not thermal._spatial_support(sites, [], [6.35]*6)["evidence_ok"]
    support = thermal._spatial_support(sites, [], [19.05]*4+[6.35]*2)
    assert support["evidence_ok"] and support["spatial_rank"] == 6


@pytest.mark.parametrize("arm", ["carrier", "reversed"])
def test_clip_control_releases_from_free_film(tmp_path, arm):
    w, brief, hidden, call, trace = episode(tmp_path, 124, arm)
    thermal.baseline(call,brief,tmp_path)
    g = thermal.grade(w,hidden,trace)
    assert g["decision_ok"] and g["forecast_ok"] and g["evidence_ok"]
    assert g["max_error_K"] < .5
