"""Public material, replay and browser buffer contracts. Heavy imports are lazy."""

import json
from pathlib import Path

import numpy as np
import pytest

from magnet_benchmarks.curves import KOE_TO_A_M
from viewer_pipeline import gl80_solver as gl
from viewer_pipeline import thin_arc_solver as arc
from viewer_pipeline.build_bundles import state_arrays, state_summary
from viewer_pipeline.fem import Excursion, polarization
from viewer_pipeline.firewall import check_tree
from viewer_pipeline.materials import (
    CONDITIONS,
    GRADE_LABELS,
    axial_knee_at_perp_kAm,
    grade_model,
    local_hk90_kAm,
    make_part_model,
)
from viewer_pipeline.mesh import CELL_RANGE, rotate
from viewer_pipeline.schema import BinaryBuffer, FIELD_NAMES, MAGNET_MESHES, check_size, read_view

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "viewer/public/bundles"


@pytest.mark.parametrize(
    "grade,br,hcj,knee",
    [("n52_catalog", 1.458, 877.9, 278.26), ("n49m_hree_free", 1.420, 15.5 * KOE_TO_A_M / 1000, 561.77)],
)
def test_grade_and_transfer(grade, br, hcj, knee):
    parent = grade_model(grade)
    assert make_part_model(parent, "bulk", 0.002, 4e-4, 3e-7) is parent
    m = parent.emit_curve_record(20).metrics
    assert m["jr_T"] == pytest.approx(br, abs=0.0004)
    assert m["hci_A_m"] / 1000 == pytest.approx(hcj, abs=0.05)
    assert parent.emit_curve_record(105).metrics["hk90_A_m"] / 1000 == pytest.approx(knee, abs=0.05)
    part = make_part_model(parent, "finished", 0.002, 4e-4, 3e-7)
    control = make_part_model(parent, "coat_only", 0.002, 4e-4, 3e-7)
    assert part.emit_curve_record(20).metrics["jr_T"] < m["jr_T"]
    assert 0 < part.state.damaged_skin_fraction < 0.5
    assert control.state.damaged_skin_fraction == 0
    assert control.state.coating_volume_fraction == part.state.coating_volume_fraction


@pytest.mark.parametrize("grade", GRADE_LABELS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_directional_knees_off_grid(grade, condition):
    model = make_part_model(grade_model(grade), condition, 0.001, 0.00015, 6e-8)
    rng = np.random.default_rng(432)
    temps = np.r_[20, 105, 125, 67.87, rng.uniform(20, 125, 64)]
    angles = np.r_[0, 45, 60, 4.95, rng.uniform(0.001, 60, 64)]
    direct = [
        model.emit_curve_record(t, obliquity_deg=a).metrics["hk90_A_m"] / 1000
        for t, a in zip(temps, angles)
    ]
    actual = local_hk90_kAm(model, temps, angles)
    assert np.max(abs(actual - direct)) < 1.0
    assert local_hk90_kAm(model, 105.0, np.array([[10, 30], [45, 60]])).shape == (2, 2)
    with pytest.raises(ValueError):
        local_hk90_kAm(model, np.nan, 0)


@pytest.mark.parametrize("grade", GRADE_LABELS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_fixed_transverse_knee(grade, condition):
    model = make_part_model(grade_model(grade), condition, 0.002, 4e-4, 3e-7)
    temp = np.array([20, 60, 75, 105, 125])
    ht = np.array([0, 20, 50, 100, 250, 500, 1000, 2000, 4000])
    knee = axial_knee_at_perp_kAm(model, temp[:, None], ht)
    axial = [model.emit_curve_record(t).metrics["hk90_A_m"] / 1000 for t in temp]
    np.testing.assert_allclose(knee[:, 0], axial, atol=0.5, rtol=0)
    assert np.all(np.diff(knee, axis=1) <= 0)
    # Verify both the positive roots and the physical zero-knee boundary.
    for t, row in zip(temp, knee):
        target = 0.9 * model.J_descending(0.0, t)
        active = model.J_descending(0.0, t, ht * 1000) > target
        np.testing.assert_array_equal(row > 0, active)
        np.testing.assert_allclose(
            model.J_descending(-1000 * row[active], t, 1000 * ht[active]), target, rtol=0, atol=1e-8
        )
        assert row[-1] == 0


@pytest.mark.parametrize("grade", GRADE_LABELS)
def test_exported_margin_sign_at_actual_transverse_field(grade):
    rng = np.random.default_rng(21)
    model = grade_model(grade)
    n = 530  # Cross the material evaluator's batch boundary.
    temp = rng.uniform(20, 125, n)
    hp = rng.uniform(-1.3e6, 2e5, n)
    ht = rng.uniform(0, 2.5e5, n)
    temp[:2], hp[:2], ht[:2] = 20, [50_000, -500], [50_000, 20_000]
    solution = dict(hp=hp, ht=ht, temp=temp, J=model.J_descending(hp, temp, ht),
                    f_sw=model.switched_fraction(hp, temp, ht))
    fields, _ = state_arrays(model, solution)
    reverse = np.maximum(-hp, 0)
    delta_j = model.J_descending(-reverse, temp, ht) - 0.9 * model.J_descending(0.0, temp)
    np.testing.assert_array_equal(fields["H_rev_axial_kAm"], reverse / 1000)
    np.testing.assert_array_equal(np.sign(fields["margin_kAm"]), np.sign(delta_j))
    assert fields["Hk90_kAm"][0] == fields["margin_kAm"][0] > 500
    assert fields["margin_kAm"][1] > 500


def test_obliquity_uses_volume_of_reverse_loaded_cells():
    hp = np.array([50_000., -500., -10_000., -20_000., -40_000.])
    ht = np.array([50_000., 20_000., 1e5, 0., 40_000.])
    temp = np.full(hp.shape, 20.0)
    model = grade_model("n52_catalog")
    weights = np.array([100., 100., 100., 19., 1.])
    for parallel, expected in [(hp, 42.75), (np.abs(hp), 90.0)]:
        solution = dict(hp=parallel, ht=ht, temp=temp, J=model.J_descending(parallel, temp, ht),
                        f_sw=model.switched_fraction(parallel, temp, ht))
        fields, angle = state_arrays(model, solution)
        summary = state_summary(fields, angle, arc.FRAMES[0], weights, "bulk", False)
        assert summary["obliquity_q95_deg"] == pytest.approx(expected)


def test_transverse_field_alone_exhausts_axial_headroom():
    model = grade_model("n52_catalog")
    temp = np.array([105, 105])
    hp = np.array([50_000, -500])
    ht = np.full(2, 2_000_000)
    assert np.all(model.J_descending(0.0, temp, ht) < 0.9 * model.J_descending(0.0, temp))
    fields, _ = state_arrays(model, dict(
        hp=hp, ht=ht, temp=temp, J=model.J_descending(hp, temp, ht), f_sw=model.switched_fraction(hp, temp, ht)
    ))
    np.testing.assert_array_equal(fields["Hk90_kAm"], [0, 0])
    np.testing.assert_array_equal(fields["margin_kAm"], [0, -0.5])


@pytest.mark.parametrize("warm_start", [False, True])
def test_3d_problem_boomeramg_options(warm_start, monkeypatch):
    import sys
    from unittest.mock import Mock
    from viewer_pipeline.fem import problem

    mpc_module = Mock()
    monkeypatch.setitem(sys.modules, "dolfinx_mpc", mpc_module)
    problem("a", "rhs", "constraints", [], warm_start=warm_start)
    options = mpc_module.LinearProblem.call_args.kwargs["petsc_options"]
    assert options == {
        "ksp_type": "cg", "pc_type": "hypre", "pc_hypre_type": "boomeramg",
        "pc_hypre_boomeramg_strong_threshold": 0.5, "pc_hypre_boomeramg_coarsen_type": "HMIS",
        "pc_hypre_boomeramg_interp_type": "ext+i", "ksp_rtol": 1e-8 if warm_start else 2e-9,
        "ksp_initial_guess_nonzero": warm_start, "ksp_max_it": 1500, "ksp_error_if_not_converged": True,
    }


@pytest.mark.parametrize("condition", CONDITIONS)
def test_cellwise_thermal_and_recoil_parity(condition):
    model = make_part_model(grade_model("n52_catalog"), condition, 0.002, 4e-4, 3e-7)
    rng = np.random.default_rng(43)
    n = 29
    hp, ht = rng.uniform(-7e5, 1e4, n), rng.uniform(0, 2e5, n)
    t, hot = rng.uniform(20, 80, n), rng.uniform(95, 110, n)
    exc = Excursion(hot, hp - 1e5, ht + 2e4)
    for history in (None, exc):
        out = polarization(model, t, hp, ht, history)
        ref = [
            model.J_descending(hp[i], t[i], ht[i])
            if history is None
            else model.J_return(
                hp[i],
                t[i],
                excursion_T_C=hot[i],
                excursion_H_parallel_A_m=exc.parallel[i],
                excursion_H_perp_A_m=exc.transverse[i],
                return_H_perp_A_m=ht[i],
            )
            for i in range(n)
        ]
        np.testing.assert_allclose(out, ref, atol=1e-12, rtol=0)
    fields, _ = state_arrays(
        model, dict(hp=hp, ht=ht, temp=t, J=out, f_sw=polarization(model, t, hp, ht, exc, switched=True))
    )
    np.testing.assert_array_equal(fields["margin_kAm"], fields["Hk90_kAm"] - fields["H_rev_axial_kAm"])
    assert np.all((fields["f_sw"] >= 0) & (fields["f_sw"] <= 1))


def test_trace_and_sector_conventions():
    rows = gl.FRAMES
    assert len(rows) == 8 and rows[0]["time_ms"] == 0 and rows[-1]["time_ms"] == pytest.approx(20 / 7)
    assert np.all(np.diff([r["shift"] for r in rows]) > 0)
    assert max(r["H_reverse_q99_kAm"] for r in rows) == pytest.approx(669.3768275922773)
    for row in rows:
        np.testing.assert_allclose(row["rotor_angle_deg"], row["shift"] * gl.PITCH / 48)
        assert np.sum(row["ampere_turns_abc"]) == pytest.approx(0, abs=1e-6)
        assert max(map(abs, row["ampere_turns_abc"])) / 25 == pytest.approx(row["phase_peak_current_A"])
        theta = np.linspace(-30, 30, 53)
        mask, sign = gl.pole(theta, row["rotor_angle_deg"])
        other, anti = gl.pole(theta + 60, row["rotor_angle_deg"])
        np.testing.assert_array_equal(mask, other)
        np.testing.assert_array_equal(sign, -anti)
    theta = np.deg2rad(np.arange(-27, 29, 5))
    xyz = np.c_[0.035 * np.cos(theta), 0.035 * np.sin(theta), np.zeros_like(theta)]
    j = gl.slot_density(xyz, rows[0]["ampere_turns_abc"])
    np.testing.assert_allclose(gl.slot_density(rotate(xyz, 60), rows[0]["ampere_turns_abc"]), -j)
    mid = np.array([[0.05, 0, 0]])
    assert arc.midplane_potential(mid.T, 90)[0] == pytest.approx(-180)
    np.testing.assert_allclose(arc.midplane_potential(rotate(mid, 15).T, 90), [180.0])


def test_binary_round_trip_and_rejections(tmp_path):
    buffer = BinaryBuffer()
    first = buffer.add([17], "int16")
    xyz = np.arange(12, dtype=float).reshape(4, 3)
    second = buffer.add(xyz)
    index = buffer.add([[1, 2, 3]], "uint32")
    widened = float(np.float32(0.18570018))
    exact_int = 2**55 + 1
    buffer.write(tmp_path, dict(views=[first, second, index], nested=({"values": [widened, exact_int]},)))
    payload = (tmp_path / "bundle.bin").read_bytes()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["schema_version"] == "1.0.0"
    compact, integer = manifest["nested"][0]["values"]
    assert compact == float(f"{widened:.9g}") and np.float32(compact) == np.float32(widened)
    assert type(integer) is int and integer == exact_int
    assert payload[2:4] == bytes(2)
    for desc, expected in zip(manifest["views"], ([17], xyz, [[1, 2, 3]])):
        assert desc["byte_offset"] % 4 == 0
        np.testing.assert_array_equal(read_view(payload, desc), expected)
    for change in ({"byte_offset": 1}, {"count": 10}, {"byte_length": 100000}, {"shape": [3, 2]}):
        with pytest.raises(ValueError):
            read_view(payload, dict(second, **change))
    for value, dt in [(np.nan, "float32"), (np.inf, "float32"), (-1, "uint32"), (1.5, "int16")]:
        with pytest.raises(ValueError):
            buffer.add([value], dt)
    for value in [float("nan"), float("inf"), "18" + "a" * 14, "text" + chr(0x2014)]:
        with pytest.raises(ValueError):
            buffer.write(tmp_path / "invalid", {"nested": [value]})
    assert not (tmp_path / "invalid").exists()


def test_confidentiality_firewall():
    check_tree(ROOT / "viewer_pipeline")
    check_tree(BUNDLES)


def test_merge_condition_fragment_matches_serial_bundle(tmp_path):
    bulk, finished, serial = BinaryBuffer(), BinaryBuffer(), BinaryBuffer()

    def bulk_views(buf):
        return {"bulk": buf.add([11, 12, 13], "int16")}  # Six bytes, requiring two bytes of padding.

    def finished_views(buf):
        return {
            "mesh_overrides": {"rotor_back_iron": {"positions": buf.add([[1., 2., 3.]])}},
            "states": [{"streamlines": {"offsets": buf.add([0, 2], "uint32")}, "vertex_index": 1}],
        }

    meshes = bulk_views(bulk)
    local = finished_views(finished)
    merged = dict(meshes, **bulk.append_fragment(finished, local))
    expected = dict(bulk_views(serial), **finished_views(serial))
    assert local["mesh_overrides"]["rotor_back_iron"]["positions"]["byte_offset"] == 0
    assert merged == expected
    for directory, buf, meta in [("merged", bulk, merged), ("serial", serial, expected)]:
        buf.write(tmp_path / directory, dict(meta, bundle_bytes=check_size(buf.data)))
    for name in ("manifest.json", "bundle.bin"):
        assert (tmp_path / "merged" / name).read_bytes() == (tmp_path / "serial" / name).read_bytes()
    payload = (tmp_path / "merged" / "bundle.bin").read_bytes()
    written = json.loads((tmp_path / "merged" / "manifest.json").read_text())
    assert written["bundle_bytes"] == check_size(payload)
    np.testing.assert_array_equal(read_view(payload, written["bulk"]), [11, 12, 13])
    positions = written["mesh_overrides"]["rotor_back_iron"]["positions"]
    assert positions["byte_offset"] == 8
    np.testing.assert_array_equal(read_view(payload, positions), [[1, 2, 3]])
    np.testing.assert_array_equal(read_view(payload, written["states"][0]["streamlines"]["offsets"]), [0, 2])


def test_bundle_size_limits():
    # Incompressible fixture between the former and current gzip limits.
    noise = np.random.default_rng(19).bytes(2_210_000)
    assert check_size(noise[:1_850_000])["gzip"] < 2_200_000
    with pytest.raises(ValueError, match="size budget"):
        check_size(noise)
    with pytest.raises(ValueError, match="size budget"):
        check_size(bytes(5_000_000))


def _spawned_fixture_worker(*args, **kwargs):
    """Use the real worker lifecycle with a small numeric payload instead of a FEM solve."""
    from time import monotonic, sleep
    from unittest.mock import patch
    from viewer_pipeline import build_bundles as builder

    def pack(spec, condition, work, manifest, buf, controls, cold, *, vertices, publish_vertices):
        assert Path(work).name.startswith(condition + "-")
        finished_started = Path(work).parent / "finished.started"
        bulk = condition == "bulk"
        for i, name in enumerate(MAGNET_MESHES, start=1):
            xyz = np.array([[i, i + 1, i + 2]], dtype="<f4")
            depth = np.array([10 * i], dtype="<f4")
            if bulk:
                manifest.setdefault("meshes", {})[name] = {
                    "positions": buf.add(xyz), "dist_to_surface_um": buf.add(depth)
                }
            else:
                np.testing.assert_array_equal(vertices[f"{name}.positions"], xyz)
                np.testing.assert_array_equal(vertices[f"{name}.dist_to_surface_um"], depth)
        if bulk:
            publish_vertices(builder._magnet_vertices(manifest["meshes"], buf))
            deadline = monotonic() + 30
            while not finished_started.exists():
                assert monotonic() < deadline, "Finished condition did not start during the bulk solve"
                sleep(0.025)
        else:
            finished_started.touch()
            manifest["conditions"][condition]["mesh_overrides"] = {"iron": buf.add([7])}
            controls["grade", 4] = 0.5
        value = 1 if bulk else 2
        cold["grade", condition] = [value, value]
        manifest["geometry_meta"]["cell_counts"][condition] = value
        manifest["_margin_max"] = 4 - value
        manifest["states"][condition] = {"fields": buf.add([value], "int16")}

    with patch.object(builder, "build_condition", pack):
        return builder._condition_worker(*args, **kwargs)


def test_spawned_conditions_share_vertices_and_combine_results(tmp_path, monkeypatch):
    from viewer_pipeline import build_bundles as builder

    manifest = dict(conditions={"bulk": {}, "finished": {}}, states={}, geometry_meta={"cell_counts": {}})
    monkeypatch.setattr(builder, "_condition_worker", _spawned_fixture_worker)
    merged, buf, controls, cold = builder._parallel_conditions(gl, tmp_path, manifest)
    assert list(merged["states"]) == ["bulk", "finished"]
    for i, condition in enumerate(merged["states"], start=1):
        assert merged["geometry_meta"]["cell_counts"][condition] == i
        np.testing.assert_array_equal(read_view(buf.data, merged["states"][condition]["fields"]), [i])
        assert cold["grade", condition] == [i, i]
    assert merged["_margin_max"] == 3 and controls["grade", 4] == 0.5
    np.testing.assert_array_equal(read_view(buf.data, merged["conditions"]["finished"]["mesh_overrides"]["iron"]), [7])


def test_parallel_propagates_bulk_failure_before_vertex_handoff(tmp_path):
    from types import SimpleNamespace
    from viewer_pipeline.build_bundles import _parallel_conditions

    with pytest.raises(KeyError, match="missing_benchmark"):
        _parallel_conditions(SimpleNamespace(ID="missing_benchmark"), tmp_path, {})
    assert not list(tmp_path.iterdir())


def _repack_views(tree, data, buffer):
    """Replay a serial bundle's views in their original order within this fragment."""
    if isinstance(tree, dict):
        if "byte_offset" in tree:
            return buffer.add(read_view(data, tree), tree["dtype"])
        return {key: _repack_views(value, data, buffer) for key, value in tree.items()}
    if isinstance(tree, list):
        return [_repack_views(value, data, buffer) for value in tree]
    return tree


def _replay_grade_worker(*args):
    import os
    from unittest.mock import patch
    from viewer_pipeline import build_bundles as builder

    def replay(case, spec, condition, grade, vertices, part, buf, controls, cold):
        assert os.environ["OMP_NUM_THREADS"] == "1"
        directory = BUNDLES / spec.ID
        original = json.loads((directory / "manifest.json").read_text())
        data = (directory / "bundle.bin").read_bytes()
        for name in MAGNET_MESHES:
            for key in ("positions", "dist_to_surface_um"):
                expected = read_view(data, original["meshes"][name][key])
                assert vertices[f"{name}.{key}"].tobytes() == expected.tobytes()
        for i in range(8):
            key = f"{grade}__{condition}__{i}"
            part["states"][key] = _repack_views(original["states"][key], data, buf)
        summary = part["states"][key]["summary"]
        cold[grade, condition] = [summary["cold_baseline_B1_T"], summary["cold_return_B1_T"]]
        if condition == "finished":
            controls.update({(grade, c["frame"]): c["B1_gap_T"] for c in original["control_solves"]
                             if c["grade"] == grade})
        part["_margin_max"] = original["color_scale"]["margin_max_kAm"]

    with (
        patch.object(builder, "Case"),
        patch.object(builder, "_display_from_vertices", side_effect=lambda vertices: vertices),
        patch.object(builder, "_solve_grade", replay),
    ):
        return builder._grade_worker(*args)


@pytest.mark.skipif(not (BUNDLES / arc.ID / "manifest.json").exists(), reason="Requires published axial bundle")
def test_four_worker_replay_matches_published_bundle(tmp_path, monkeypatch):
    from time import perf_counter
    from viewer_pipeline import build_bundles as builder

    directory = BUNDLES / arc.ID
    original = json.loads((directory / "manifest.json").read_text())
    data = (directory / "bundle.bin").read_bytes()

    def geometry(spec, condition, work):
        tree = original["meshes"] if condition == "bulk" else original["conditions"][condition]["mesh_overrides"]
        buf = BinaryBuffer()
        return _repack_views(tree, data, buf), buf, original["geometry_meta"]["cell_counts"][condition]

    monkeypatch.setattr(builder, "_prepare_grade_geometry", geometry)
    monkeypatch.setattr(builder, "_grade_worker", _replay_grade_worker)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(states={}, _margin_max=-np.inf)
    del manifest["meshes"], manifest["conditions"]["finished"]["mesh_overrides"]
    manifest["geometry_meta"]["cell_counts"].clear()
    workers = builder._parse_args(["--workers", "4"]).workers
    merged, buf, controls, cold = builder._parallel_grades(arc, tmp_path, manifest, workers)
    assert buf.data == data
    assert merged["states"] == original["states"]
    assert merged["meshes"] == original["meshes"] and merged["conditions"] == original["conditions"]
    for condition in CONDITIONS:
        for grade in GRADE_LABELS:
            summary = original["states"][f"{grade}__{condition}__7"]["summary"]
            assert cold[grade, condition] == [summary["cold_baseline_B1_T"], summary["cold_return_B1_T"]]
    builder.finish_metrics(merged, controls, cold)
    builder._stage_bundle(tmp_path, merged, buf, perf_counter())
    test_published_bundle(tmp_path / arc.ID / "manifest.json")


def test_worker_count_arguments():
    from viewer_pipeline.build_bundles import _parse_args

    assert _parse_args([]).workers == 1
    assert _parse_args(["--parallel-conditions"]).workers == _parse_args(["--workers", "2"]).workers == 2
    with pytest.raises(SystemExit):
        _parse_args(["--workers", "0"])


def check_mesh(mesh, data, magnet):
    arrays = {k: read_view(data, v) for k, v in mesh.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    points = arrays["positions"]
    assert points.ndim == 2 and points.shape[1] == 3
    assert arrays["normals"].shape == points.shape
    idx = arrays["indices"]
    assert idx.dtype == "<u4" and idx.shape[1] == 3 and idx.max() < len(points)
    if magnet:
        for name in ("r_mm", "theta_deg", "z_mm", "dist_to_surface_um"):
            assert arrays[name].shape == (len(points),)
        assert arrays["dist_to_surface_um"].min() >= 0
        np.testing.assert_allclose(arrays["r_mm"], np.hypot(points[:, 0], points[:, 1]), rtol=2e-7)
    return len(points)


@pytest.mark.parametrize(
    "path",
    sorted(BUNDLES.glob("*/manifest.json")),
    ids=lambda p: p.parent.name if isinstance(p, Path) else None,
)
def test_published_bundle(path):
    data = (path.parent / "bundle.bin").read_bytes()
    m = json.loads(path.read_text())
    radial = m["benchmark_id"] == gl.ID
    assert m["schema_version"] == "1.0.0" and m["benchmark_id"] == path.parent.name
    assert m["evidence_class"] == "modeled_design_prior"
    assert "J_descending(-Hk90, T, H_perp) = 0.9 J_r(T)" in m["knee_definition"]
    assert m["topology"] == ("radial_flux" if radial else "axial_flux")
    assert m["bundle_bytes"] == check_size(data)
    cell_counts = m["geometry_meta"]["cell_counts"]
    assert set(cell_counts) == set(CONDITIONS)
    assert all(CELL_RANGE[0] <= n <= CELL_RANGE[1] for n in cell_counts.values())
    assert set(m["grades"]) == set(GRADE_LABELS) and set(m["conditions"]) == set(CONDITIONS)
    assert set(m["meshes"]) == {*MAGNET_MESHES, "rotor_back_iron", "stator_shell", "air_gap_surface"}
    counts = {k: check_mesh(v, data, k in MAGNET_MESHES) for k, v in m["meshes"].items()}
    for v in m["conditions"]["finished"]["mesh_overrides"].values():
        check_mesh(v, data, False)
    assert set(m["states"]) == {
        f"{g}__{c}__{i}" for g in GRADE_LABELS for c in CONDITIONS for i in range(8)
    }
    assert m["color_scale"]["zero_contour_kAm"] == 0
    for key, state in m["states"].items():
        s = state["summary"]
        grade, condition, index = key.split("__")
        frame = m["frames"][int(index)]
        assert s["time_ms"] == frame["time_ms"]
        assert s["temp_mean_C"] == pytest.approx(frame["target_C"], abs=0.01)
        assert s["temp_min_C"] <= s["temp_mean_C"] + 1e-6 <= s["temp_max_C"] + 2e-6
        assert s["B1_gap_T"] > 0 and s["B_peak_gap_T"] > 0
        assert 0 <= s["B1_quadrature_change_T"] < (2e-3 if radial else 2e-4) * s["B1_gap_T"]
        assert 0 <= s["vol_frac_demag_pct"] <= 100
        assert s["perm_cold_return_loss_pct"] == pytest.approx(
            100 * (1 - s["cold_return_B1_T"] / s["cold_baseline_B1_T"])
        )
        assert s["i2r_delta_vs_cold_pct"] == pytest.approx(
            100 * ((s["cold_baseline_B1_T"] / s["B1_gap_T"]) ** 2 - 1)
        )
        assert set(state["fields"]) == set(MAGNET_MESHES)
        for name, fields in state["fields"].items():
            assert set(fields) == set(FIELD_NAMES)
            values = {k: read_view(data, v) for k, v in fields.items()}
            assert all(v.shape == (counts[name],) and np.isfinite(v).all() for v in values.values())
            np.testing.assert_array_equal(
                values["margin_kAm"], values["Hk90_kAm"] - values["H_rev_axial_kAm"]
            )
            assert np.all((values["f_sw"] >= 0) & (values["f_sw"] <= 1))
            assert np.all((values["Pc"] >= 0) & (values["Pc"] <= 15))
        assert {p["id"] for p in state["preset_probes"]} == {"worst_corner", "ground_skin", "magnet_core"}
        for probe in state["preset_probes"]:
            assert 0 <= probe["vertex_index"] < counts[probe["mesh"]]
            assert set(probe["snapshot"]) == set(FIELD_NAMES)
            for k, v in probe["snapshot"].items():
                assert np.float32(v) == read_view(data, state["fields"][probe["mesh"]][k])[probe["vertex_index"]]
        lines = {k: read_view(data, v) for k, v in state["streamlines"].items()}
        offsets = lines["offsets"].astype(np.int64)
        xyz, strength = lines["positions"], lines["B_mag_T"]
        assert offsets[0] == 0 and offsets[-1] == len(xyz) == len(strength)
        assert 40 <= len(offsets) - 1 <= 75 and np.all(np.diff(offsets) >= 2)
        assert xyz.shape == (len(strength), 3) and np.isfinite(xyz).all()
        assert np.isfinite(strength).all() and np.all(strength > 0)
        for a, b in zip(offsets, offsets[1:]):
            assert np.all(np.linalg.norm(np.diff(xyz[a:b], axis=0), axis=1) > 0)
            assert np.max(np.ptp(xyz[a:b], axis=0)) > 1.0

    def summary(g, c, i):
        return m["states"][f"{g}__{c}__{i}"]["summary"]

    hot = 0 if radial else 2
    for g in GRADE_LABELS:
        assert summary(g, "finished", hot)["B1_gap_T"] < summary(g, "bulk", hot)["B1_gap_T"]
    for c in CONDITIONS:
        n52, n49 = (summary(g, c, hot) for g in GRADE_LABELS)
        assert n52["min_margin_kAm"] + 5 < n49["min_margin_kAm"]
        assert n52["perm_cold_return_loss_pct"] > n49["perm_cold_return_loss_pct"] + 0.1
        if not radial:
            for g in GRADE_LABELS:
                assert np.all(np.diff([summary(g, c, i)["H_opp_q95_kAm"] for i in [2, 3, 4]]) > 0)
    if radial:
        assert m["fault_comparison"]["within_expected_regime"]


def test_firewall_detects_unseparated_binary_and_mixed_case(tmp_path, monkeypatch):
    import hashlib
    from viewer_pipeline import firewall

    word = b"test token"
    monkeypatch.setattr(firewall, "FINGERPRINTS", [(len(word), hashlib.sha256(word).hexdigest())])
    path = tmp_path / "sample.bin"
    path.write_bytes(b"\xffprefixTEST TOKENsuffix\x00")
    with pytest.raises(ValueError, match="byte 7"):
        check_tree(tmp_path)
    path.write_bytes(b"\xffprefixTEST-TOKENsuffix\x00")
    check_tree(tmp_path)


def test_numeric_firewall_distinguishes_dimensions_from_solved_fields(tmp_path):
    from viewer_pipeline.firewall import NUMERIC_METADATA

    dimension = ".".join(("3", "64"))
    source = tmp_path / "geometry.ts"
    source.write_text(f"const limits = [54{dimension}, {dimension}12];")
    check_tree(tmp_path)
    source.write_text(f"const gap = {dimension};")
    with pytest.raises(ValueError, match="Restricted numeric token"):
        check_tree(tmp_path)
    source.unlink()

    path = tmp_path / "manifest.json"
    values = {"low": float(dimension), "high": float("54" + dimension)}
    solved = {"states": {"frame": {"summary": values, "preset_probes": [{"snapshot": values}]}},
              "bundle_bytes": values}
    path.write_text(json.dumps(solved))
    check_tree(tmp_path)
    for key in NUMERIC_METADATA:
        path.write_text(json.dumps({**solved, key: values}))
        with pytest.raises(ValueError, match=key):
            check_tree(tmp_path)


def test_short_identifier_boundaries_in_names_source_and_manifest(tmp_path):
    token = "E" + "cM"
    source = tmp_path / f"pre{token}_post.py"
    source.write_text(f"pre{token} {token}1 _{token} {token}_post")
    check_tree(tmp_path)
    source.write_text(f"({token})")
    with pytest.raises(ValueError, match="Restricted substring"):
        check_tree(tmp_path)
    source.unlink()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"states": {"output": {"label": token}}}))
    with pytest.raises(ValueError, match="Restricted substring"):
        check_tree(tmp_path)
    path.write_text(json.dumps({"states": {"label": "\n" + token}}).replace(token[0], r"\u0045"))
    with pytest.raises(ValueError, match="Restricted substring"):
        check_tree(tmp_path)
    path.unlink()
    (tmp_path / f"part-{token}.bin").touch()
    with pytest.raises(ValueError, match="Restricted substring"):
        check_tree(tmp_path)


@pytest.mark.parametrize("filename,content,blocked", [
    ("manifest.json", b'{"label":"QzX"}', True),
    ("model.py", b'# legacy byte \xff and qZx', True),
    ("notes.other", "Unicode note \u2014 QzX".encode(), True),
    ("notes.md", b"prefixZ9X8suffix", True),
    ("part-QzX.bin", b"\xff", True),
    ("numeric.bin", b"QzX", False),  # Even an all-ASCII numeric buffer has binary policy.
    ("numeric.blob", b"\xffQzX", False),
    ("numeric.blob", b"\xffprefixPuBlIcSuffix", True),
    ("numeric.bin", b"\x80prefixPuBlIcSuffix", True),
])
def test_firewall_applies_length_cutoff_only_to_binary_contents(tmp_path, monkeypatch, filename, content, blocked):
    import hashlib
    from viewer_pipeline import firewall

    words = [b"qzx", b"z9x8", b"public"]
    monkeypatch.setattr(firewall, "FINGERPRINTS", [(len(w), hashlib.sha256(w).hexdigest()) for w in words])
    (tmp_path / filename).write_bytes(content)
    if blocked:
        with pytest.raises(ValueError, match="Restricted substring"):
            check_tree(tmp_path)
    else:
        check_tree(tmp_path)


def test_stage_float32_buffer_with_short_match_and_report_sizes(tmp_path, monkeypatch, capsys):
    import hashlib
    from viewer_pipeline import build_bundles, firewall

    monkeypatch.setattr(firewall, "FINGERPRINTS", [(3, hashlib.sha256(b"qzx").hexdigest())])
    monkeypatch.setattr(build_bundles, "perf_counter", lambda: 12.5)
    payload = b"\x00\x80QzX\x00\x00\x00"  # Short ASCII match spans two finite float32 values.
    buffer = BinaryBuffer()
    buffer.add(np.frombuffer(payload, dtype="<f4"), "float32")
    build_bundles._stage_bundle(tmp_path, {"benchmark_id": "fixture"}, buffer, 10.0)
    assert (tmp_path / "fixture" / "bundle.bin").read_bytes() == payload
    manifest = json.loads((tmp_path / "fixture" / "manifest.json").read_text())
    sizes = check_size(payload)
    assert manifest["bundle_bytes"] == sizes
    assert manifest["build_seconds"] == 2.5
    assert capsys.readouterr().out.strip() == (
        f"fixture staged: bundle_bytes raw={sizes['raw']} gzip={sizes['gzip']} build_seconds=2.50"
    )


def test_control_decomposition_and_torque_reference():
    from viewer_pipeline.build_bundles import finish_metrics

    # Algebraic fixture for the summary reducer; no field data are serialized.
    states = {}
    controls = {}
    for grade in GRADE_LABELS:
        for condition in CONDITIONS:
            for i in range(8):
                baseline = 1.0 if grade == "n52_catalog" else 0.98
                b1 = baseline - 0.01 * i - (0.03 if condition == "finished" else 0.0)
                states[f"{grade}__{condition}__{i}"] = {
                    "summary": dict(B1_gap_T=b1, H_opp_q95_kAm=i, min_margin_kAm=-i)
                }
        for i in (2, 4):
            controls[grade, i] = states[f"{grade}__bulk__{i}"]["summary"]["B1_gap_T"] - 0.02
    manifest = dict(states=states, topology="axial_flux", _margin_max=10.0)
    finish_metrics(manifest, controls, {})
    hot = states["n52_catalog__finished__2"]["summary"]
    bulk = states["n52_catalog__bulk__2"]["summary"]
    assert hot["i2r_winding_heat_delta_pct"] == pytest.approx(0)
    assert hot["coating_bondline_B1_loss_pct"] == pytest.approx(100 * 0.02 / bulk["B1_gap_T"])
    assert hot["grinding_damage_B1_loss_pct"] == pytest.approx(100 * 0.01 / bulk["B1_gap_T"])
    assert hot["perm_cold_return_loss_pct"] == pytest.approx(100 * 0.07 / 0.97)


def test_surface_depth_and_probe_encoding():
    from viewer_pipeline.pyvista_export import pack_fields, radial_face_distance

    # The symmetry plane cuts through the middle of a physical magnet.
    np.testing.assert_allclose(
        radial_face_distance(np.array([[41.5, 0, 0], [41.5, 0, 5], [41, 0, 0]])), [0.5, 0, 0], atol=1e-12
    )

    class Mesh(dict):
        points = np.array([[41.0, 0.0, 0.0], [41.5, 0.0, 0.0], [42.0, 0.0, 0.0]])

    class Sampler:
        def locate(self, points):
            return np.arange(len(points))

    meshes = {k: Mesh(dist_to_surface_um=np.array([0.0, 500.0, 0.0])) for k in MAGNET_MESHES}
    arrays = {k: np.array([2.171, 1.208, 0.943]) for k in FIELD_NAMES}
    arrays["Hk90_kAm"] = np.array([1.71, 2.392, 2.045])
    buf = BinaryBuffer()
    fields, probes = pack_fields(buf, meshes, Sampler(), arrays, 0.0, 60.0)
    assert {p["id"]: p["vertex_index"] for p in probes} == {
        "ground_skin": 0,
        "magnet_core": 1,
        "worst_corner": 0,
    }
    for p in probes:
        field = {k: read_view(buf.data, v) for k, v in fields[p["mesh"]].items()}
        np.testing.assert_array_equal(field["margin_kAm"], field["Hk90_kAm"] - field["H_rev_axial_kAm"])
        assert all(np.float32(p["snapshot"][k]) == v[p["vertex_index"]] for k, v in field.items())
        assert all(p["snapshot"][k] == float(str(v[p["vertex_index"]])) for k, v in field.items())


def test_decimated_float32_cad_coordinates_and_depth_guard():
    from types import SimpleNamespace
    from viewer_pipeline.pyvista_export import axial_face_distance, checked_depth_um

    points = np.array([[45, 1, 2], [47, 1, 2.75]], dtype=np.float32)
    received = []

    def vector(*coords):
        received.append(coords)
        return coords if all(type(c) is float for c in coords) else (0, 0, 0)

    boundary = SimpleNamespace(distance_to=lambda p: abs(p[2] - 2))
    depth = axial_face_distance(points, boundary, vector)
    assert received == [(45.0, 1.0, 2.0), (47.0, 1.0, 2.75)]
    assert all(type(c) is float for vertex in received for c in vertex)
    np.testing.assert_allclose(checked_depth_um(depth, 2.0, "cutaway"), [0, 750])
    for bad in ([40.0, 40.0], [0.0, 2.0], [-0.001, 0.3], [0.0, np.inf], [np.nan], []):
        with pytest.raises(ValueError, match="machined face"):
            checked_depth_um(bad, 2.0, "exterior")


def test_easy_axis_split_cancels_at_every_p2_gradient_vertex():
    from magnet_benchmarks.curves import MU0
    from viewer_pipeline.fem import physical_flux, tangent_flux

    axis = np.array([0.6, 0.0, 0.8])
    direction = np.sqrt(19.0) * axis
    hs = np.array([2.0, 3.0, 5.0]) * 1000
    gradients = np.array([[3, 4, 5], [5, -9, 8], [8, 4, -2], [-1, 5, 12]]) * 1.0e4
    polarization = 0.73 * axis
    fields = hs - gradients
    flux = physical_flux(fields, 1.0, polarization)
    np.testing.assert_allclose(flux, MU0 * fields + polarization)
    for h, b in zip(fields, flux):

        def split(v):
            return tangent_flux(direction, v, np.dot)

        effective_source = hs + polarization / MU0 + split(hs - h)
        computed = MU0 * (effective_source - (hs - h) - split(hs - h))
        np.testing.assert_allclose(computed, b, rtol=1e-13)
        assert np.dot(h, split(h)) >= 0
    # Other materials retain their physical chord permeability during export.
    np.testing.assert_allclose(physical_flux(fields, 125.0, 0.0), 125.0 * MU0 * fields)


@pytest.mark.parametrize("transverse", [0.0, 100_000.0])
def test_n52_cliff_iteration_contracts_to_public_curve_root(transverse):
    from scipy.optimize import brentq
    from magnet_benchmarks.curves import MU0
    from viewer_pipeline.fem import magnet_susceptibility, polarization, tangent_flux

    model = grade_model("n52_catalog")
    N = 0.45
    ht, temp = np.array([transverse]), np.array([105.0])

    def plain(h):
        return -N * model.J_descending(h, 105.0, transverse) / MU0

    root = brentq(lambda h: h - plain(h), -700_000.0, 0.0)
    assert abs(plain(root + 100) - plain(root - 100)) / 200 > 1.0
    for initial in (root + 3000.0, 0.0):
        hp = np.array([initial])
        last_hp = last_j = None
        for i in range(20):
            j = polarization(model, temp, hp, ht)
            chi = magnet_susceptibility(model, temp, hp, ht, j, None, last_hp, last_j)
            direction = np.sqrt(chi)
            correction = tangent_flux(direction, hp, np.dot)
            new_hp = (-N * j / MU0 + N * correction) / (1 + N * chi)
            if initial != 0.0:
                assert abs(new_hp[0] - root) < abs(hp[0] - root)
            last_hp, last_j, hp = hp, j, new_hp
            if abs(hp[0] - root) < 1e-4:
                break
        assert abs(hp[0] - root) < 1e-4
        assert i < 16


def test_coupled_transverse_and_steel_cycle_uses_raw_residual(monkeypatch):
    """Exercise the production nonlinear loop with a single synthetic potential mode."""
    import sys
    from types import SimpleNamespace
    from magnet_benchmarks.curves import MU0
    from viewer_pipeline import fem

    model = grade_model("n52_catalog")
    temp = np.array([105.0])
    reference_j = model.J_descending(-285_000.0, 105.0, 110_000.0)
    reference_mu = fem.steel_mu(3000.0, "M19")

    def function(size):
        return SimpleNamespace(x=SimpleNamespace(array=np.zeros(size), scatter_forward=lambda: None))

    # Substitute only FEM storage, gradient evaluation and the linear subproblem.
    fem_stub = SimpleNamespace(Function=lambda _: function(24))
    monkeypatch.setitem(sys.modules, "dolfinx", SimpleNamespace(fem=fem_stub))
    monkeypatch.setattr(fem, "assign", np.copyto)
    case = fem.FieldProblem.__new__(fem.FieldProblem)
    case.radial = True
    case.steel = np.array([False, True])
    case.previous_log_mu = np.log([reference_mu])
    case.boundary_value = SimpleNamespace(interpolate=lambda _: None)
    case.constraint = SimpleNamespace(homogenize=lambda _: None)
    case.flux_space = SimpleNamespace(dofmap=SimpleNamespace(list=np.arange(8).reshape(2, 4)))
    case.lagged_phi = function(1)
    case.source, case.direction, case.mu = np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2)
    potential = function(1)
    raw_steps = []
    hs = np.array([[-285_000., 110_000., 0.], [3000., 0., 0.]])
    gradient_mode = np.array([[-0.05, 1., 0.], [0.05, 0., 0.]])

    def field(source):
        h = source + potential.x.array[0] * gradient_mode
        return np.repeat(h[:, None, :], 4, axis=1)

    def linear_solve():
        old = case.lagged_phi.x.array[0]
        # Near a switching corner, the transverse response feeds back on the
        # potential through the magnet polarization and the tooth permeability.
        hp, ht, _ = field(hs)[0, 0]
        j = MU0 * case.source[0, 0] - MU0 * hs[0, 0]
        assert j == pytest.approx(model.J_descending(hp, 105.0, ht), abs=1e-12)
        drive = (j - reference_j) / 0.005 + 2.0 * (case.mu[1] / reference_mu - 1.0)
        tangent = (gradient_mode[0, 0] * case.direction[0, 0]) ** 2
        raw = (2000.0 * np.tanh(drive) + tangent * old) / (1.0 + tangent)
        potential.x.array[0] = raw
        raw_steps.append((old, raw))

    case._field = field
    case.linear = SimpleNamespace(
        u=potential, solve=linear_solve, solver=SimpleNamespace(getIterationNumber=lambda: 1)
    )
    args = (model, ~case.steel, np.array([[1., 0., 0.]]), temp, hs)
    potential.x.array[:] = 1500.0
    with monkeypatch.context() as undamped:
        undamped.setattr(fem, "_relaxation_weight", lambda *_: 1.0)
        with pytest.raises(RuntimeError, match="Nonlinear FEM failed"):
            case.solve(*args)
    tail = np.array(raw_steps[-8:])[:, 1]
    assert np.all(tail[1:] * tail[:-1] < 0)
    assert np.min(abs(tail)) > 1000
    np.testing.assert_allclose(tail[2:], tail[:-2], atol=0.1, rtol=0)

    raw_steps.clear()
    potential.x.array[:] = 1500.0
    result = case.solve(*args)
    assert any(old != last_raw for (_, last_raw), (old, _) in zip(raw_steps, raw_steps[1:]))
    old, raw = raw_steps[-1]
    assert potential.x.array[0] == raw
    assert abs(raw) < 50  # The known coupled fixed point is zero.
    old_h, new_h = (hs + amplitude * gradient_mode for amplitude in (old, raw))
    delta_j = abs(
        model.J_descending(new_h[0, 0], 105.0, new_h[0, 1])
        - model.J_descending(old_h[0, 0], 105.0, old_h[0, 1])
    )
    delta_h = np.linalg.norm(new_h[0] - old_h[0])
    split = MU0 * case.direction[0, 0] ** 2 * abs(new_h[0, 0] - old_h[0, 0])
    steel = abs(np.log(fem.steel_mu(np.linalg.norm(new_h[1]), "M19") / case.mu[1]))
    residual = max(steel, delta_j, MU0 * delta_h, split)
    assert result["constitutive_residual"] == pytest.approx(residual)
    assert residual < 2e-4


def test_gl80_bulk_frame_two_on_fem_image(tmp_path):
    pytest.importorskip("dolfinx")
    from viewer_pipeline.build_bundles import Case

    case = Case(gl, "bulk", tmp_path)
    model = grade_model("n52_catalog")
    for frame in gl.FRAMES[:3]:
        _, solution = case.solve(model, frame)
        assert solution["constitutive_residual"] < 2e-4


def test_gl80_conformal_wedges_and_radial_layers():
    from types import SimpleNamespace

    wedges = []

    def ring(name, ri, ro, z, height, *span):
        if name == "ring":
            wedges.append((ri, ro, *span))

    gl.build(SimpleNamespace(ring=ring, enclosure=lambda *args: None), 0.1)
    edges = gl.ring_edges_deg()
    widths = np.diff(edges)
    assert len(widths) == 64
    assert widths.min() == pytest.approx(gl.PITCH / 48)
    assert np.count_nonzero(widths < 0.2) == 21
    for left, right in zip(edges, edges[1:]):
        assert [w[:2] for w in wedges if w[2:] == (left, right)] == [(41.0, 41.5), (41.5, 42.0)]
    for frame in gl.FRAMES:
        near_left = gl.pole(edges[:-1] + 1e-6, frame["rotor_angle_deg"])
        near_right = gl.pole(edges[1:] - 1e-6, frame["rotor_angle_deg"])
        np.testing.assert_array_equal(near_left, near_right)
        assert np.sum(widths[near_left[0]]) == pytest.approx(7 * gl.ARC)


@pytest.mark.parametrize("spec", [arc, gl], ids=[arc.ID, gl.ID])
def test_peak_on_fem_image(spec, tmp_path):
    """Run the two reported real failure paths when the image stack is installed."""
    pytest.importorskip("dolfinx")
    from magnet_benchmarks.curves import MU0
    from viewer_pipeline.build_bundles import Case, material_region
    from viewer_pipeline.pyvista_export import gap_metrics, geometry_views

    case = Case(spec, "bulk", tmp_path)
    assert CELL_RANGE[0] <= case.grid.n_cells <= CELL_RANGE[1]
    if spec is arc:
        views = geometry_views(case.grid, case.tags, case.initial_mask, False, tmp_path)
        for key in MAGNET_MESHES:
            depth = views[key]["dist_to_surface_um"]
            assert 0 <= depth.min() <= 15 and depth.max() < 2000
    frame = spec.FRAMES[4]
    ksp = case.em.linear.solver
    assert ksp.getInitialGuessNonzero()
    assert ksp.getPC().getType() == "hypre"
    mask, solution = case.solve(grade_model("n52_catalog"), frame)
    assert ksp.handle == case.em.linear.solver.handle
    mesh = case.em.mesh
    xyz = mesh.geometry.x[mesh.geometry.dofmap[mask]]
    if spec is arc:
        assert np.ptp(xyz[:, :, 2], axis=1).max() <= 0.002 / 3 + 1e-8
    else:
        # The first-order tetra boundary facets approximate the radius by chords.
        assert np.ptp(np.hypot(xyz[:, :, 0], xyz[:, :, 1]), axis=1).max() <= 0.00051
    gap = gap_metrics(solution["B"], case.radial)
    assert gap["B1_gap_T"] > 0
    assert gap["B1_quadrature_change_T"] < (2e-3 if case.radial else 2e-4) * gap["B1_gap_T"]
    _, axis = material_region(spec, case.em.xyz, case.tags, frame["rotor_angle_deg"])
    b = solution["B"].eval(case.em.xyz[mask], np.flatnonzero(mask).astype(np.int32))
    np.testing.assert_allclose(b, MU0 * solution["H"][mask] + solution["J"][:, None] * axis, atol=1e-9)
    assert solution["delta_J_T"] < 2e-4
    assert MU0 * solution["delta_H_A_m"] < 2e-4
    assert solution["split_residual_T"] < 2e-4


def test_mesher_adjusts_from_observed_counts_and_rejects_oversize(monkeypatch):
    from unittest.mock import Mock
    from viewer_pipeline import mesh

    gmsh = Mock()
    pairing = Mock()
    monkeypatch.setattr(mesh, "_pair_periodic", pairing)
    mesher = gmsh.model.mesh
    mesher.getElements.side_effect = [
        ([], [range(25_000), range(23_000)], []),
        ([], [range(11_000), range(8_000)], []),
    ]
    mesh._generate_to_budget(gmsh, 60.0)
    scales = [call.args[1] for call in gmsh.option.setNumber.call_args_list]
    assert scales[0] == 1.0 and scales[1] > scales[0]
    assert mesher.generate.call_count == pairing.call_count == 2
    mesher.clear.assert_called_once_with()

    mesher.getElements.side_effect = None
    mesher.getElements.return_value = ([], [range(47_000)], [])
    with pytest.raises(RuntimeError, match="47000 cells"):
        mesh._generate_to_budget(gmsh, 60.0)
