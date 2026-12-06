"""Build with python -m viewer_pipeline.build_bundles in the public FEM image."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager
from importlib.metadata import version
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "viewer_pipeline"

import numpy as np

from magnet_benchmarks.curves import MU0
from . import fem, gl80_solver, thin_arc_solver
from . import pyvista_export as export
from .materials import CONDITIONS, GRADE_LABELS, axial_knee_at_perp_kAm, grade_model, make_part_model
from .firewall import check_tree
from .mesh import TAGS, make_mesh
from .schema import BinaryBuffer, MAGNET_MESHES, check_size, read_view

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "viewer/public/bundles"
BENCHMARKS = {spec.ID: spec for spec in (thin_arc_solver, gl80_solver)}


def quantile(x, weights, q):
    order = np.argsort(x)
    return float(np.interp(q, (np.cumsum(weights[order]) - 0.5 * weights[order]) / weights.sum(), x[order]))


def material_region(spec, xyz, tags, angle):
    if spec.ID == thin_arc_solver.ID:
        mask = tags == TAGS["magnet"]
        axis = np.zeros((mask.sum(), 3))
        axis[:, 2] = 1
    else:
        theta = np.arctan2(xyz[:, 1], xyz[:, 0])
        pole, sign = spec.pole(np.rad2deg(theta), angle)
        mask = (tags == TAGS["ring"]) & pole
        axis = np.column_stack([np.cos(theta[mask]), np.sin(theta[mask]), np.zeros(mask.sum())])
        axis *= sign[mask, None]
    return mask, axis


def state_arrays(model, solution):
    hp, ht, temp = (solution[k] for k in ("hp", "ht", "temp"))
    reverse = np.maximum(-hp, 0)
    angle = np.rad2deg(np.arctan2(ht, reverse))
    knee = axial_knee_at_perp_kAm(model, temp, ht / 1000)
    pc = np.divide(-(MU0 * hp + solution["J"]), MU0 * hp, out=np.full(hp.shape, 15.0), where=hp != 0)
    arrays = dict(
        temp_C=temp,
        H_rev_axial_kAm=reverse / 1000,
        H_perp_kAm=ht / 1000,
        Pc=np.clip(pc, 0, 15),
        Hk90_kAm=knee,
        margin_kAm=knee - reverse / 1000,
        f_sw=solution["f_sw"],
    )
    return arrays, angle


def state_summary(arrays, angle, frame, weights, condition, radial):
    temp, margin, opp = (arrays[k] for k in ("temp_C", "margin_kAm", "H_rev_axial_kAm"))
    finish = CONDITIONS[condition]
    reverse_cells = opp > 10.0  # kA/m
    if not reverse_cells.any():
        reverse_cells = slice(None)
    stats = dict(
        time_ms=frame["time_ms"],
        label=frame["label"],
        rotor_angle_deg=frame["rotor_angle_deg"],
        temp_mean_C=float(np.average(temp, weights=weights)),
        temp_min_C=float(temp.min()),
        temp_max_C=float(temp.max()),
        H_opp_q95_kAm=quantile(opp, weights, 0.95),
        H_opp_q99_kAm=quantile(opp, weights, 0.99),
        H_perp_q95_kAm=quantile(arrays["H_perp_kAm"], weights, 0.95),
        obliquity_q95_deg=quantile(angle[reverse_cells], weights[reverse_cells], 0.95),
        min_margin_kAm=float(margin.min()),
        q05_margin_kAm=quantile(margin, weights, 0.05),
        vol_frac_demag_pct=float(100 * np.average(margin < 0, weights=weights)),
        grinding_damage_um=finish["skin_um"],
        coating_um=finish["coating_um"],
        bondline_mm=finish["bondline_mm"],
    )
    if radial:
        stats["phase_current_peak_A"] = frame["phase_peak_current_A"]
        stats["published_2d_q99_kAm"] = frame["H_reverse_q99_kAm"]
    else:
        stats["external_field_kAm"] = frame["external_field_kAm"]
    return stats


class Case:
    def __init__(self, spec, condition, stage):
        self.spec = spec
        self.radial = spec.ID == gl80_solver.ID
        mesh, tags, self.area, self.volume = make_mesh(spec, CONDITIONS[condition]["bondline_mm"], stage)
        self.tags = np.zeros(len(fem.cells(mesh)), dtype=int)
        self.tags[tags.indices] = tags.values
        if not self.tags.all():
            raise ValueError("Untagged cells")
        self.sector = spec.GEOMETRY["sector_deg"]
        self.em = fem.FieldProblem(mesh, self.tags, self.sector, self.radial)
        self.grid = export.tet_grid(mesh)
        self.initial_mask, _ = material_region(spec, self.em.xyz, self.tags, 0.0)
        self.thermal = {}
        self.sources = {}
        self.unit_mean = {}

    def inputs(self, frame, target=None):
        angle = frame["rotor_angle_deg"]
        mask, axis = material_region(self.spec, self.em.xyz, self.tags, angle)
        if angle not in self.thermal:
            tags = self.tags.copy()
            tags[tags == TAGS["ring"]] = TAGS["air"]
            tags[mask] = TAGS["magnet"]
            response = fem.thermal_response(self.em.mesh, tags, self.radial, self.sector)[mask]
            self.unit_mean[angle] = float(np.average(response, weights=self.em.weights[mask]))
            if self.unit_mean[angle] <= 0:
                raise ValueError("Unit heating produced a nonpositive magnet temperature rise")
            self.thermal[angle] = response / self.unit_mean[angle]
        target = frame["target_C"] if target is None else target
        temp = (40 + (target - 40) * self.thermal[angle]) if target != 20 else np.full(mask.sum(), 20.0)
        if angle not in self.sources:
            self.sources[angle] = (
                fem.coil_source(self.em.mesh, self.tags, frame["ampere_turns_abc"])
                if self.radial
                else np.zeros_like(self.em.xyz)
            )
        return mask, axis, temp, self.sources[angle]

    def solve(self, model, frame, peak=None, target=None):
        mask, axis, temp, hs = self.inputs(frame, target)
        history = None
        if peak is not None:
            old_angle, sampler, excursion = peak
            points = export.in_sector(
                self.em.xyz[mask] * 1000, old_angle - frame["rotor_angle_deg"], self.sector
            )
            idx = sampler.locate(points) if self.radial else slice(None)
            history = fem.Excursion(
                excursion.temperature[idx], excursion.parallel[idx], excursion.transverse[idx]
            )
        solution = self.em.solve(model, mask, axis, temp, hs, frame.get("external_field_kAm", 0.0), history)
        target_temp = frame["target_C"] if target is None else target
        load = 0.0 if target_temp == 20 else (target_temp - 40.0) / self.unit_mean[frame["rotor_angle_deg"]]
        solution["thermal_load"] = load
        return mask, solution


def _magnet_vertices(meshes, buffer):
    return {
        f"{name}.{key}": read_view(buffer.data, meshes[name][key]).copy()
        for name in MAGNET_MESHES
        for key in ("positions", "dist_to_surface_um")
    }


def _pack_geometry(case, condition, work, buffer):
    if condition == "bulk":
        meshes = export.geometry_views(case.grid, case.tags, case.initial_mask, case.radial, Path(work))
        return {k: export.pack_mesh(buffer, v, k in MAGNET_MESHES) for k, v in meshes.items()}, meshes
    iron = export.simplify(export.surface(case.grid.extract_cells(case.tags == TAGS["rotor"])), 650)
    return {"rotor_back_iron": export.pack_mesh(buffer, iron, False)}, None


def _display_from_vertices(vertices):
    import pyvista as pv

    display = {}
    for name in MAGNET_MESHES:
        poly = pv.PolyData(vertices[f"{name}.positions"])
        poly["dist_to_surface_um"] = vertices[f"{name}.dist_to_surface_um"]
        display[name] = poly
    return display


def build_condition(
    spec, condition, stage, manifest, buffer, controls, cold, *, vertices=None, publish_vertices=None
):
    case = Case(spec, condition, stage)
    dofs = case.em.V.dofmap.index_map.size_global
    print(f"{spec.ID}/{condition}: {case.grid.n_cells:,} tetrahedra, {dofs:,} P2 DOFs", flush=True)
    geometry, display = _pack_geometry(case, condition, stage, buffer)
    if condition == "bulk":
        manifest["meshes"] = geometry
        if publish_vertices is not None:
            publish_vertices(_magnet_vertices(geometry, buffer))
    else:
        manifest["conditions"][condition]["mesh_overrides"] = geometry
        if vertices is None:
            vertices = _magnet_vertices(manifest["meshes"], buffer)
        display = _display_from_vertices(vertices)
    manifest["geometry_meta"]["cell_counts"][condition] = case.grid.n_cells
    for grade in GRADE_LABELS:
        _solve_grade(case, spec, condition, grade, display, manifest, buffer, controls, cold)


def _solve_grade(case, spec, condition, grade, display, manifest, buffer, controls, cold):
    radial = case.radial
    parent = grade_model(grade)
    thickness = 0.001 if radial else 0.002
    model = make_part_model(parent, condition, thickness, case.area, case.volume)
    peak = None
    for i, frame in enumerate(spec.FRAMES):
        started = perf_counter()
        branch = peak if i >= (6 if radial else 5) else None
        mask, solution = case.solve(model, frame, branch)
        solve_seconds = perf_counter() - started
        sampler = export.MaterialSampler(case.grid, mask)
        if i == 4:
            peak = (
                frame["rotor_angle_deg"],
                sampler,
                fem.Excursion(solution["temp"], solution["hp"], solution["ht"]),
            )
        arrays, angle = state_arrays(model, solution)
        manifest["_margin_max"] = max(manifest["_margin_max"], float(arrays["margin_kAm"].max()))
        summary = state_summary(arrays, angle, frame, case.em.weights[mask], condition, radial)
        summary.update(
            export.gap_metrics(solution["B"], radial),
            iterations=solution["iterations"],
            constitutive_residual=solution["constitutive_residual"],
        )
        load_key = "stator_heat_source_W_m3" if radial else "gap_face_heat_flux_W_m2"
        summary[load_key] = solution["thermal_load"]
        fields, probes = export.pack_fields(
            buffer, display, sampler, arrays, frame["rotor_angle_deg"], case.sector
        )
        lines = export.pack_streamlines(
            buffer, case.grid, solution["B"], case.em.weights, mask, radial, frame["rotor_angle_deg"]
        )
        manifest["states"][f"{grade}__{condition}__{i}"] = dict(
            summary=summary, fields=fields, preset_probes=probes, streamlines=lines
        )
        print(
            f"{spec.ID}/{grade}/{condition} frame {i}: wall={perf_counter() - started:.2f}s solve={solve_seconds:.2f}s "
            f"B1_gap_T={summary['B1_gap_T']:.5f} min_margin_kAm={summary['min_margin_kAm']:.2f} "
            f"H_opp_q99_kAm={summary['H_opp_q99_kAm']:.2f} "
            f"nonlinear_iters={solution['iterations']} KSP_iters={solution['krylov_iterations']}",
            flush=True,
        )
    if radial:
        # Match the mechanical pose and applied currents for both cold solves.
        frame = spec.FRAMES[0]
        cold[grade, condition] = [
            export.gap_metrics(case.solve(model, frame, h, target=20.0)[1]["B"], True)["B1_gap_T"]
            for h in (None, peak)
        ]
    if condition == "finished":
        control = make_part_model(parent, "coat_only", thickness, case.area, case.volume)
        for i in (0, 4) if radial else (2, 4):
            _, solution = case.solve(control, spec.FRAMES[i])
            controls[grade, i] = export.gap_metrics(solution["B"], radial)["B1_gap_T"]


def _condition_worker(benchmark, condition, stage, manifest, vertex_file):
    def publish_vertices(vertices):
        pending = vertex_file.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez(stream, **vertices)
        pending.replace(vertex_file)

    vertices = None
    if condition == "finished":
        with np.load(vertex_file, allow_pickle=False) as archive:
            vertices = dict(archive)
    buffer = BinaryBuffer()
    controls, cold = {}, {}
    # The axial CAD mesher writes a fixed BREP filename in its working directory.
    with TemporaryDirectory(dir=stage, prefix=f"{condition}-") as work:
        build_condition(
            BENCHMARKS[benchmark], condition, work, manifest, buffer, controls, cold,
            vertices=vertices, publish_vertices=publish_vertices if condition == "bulk" else None,
        )
    return manifest, buffer, controls, cold


@contextmanager
def _worker_pool(workers):
    # Spawned interpreters inherit this before importing NumPy or the FEM stack.
    previous = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            yield pool
    finally:
        if previous is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = previous


def _parallel_conditions(spec, stage, manifest):
    with (
        TemporaryDirectory(dir=stage) as work,
        _worker_pool(2) as pool,
    ):
        vertex_file = Path(work) / "magnet_vertices.npz"
        bulk = pool.submit(_condition_worker, spec.ID, "bulk", work, manifest, vertex_file)
        while not vertex_file.exists() and not bulk.done():
            wait([bulk], timeout=0.25)
        if bulk.done():
            bulk.result()  # Propagate a bulk meshing or geometry export failure.
        if not vertex_file.exists():
            raise RuntimeError("Bulk worker returned without magnet vertices")
        finished = pool.submit(_condition_worker, spec.ID, "finished", work, manifest, vertex_file)
        manifest, buffer, controls, cold = bulk.result()
        part, fragment, finish_controls, finish_cold = finished.result()

    # Match serial packing order: the finished iron override precedes its states.
    part = buffer.merge(fragment, part)
    manifest["conditions"]["finished"] = part["conditions"]["finished"]
    manifest["states"].update(part["states"])
    manifest["geometry_meta"]["cell_counts"].update(part["geometry_meta"]["cell_counts"])
    manifest["_margin_max"] = max(manifest["_margin_max"], part["_margin_max"])
    controls.update(finish_controls)
    cold.update(finish_cold)
    return manifest, buffer, controls, cold


def _prepare_grade_geometry(spec, condition, stage):
    buffer = BinaryBuffer()
    with TemporaryDirectory(dir=stage, prefix=f"{condition}-geometry-") as work:
        case = Case(spec, condition, work)
        geometry, _ = _pack_geometry(case, condition, work, buffer)
        return geometry, buffer, case.grid.n_cells


def _grade_worker(benchmark, condition, grade, stage, vertices):
    spec = BENCHMARKS[benchmark]
    part = {"states": {}, "_margin_max": -np.inf}
    buffer = BinaryBuffer()
    controls, cold = {}, {}
    with TemporaryDirectory(dir=stage, prefix=f"{condition}-{grade}-") as work:
        case = Case(spec, condition, work)
        _solve_grade(case, spec, condition, grade, _display_from_vertices(vertices), part, buffer, controls, cold)
    return part, buffer, controls, cold


def _parallel_grades(spec, stage, manifest, workers):
    counts = manifest["geometry_meta"]["cell_counts"]
    manifest["meshes"], buffer, counts["bulk"] = _prepare_grade_geometry(spec, "bulk", stage)
    vertices = _magnet_vertices(manifest["meshes"], buffer)
    iron, iron_buffer, counts["finished"] = _prepare_grade_geometry(spec, "finished", stage)
    controls, cold = {}, {}
    with _worker_pool(workers) as pool:
        jobs = {
            (condition, grade): pool.submit(_grade_worker, spec.ID, condition, grade, stage, vertices)
            for condition in CONDITIONS for grade in GRADE_LABELS
        }
        # Preserve the serial layout, including the iron override between condition blocks.
        for condition in CONDITIONS:
            if condition == "finished":
                manifest["conditions"][condition]["mesh_overrides"] = buffer.merge(iron_buffer, iron)
            for grade in GRADE_LABELS:
                part, fragment, grade_controls, grade_cold = jobs[condition, grade].result()
                manifest["states"].update(buffer.merge(fragment, part["states"]))
                manifest["_margin_max"] = max(manifest["_margin_max"], part["_margin_max"])
                controls.update(grade_controls)
                cold.update(grade_cold)
    return manifest, buffer, controls, cold


def finish_metrics(manifest, controls, cold):
    radial = manifest["topology"] == "radial_flux"
    hot = 0 if radial else 2

    def stats(g, c, i):
        return manifest["states"][f"{g}__{c}__{i}"]["summary"]

    ref = stats("n52_catalog", "finished", hot)["B1_gap_T"]
    manifest["control_solves"] = []
    for grade in GRADE_LABELS:
        for i in [hot, 4]:
            manifest["control_solves"].append(
                dict(
                    grade=grade,
                    frame=i,
                    skin_um=0,
                    coating_um=25,
                    bondline_mm=0.1,
                    B1_gap_T=controls[grade, i],
                )
            )
        for condition in CONDITIONS:
            start, end = (
                cold[grade, condition]
                if radial
                else [stats(grade, condition, i)["B1_gap_T"] for i in (0, 7)]
            )
            for i in range(8):
                s = stats(grade, condition, i)
                control_i = 4 if i == 4 else hot
                bulk = stats(grade, "bulk", control_i)["B1_gap_T"]
                finished = stats(grade, "finished", control_i)["B1_gap_T"]
                coat = controls[grade, control_i]
                s.update(
                    grinding_damage_B1_loss_pct=100 * (coat - finished) / bulk
                    if condition == "finished"
                    else 0.0,
                    coating_bondline_B1_loss_pct=100 * (bulk - coat) / bulk
                    if condition == "finished"
                    else 0.0,
                    decomposition_frame=control_i,
                    perm_cold_return_loss_pct=100 * (start - end) / start,
                    cold_baseline_B1_T=start,
                    cold_return_B1_T=end,
                    i2r_winding_heat_delta_pct=100 * ((ref / s["B1_gap_T"]) ** 2 - 1),
                    i2r_delta_vs_cold_pct=100 * ((start / s["B1_gap_T"]) ** 2 - 1),
                    i2r_reference_label=f"N52 finished, 105 C, frame {hot}",
                )
            if not radial:
                opp = [stats(grade, condition, i)["H_opp_q95_kAm"] for i in (2, 3, 4)]
                if not opp[0] < opp[1] < opp[2]:
                    raise RuntimeError(f"Opposing-field pulse check failed for {grade}/{condition}: {opp}")
    if radial:
        q99 = max(s["summary"]["H_opp_q99_kAm"] for s in manifest["states"].values())
        manifest["fault_comparison"] = dict(
            peak_3d_q99_kAm=q99,
            published_peak_frame_q99_kAm=max(r["H_reverse_q99_kAm"] for r in gl80_solver.FRAMES),
            published_material_envelope_q99_kAm=gl80_solver.TRACE["material_envelope_q99_kAm"],
            expected_regime_kAm=[550, 750],
            within_expected_regime=550 <= q99 <= 750,
        )
    s = [r["summary"] for r in manifest["states"].values()]
    manifest["color_scale"] = dict(
        margin_min_kAm=min(v["min_margin_kAm"] for v in s),
        margin_max_kAm=manifest.pop("_margin_max"),
        zero_contour_kAm=0.0,
    )


def _stage_bundle(stage, manifest, buffer, started):
    benchmark = manifest["benchmark_id"]
    directory = Path(stage) / benchmark
    sizes = check_size(buffer.data)
    manifest["bundle_bytes"] = sizes
    manifest["build_seconds"] = perf_counter() - started
    buffer.write(directory, manifest)
    check_tree(directory)
    print(
        f"{benchmark} staged: bundle_bytes raw={sizes['raw']} gzip={sizes['gzip']} "
        f"build_seconds={manifest['build_seconds']:.2f}",
        flush=True,
    )


def build(spec, stage, *, workers=1, parallel_conditions=False):
    if parallel_conditions:
        if workers not in (1, 2):
            raise ValueError("parallel_conditions selects two workers")
        workers = 2
    if workers not in range(1, 5):
        raise ValueError("Expected one to four workers")
    import build123d
    import dolfinx
    import gmsh
    import pyvista
    import vtk

    radial = spec.ID == gl80_solver.ID
    started = perf_counter()
    sector = spec.GEOMETRY["sector_deg"]
    manifest = dict(
        benchmark_id=spec.ID,
        title="GL80 outer rotor" if radial else "Thin-arc axial rotor",
        subtitle="Three-dimensional fault replay" if radial else "Dual-rotor coreless stator",
        topology="radial_flux" if radial else "axial_flux",
        evidence_class="modeled_design_prior",
        solver_stack=dict(
            dolfinx=dolfinx.__version__,
            dolfinx_mpc=version("dolfinx_mpc"),
            gmsh=gmsh.__version__,
            build123d=build123d.__version__,
            pyvista=pyvista.__version__,
            vtk=vtk.vtkVersion.GetVTKVersion(),
        ),
        geometry_meta=dict(
            spec.GEOMETRY,
            units="mm",
            cell_counts={},
            display_tiles=[
                dict(rotate_z_deg=i * sector, reflect_z=mirror, field_sign=(-1) ** i)
                for i in (-1, 0, 1)
                for mirror in (False, True)
            ],
        ),
        citations=[
            "https://dynamicalsystems.ai/lab-notebook/001",
            "https://raw.githubusercontent.com/cenit/FEMM/master/bin/matlib.dat",
            "Howey, Childs and Holmes (2012), https://doi.org/10.1109/TIE.2010.2100337",
            "Staton and Cavagnino (2008), https://doi.org/10.1109/TIE.2008.922604",
            "https://vacuumschmelze.com/03_Documents/Brochures/Product%20Information%20VACODYM-VACOMAX%20en.pdf",
        ],
        grades={
            g: dict(
                label=label,
                Br_T=grade_model(g).emit_curve_record(20).metrics["jr_T"],
                Hcj_kAm=grade_model(g).emit_curve_record(20).metrics["hci_A_m"] / 1000,
            )
            for g, label in GRADE_LABELS.items()
        },
        conditions={k: v.copy() for k, v in CONDITIONS.items()},
        frames=spec.FRAMES,
        states={},
        field_sampling="One-sided DG0 material cell at each display vertex",
        knee_definition="Axial opposing field Hk90(T, H_perp) where J_descending(-Hk90, T, H_perp) = 0.9 J_r(T)",
        knee_zero_definition="Zero remaining axial headroom when the transverse field alone reaches or exceeds the knee",
        obliquity_q95_definition="Volume-weighted over cells with axial reverse field above 10 kA/m, or all cells if none qualify",
        material_transfer="Effective volume-averaged skin and coating from the parent-to-part model",
        B1_definition="Complex normal-flux fundamental, torque-arm times area weighted",
        control_definition="Matched 105 C load, bulk B1 denominator. Non-skin finish includes coating, bond and orientation scatter.",
        thermal_model="40 C ambient with unit-load conduction scaled to target magnet volume mean. Cold baseline and return are isothermal.",
        history_definition="Grain-wise J_return from frame 4 in rotor material coordinates",
        _margin_max=-np.inf,
    )
    if radial:
        manifest.update(
            mass_ledger=dict(
                rotor_saved_g=-8.5,
                copper_added_g=12.5,
                net_delta_g=4.0,
                conditional_steel_ring_net_delta_g=-2.5,
            ),
            winding_model="Concentrated tooth coils; slot-star assignment, tooth zero on phase A; assumed registration",
            coil_source="Mid-stack A_z section lifted through the active stack with end-face sheet closure",
            thermal_load="Uniform stator steel loss; stagnant air k=0.028 W/(m K), far air h=80 W/(m2 K)",
            trace_sha256=gl80_solver.TRACE["sha256_trace"],
        )
    if workers > 2:
        manifest, buffer, controls, cold = _parallel_grades(spec, stage, manifest, workers)
    elif workers == 2:
        manifest, buffer, controls, cold = _parallel_conditions(spec, stage, manifest)
    else:
        buffer = BinaryBuffer()
        controls, cold = {}, {}
        for condition in CONDITIONS:
            build_condition(spec, condition, stage, manifest, buffer, controls, cold)
    finish_metrics(manifest, controls, cold)
    _stage_bundle(stage, manifest, buffer, started)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--workers", type=int, choices=range(1, 5), default=1,
                       help="One serial worker, two condition workers, or up to four grade/condition workers")
    group.add_argument(
        "--parallel-conditions", dest="workers", action="store_const", const=2, help="Alias for --workers 2"
    )
    return parser.parse_args(argv)


def main():
    args = _parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT, prefix=".viewer-build-") as stage:
        specs = [s for s in BENCHMARKS.values() if args.benchmark in (None, s.ID)]
        for spec in specs:
            build(spec, stage, workers=args.workers)
        for spec in specs:
            destination = OUTPUT / spec.ID
            staged = Path(stage) / spec.ID
            if destination.exists():
                expected = {"manifest.json", "bundle.bin"}
                if {path.name for path in destination.iterdir()} != expected:
                    raise ValueError(f"Unexpected files in existing bundle {destination.name}")

                # Keep a valid prior directory until both replacement files exist.
                backup = Path(stage) / (spec.ID + ".old")
                destination.rename(backup)
                try:
                    staged.rename(destination)
                except BaseException:
                    backup.rename(destination)
                    raise
            else:
                staged.rename(destination)


if __name__ == "__main__":
    main()
