"""Viewer geometry in mm, FEM sampling in m, and VTK RK45 field lines."""

import numpy as np

from .mesh import TAGS, rotate
from .schema import MAGNET_MESHES


def tet_grid(mesh):
    import pyvista as pv
    from dolfinx.plot import vtk_mesh

    connectivity, types, points = vtk_mesh(mesh)
    return pv.UnstructuredGrid(connectivity, types, points * 1000)


def surface(grid):
    return grid.extract_surface(algorithm="dataset_surface").triangulate().clean()


def simplify(poly, limit):
    if poly.n_points > limit:
        poly = poly.decimate_pro(1 - limit / poly.n_points, splitting=False, preserve_topology=True).clean()
    return poly.compute_normals(cell_normals=False, point_normals=True, split_vertices=False)


def radial_face_distance(points):
    """Distance in mm to the four sidewalls or physical stack end of a GL80 pole."""
    from .gl80_solver import PITCH, ARC

    radius = np.hypot(points[:, 0], points[:, 1])
    theta = np.rad2deg(np.arctan2(points[:, 1], points[:, 0]))
    local = abs((theta + PITCH / 2) % PITCH - PITCH / 2)
    side_angle = np.deg2rad(ARC / 2 - local)
    nearest_radius = np.clip(radius * np.cos(side_angle), 41.0, 42.0)
    # Shortest distance to the finite radial segment on the sector side.
    side = np.hypot(radius * np.sin(side_angle), radius * np.cos(side_angle) - nearest_radius)
    return np.minimum.reduce([abs(radius - 41), abs(42 - radius), side, abs(5 - abs(points[:, 2]))])


def axial_face_distance(points, boundary, vector):
    # OCCT's overloaded constructor requires native coordinates even when VTK
    # returns single-precision points after decimation.
    return np.array([boundary.distance_to(vector(*map(float, point))) for point in points])


def checked_depth_um(depth_mm, thickness_mm, mesh_name):
    depth = 1000 * np.asarray(depth_mm, dtype=float)
    if (
        not depth.size
        or not np.isfinite(depth).all()
        or depth.min() < 0
        or depth.min() > 15
        or depth.max() >= 1000 * thickness_mm
    ):
        raise ValueError(
            f"Invalid distance to a machined face on {mesh_name} (microns): "
            f"{depth.min(initial=np.inf):g} to {depth.max(initial=-np.inf):g}"
        )
    return depth


def geometry_views(grid, tags, magnet, radial, stage):

    mag = grid.extract_cells(magnet)
    shell = surface(mag)
    section = mag.slice(normal=(0, 1, 0), origin=(0, 0, 0)).triangulate().clean()
    if radial:
        bottom = abs(shell.cell_centers().points[:, 2]) < 1e-8
        section = section.merge(surface(shell.extract_cells(bottom))).triangulate().clean()
        shell = surface(shell.extract_cells(~bottom))
    gap = grid.extract_cells(tags == TAGS["gap"])
    if radial:
        import vtk

        cylinder = vtk.vtkCylinder()
        cylinder.SetAxis(0, 0, 1)
        cylinder.SetRadius(40.65)
        gap = gap.slice_implicit(cylinder)
    else:
        # Midplane display surface from the boundary of the modeled half-space.
        base = surface(grid)
        gap = surface(base.extract_cells(abs(base.cell_centers().points[:, 2]) < 1e-8))
    meshes = {
        "magnet_exterior": simplify(shell, 850),
        "magnet_cutaway": simplify(section, 350),
        "rotor_back_iron": simplify(surface(grid.extract_cells(tags == TAGS["rotor"])), 650),
        "stator_shell": simplify(
            surface(grid.extract_cells(np.isin(tags, [TAGS["stator"], TAGS["coil"]]))), 950
        ),
        "air_gap_surface": simplify(gap.triangulate().clean(), 650),
    }
    if not radial:
        from build123d import Vector, import_brep

        boundary = import_brep(str(stage / "arc.brep")).shells()[0]
    for name in MAGNET_MESHES:
        poly = meshes[name]
        xyz = poly.points
        poly["r_mm"] = np.hypot(xyz[:, 0], xyz[:, 1])
        poly["theta_deg"] = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
        poly["z_mm"] = xyz[:, 2]
        depth = radial_face_distance(xyz) if radial else axial_face_distance(xyz, boundary, Vector)
        poly["dist_to_surface_um"] = checked_depth_um(depth, 1.0 if radial else 2.0, name)
    return meshes


def pack_mesh(buffer, poly, is_magnet):
    views = dict(
        positions=buffer.add(poly.points),
        normals=buffer.add(poly.point_normals),
        indices=buffer.add(poly.regular_faces, "uint32"),
    )
    if is_magnet:
        views.update({k: buffer.add(poly[k]) for k in ("r_mm", "theta_deg", "z_mm", "dist_to_surface_um")})
    return views


def in_sector(points, angle, sector):
    moved = rotate(points, angle)
    theta = np.rad2deg(np.arctan2(moved[:, 1], moved[:, 0]))
    turns = np.floor((theta + sector / 2) / sector)
    c, s = np.cos(np.deg2rad(-turns * sector)), np.sin(np.deg2rad(-turns * sector))
    x, y = moved[:, :2].T.copy()
    moved[:, 0], moved[:, 1] = c * x - s * y, s * x + c * y
    return moved


class MaterialSampler:
    """Select the containing magnet tetrahedron, including a one-sided boundary trace."""

    def __init__(self, grid, mask):
        selected = np.flatnonzero(mask)
        self.grid = grid.extract_cells(selected)
        self.rows = np.searchsorted(selected, self.grid.cell_data["vtkOriginalCellIds"])

    def locate(self, points):
        idx = np.atleast_1d(self.grid.find_containing_cell(points))
        missed = idx < 0
        if missed.any():
            # Geometry chord error and points on faces can place display vertices
            # outside the closed tet. Use the closest material cell on that side.
            idx[missed] = np.atleast_1d(self.grid.find_closest_cell(points[missed]))
        return self.rows[idx]


def pack_fields(buffer, meshes, sampler, arrays, angle, sector):
    fields, probes = {}, []
    by_mesh = {}
    for name in MAGNET_MESHES:
        points = in_sector(meshes[name].points, angle, sector)
        idx = sampler.locate(points)
        values = {k: np.asarray(v[idx], dtype="<f4") for k, v in arrays.items()}
        values["margin_kAm"] = values["Hk90_kAm"] - values["H_rev_axial_kAm"]
        by_mesh[name] = values
        fields[name] = {k: buffer.add(v) for k, v in values.items()}
    exterior, cut = MAGNET_MESHES
    worst_mesh = min(MAGNET_MESHES, key=lambda k: by_mesh[k]["margin_kAm"].min())
    ground = np.flatnonzero(meshes[exterior]["dist_to_surface_um"] <= 15)
    if not len(ground):
        raise ValueError("No machined surface vertices")
    for name, label, mesh, idx in [
        ("worst_corner", "Least knee margin", worst_mesh, by_mesh[worst_mesh]["margin_kAm"].argmin()),
        ("ground_skin", "Ground face", exterior, ground[by_mesh[exterior]["H_perp_kAm"][ground].argmax()]),
        ("magnet_core", "Magnet core", cut, meshes[cut]["dist_to_surface_um"].argmax()),
    ]:
        probes.append(
            dict(
                id=name,
                label=label,
                mesh=mesh,
                vertex_index=int(idx),
                snapshot={k: float(str(np.float32(v[idx]))) for k, v in by_mesh[mesh].items()},
            )
        )
    return fields, probes


def gap_metrics(B, radial):
    from dolfinx import geometry

    domain = B.function_space.mesh
    tree = geometry.bb_tree(domain, 3)
    previous = None
    # On the radial cylinder, midpoint samples cross DG1 jumps at tetrahedron faces.
    if radial:
        refinements, rtol = (48, 96, 192, 384, 768), 2e-3
    else:
        refinements, rtol = (24, 48, 96, 192, 384), 2e-4
    for n in refinements:
        # Composite midpoint quadrature in theta and radius (axial) or z (radial).
        q = (np.arange(n) + 0.5) / n
        theta, v = np.meshgrid(
            (q - 0.5) * np.deg2rad(60 if radial else 15), (np.arange(n // 2) + 0.5) / (n // 2)
        )
        r = np.full_like(v, 0.04065) if radial else 0.040 + 0.018 * v
        z = 0.005 * v if radial else np.full_like(v, 0.00005)
        c, s = np.cos(theta), np.sin(theta)
        xyz = np.column_stack([(r * c).ravel(), (r * s).ravel(), z.ravel()])
        hits = geometry.compute_colliding_cells(domain, geometry.compute_collisions_points(tree, xyz), xyz)
        if np.any(np.diff(hits.offsets) == 0):
            raise ValueError("Gap integration point outside the FEM domain")
        b = B.eval(xyz, hits.array[hits.offsets[:-1]])
        normal = b[:, 0] * c.ravel() + b[:, 1] * s.ravel() if radial else b[:, 2]
        mode = np.exp(-1j * theta.ravel() * (21 if radial else 12))
        weight = r.ravel() ** 2
        b1 = 2 * abs(np.sum(weight * normal * mode)) / weight.sum()
        if previous is not None and abs(previous - b1) < rtol * max(b1, 1e-6):
            return dict(
                B1_gap_T=float(b1),
                B_peak_gap_T=float(np.linalg.norm(b, axis=1).max()),
                B1_quadrature_change_T=float(abs(previous - b1)),
            )
        previous = b1
    raise RuntimeError("Gap fundamental did not converge under quadrature refinement")


def nodal_flux(grid, B, weights):
    """Volume-weight the linear flux traces of incident tetrahedra at shared vertices."""
    verts = grid.cells.reshape(-1, 5)[:, 1:]
    points = grid.points[verts.ravel()] * 0.001
    idx = np.repeat(np.arange(len(verts), dtype=np.int32), 4)
    b = B.eval(points, idx)
    weights = np.repeat(weights, 4)
    denominator = np.bincount(verts.ravel(), weights=weights, minlength=grid.n_points)
    return np.column_stack(
        [
            np.bincount(verts.ravel(), weights=b[:, i] * weights, minlength=grid.n_points) / denominator
            for i in range(3)
        ]
    )


def pack_streamlines(buffer, grid, B, weights, magnet_mask, radial, angle):
    import pyvista as pv

    sector = 60 if radial else 15
    nodal = nodal_flux(grid, B, weights)
    tiles = []
    for n in (-1, 0, 1):
        for mirror in (False, True):
            tile = grid.copy(deep=True)
            xyz = rotate(grid.points, n * sector)
            field = (-1.0) ** n * rotate(nodal, n * sector)
            if mirror:
                xyz[:, 2] *= -1
                field *= [1, 1, -1] if radial else [-1, -1, 1]
            tile.points = xyz
            tile.point_data["B"] = field
            tile.cell_data["magnet"] = magnet_mask.astype(np.uint8)
            tiles.append(tile)
    display = tiles[0].merge(tiles[1:], merge_points=True, tolerance=1e-6)
    # Seed at the magnet-side gap, spread across the pole faces and stack/radius.
    # Use both integration directions and join the two branches at their common seed.
    if radial:
        az, height = np.meshgrid(np.linspace(-28, 28, 48) + angle, np.linspace(0.35, 4.75, 6))
        xyz = np.c_[
            40.85 * np.cos(np.deg2rad(az.ravel())), 40.85 * np.sin(np.deg2rad(az.ravel())), height.ravel()
        ]
    else:
        az, r = np.meshgrid(np.linspace(-5, 5, 16), np.linspace(41, 57, 8))
        xyz = np.c_[
            r.ravel() * np.cos(np.deg2rad(az.ravel())),
            r.ravel() * np.sin(np.deg2rad(az.ravel())),
            np.full(r.size, 1.9),
        ]
    if not radial:
        xyz = np.vstack([rotate(xyz, n * sector) for n in (-1, 0, 1)])
    order = np.random.default_rng(21).permutation(len(xyz))
    seeds = pv.PolyData(xyz[order])
    lines = display.streamlines_from_source(
        seeds,
        vectors="B",
        integrator_type=45,
        step_unit="l",
        initial_step_length=0.18,
        min_step_length=0.02,
        max_step_length=0.45,
        max_length=35.0,
        integration_direction="both",
        interpolator_type="cell",
        compute_vorticity=False,
    )
    paths = {}
    for cell in range(lines.n_cells):
        ids = np.asarray(lines.get_cell(cell).point_ids)
        if len(ids) < 2:
            continue
        seed_id = int(lines.cell_data["SeedIds"][cell])
        paths.setdefault(seed_id, []).append(ids)
    coords, magnitudes, offsets = [], [], [0]
    for _, branches in sorted(paths.items()):
        ids = branches[0] if len(branches) == 1 else np.r_[branches[0][:0:-1], branches[1]]
        pts = lines.points[ids]
        r = np.hypot(pts[:, 0], pts[:, 1])
        crosses = (
            (r.min() < 40.7 and r.max() > 41.2)
            if radial
            else (abs(pts[:, 2]).min() < 1.0 and pts[:, 2].max() > 2.4)
        )
        if not crosses:
            continue
        hit = display.find_containing_cell(pts)
        if not np.any(display.cell_data["magnet"][hit[hit >= 0]]):
            continue
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if arc[-1] < 3:
            continue
        t = np.linspace(0, arc[-1], min(40, len(arc)))
        sampled = np.column_stack([np.interp(t, arc, p) for p in pts.T])
        strength = np.interp(t, arc, np.linalg.norm(lines["B"][ids], axis=1))
        if strength.min() <= 0 or np.any(np.linalg.norm(np.diff(sampled, axis=0), axis=1) < 1e-7):
            continue
        coords.extend(sampled)
        magnitudes.extend(strength)
        offsets.append(len(coords))
        if len(offsets) == 49:
            break
    if len(offsets) < 41:
        raise RuntimeError(f"Only {len(offsets) - 1} usable gap-crossing field lines")
    return dict(
        offsets=buffer.add(offsets, "uint32"), positions=buffer.add(coords), B_mag_T=buffer.add(magnitudes)
    )
