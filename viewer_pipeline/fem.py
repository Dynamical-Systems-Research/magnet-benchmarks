"""Serial DOLFINx 0.9 operators. Geometry and all variational forms use SI."""

from dataclasses import dataclass

import numpy as np

from magnet_benchmarks.curves import MU0
from .mesh import TAGS, rotate

# FEMM public material library, 1018 Steel and M-19 Steel (selected points).
STEEL = {
    "1018": (
        [
            0,
            238.7325,
            795.775,
            1591.55,
            2387.325,
            3978.875,
            7957.75,
            15915.5,
            23873.25,
            39788.75,
            79577.5,
            159155,
            318310,
        ],
        [0, 0.2503, 0.925, 1.25, 1.39, 1.525, 1.71, 1.87, 1.955, 2.02, 2.11, 2.225, 2.43],
    ),
    "M19": (
        [
            0,
            15.120714,
            22.718292,
            31.871434,
            44.873979,
            58.752993,
            77.4201,
            106.201406,
            163.754169,
            234.833507,
            435.255202,
            1108.325569,
            2801.217421,
            5591.106890,
            9708.815670,
            16041.483644,
            31313.495878,
            88477.484601,
            234024.751347,
        ],
        [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.3],
    ),
}


def steel_mu(h, name):
    field, flux = map(np.asarray, STEEL[name])
    h = np.maximum(h, 1e-6)
    b = np.interp(h, field, flux) + MU0 * np.maximum(h - field[-1], 0)
    return b / (MU0 * h)


def cells(mesh):
    return np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)


def centroids(mesh):
    from dolfinx.mesh import compute_midpoints

    return compute_midpoints(mesh, mesh.topology.dim, cells(mesh))


def volume(mesh):
    coord = mesh.geometry.x[mesh.geometry.dofmap]
    return abs(np.linalg.det(coord[:, 1:] - coord[:, :1])) / 6


def coefficient(mesh, values):
    from dolfinx import fem

    values = np.asarray(values)
    space = fem.functionspace(mesh, ("DG", 0, values.shape[1:]))
    fn = fem.Function(space)
    assign(fn, values)
    return fn


def assign(fn, values):
    index = fn.function_space.dofmap.list.reshape(-1)
    fn.x.array.reshape(len(index), -1)[index] = np.asarray(values).reshape(len(index), -1)


def at_cells(expr, mesh):
    from dolfinx import fem

    space = fem.functionspace(mesh, ("DG", 0, expr.ufl_shape))
    result = fem.Function(space)
    result.interpolate(fem.Expression(expr, space.element.interpolation_points()))
    values = result.x.array.reshape((len(cells(mesh)),) + expr.ufl_shape)
    return values[space.dofmap.list.reshape(-1)]


def sector_constraint(space, degrees, bcs, sign):
    import dolfinx_mpc

    def marker(x):
        return np.isclose(np.arctan2(x[1], x[0]), np.deg2rad(degrees / 2), atol=1e-8, rtol=0)

    mpc = dolfinx_mpc.MultiPointConstraint(space)
    mpc.create_periodic_constraint_geometrical(
        space, marker, lambda x: rotate(x.T, -degrees).T.copy(), bcs, scale=float(sign)
    )
    mpc.finalize()
    expected = np.flatnonzero(marker(space.tabulate_dof_coordinates().T))
    for bc in bcs:
        expected = np.setdiff1d(expected, bc.dof_indices()[0])
    if not len(expected) or not np.array_equal(expected, np.sort(mpc.slaves)):
        raise ValueError("MPC does not cover the unconstrained sector-face degrees of freedom")
    return mpc


def problem(a, rhs, mpc, bcs, *, warm_start=False):
    import dolfinx_mpc

    return dolfinx_mpc.LinearProblem(
        a,
        rhs,
        mpc,
        bcs=bcs,
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "hypre",
            "pc_hypre_type": "boomeramg",
            "pc_hypre_boomeramg_strong_threshold": 0.5,
            "pc_hypre_boomeramg_coarsen_type": "HMIS",
            "pc_hypre_boomeramg_interp_type": "ext+i",
            "ksp_rtol": 1e-8 if warm_start else 2e-9,
            "ksp_initial_guess_nonzero": warm_start,
            "ksp_max_it": 1500,
            "ksp_error_if_not_converged": True,
        },
    )


def boundary_bc(space, markers, value):
    from dolfinx import fem, mesh

    domain = space.mesh
    dim = domain.topology.dim - 1
    faces = np.unique(
        np.concatenate([mesh.locate_entities_boundary(domain, dim, marker) for marker in markers])
    )
    dofs = fem.locate_dofs_topological(space, dim, faces)
    return fem.dirichletbc(value, dofs)


def thermal_response(domain, tags, radial, sector):
    """Solve a unit load once. Linearity gives the exact target-mean heat load."""
    from dolfinx import fem, mesh
    import ufl

    if radial:
        sub, parent = domain, cells(domain)
    else:
        solid = np.isin(tags, [TAGS[s] for s in ("magnet", "rotor", "bond")])
        sub, parent, _, _ = mesh.create_submesh(domain, 3, np.flatnonzero(solid).astype(np.int32))
    materials = tags[parent]
    k = np.full(len(parent), 0.028)
    for name, val in [
        ("magnet", 8.0),
        ("ring", 8.0),
        ("rotor", 51.9),
        ("stator", 25.0),
        ("bond", 0.8),
        ("coil", 8.0),
    ]:
        k[materials == TAGS[name]] = val
    # Ring gaps in the radial thermal solve have already been assigned the air tag.
    V = fem.functionspace(sub, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    xyz = ufl.SpatialCoordinate(sub)
    r = ufl.sqrt(xyz[0] ** 2 + xyz[1] ** 2)
    outer = 0.047 if radial else 0.060
    back = sub.geometry.x[:, 2].max()
    convection = np.union1d(
        mesh.locate_entities_boundary(sub, 2, lambda x: np.isclose(np.hypot(x[0], x[1]), outer)),
        mesh.locate_entities_boundary(sub, 2, lambda x: np.isclose(x[2], back)),
    )
    heated = (
        np.empty(0, dtype=np.int32)
        if radial
        else mesh.locate_entities_boundary(sub, 2, lambda x: np.isclose(x[2], 0.002))
    )
    indices = np.r_[convection, heated]
    labels = np.r_[np.full(len(convection), 1), np.full(len(heated), 2)].astype(np.int32)
    order = np.argsort(indices)
    boundaries = mesh.meshtags(sub, 2, indices[order], labels[order])
    ds = ufl.Measure("ds", domain=sub, subdomain_data=boundaries)
    if radial:
        source = coefficient(sub, (materials == TAGS["stator"]).astype(float))
        load = source * v * ufl.dx
        h = 80.0
    else:
        load = v * ds(2)
        h = 60 + 80 * (r - 0.040) / 0.018
    form = coefficient(sub, k) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + h * u * v * ds(1)
    sol = problem(form, load, sector_constraint(V, sector, [], 1), []).solve()
    response = np.zeros(len(tags))
    response[parent] = at_cells(sol, sub)
    if response.max() <= 0:
        raise ValueError("No positive thermal response")
    return response


def coil_source(domain, tags, currents):
    """2D A_z source on the mid-stack section; end-face sheet closes slot currents."""
    import ufl
    from dolfinx import fem, geometry, mesh
    from .gl80_solver import slot_density

    faces = mesh.locate_entities_boundary(domain, 2, lambda x: np.isclose(x[2], 0))
    sheet, facet_map, _, _ = mesh.create_submesh(domain, 2, faces)
    domain.topology.create_connectivity(2, 3)
    f2c = domain.topology.connectivity(2, 3)
    coil = np.array([tags[f2c.links(f)[0]] == TAGS["coil"] for f in facet_map])
    J = coefficient(sheet, np.where(coil, slot_density(centroids(sheet), currents), 0.0))
    V = fem.functionspace(sheet, ("Lagrange", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    zero = fem.Function(V)
    bc = boundary_bc(
        V,
        [
            lambda x: np.isclose(np.hypot(x[0], x[1]), 0.026),
            lambda x: np.isclose(np.hypot(x[0], x[1]), 0.047),
        ],
        zero,
    )
    A = problem(
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx,
        MU0 * J * v * ufl.dx,
        sector_constraint(V, 60, [bc], -1),
        [bc],
    ).solve()
    h = ufl.as_vector([A.dx(1) / MU0, -A.dx(0) / MU0, 0.0])
    W = fem.functionspace(sheet, ("DG", 1, (3,)))
    field = fem.Function(W)
    field.interpolate(fem.Expression(h, W.element.interpolation_points()))
    points = centroids(domain)
    active = points[:, 2] < 0.005
    xy = points[active].copy()
    xy[:, 2] = 0.0
    tree = geometry.bb_tree(sheet, 2)
    hits = geometry.compute_colliding_cells(sheet, geometry.compute_collisions_points(tree, xy), xy)
    idx = [hits.links(i) for i in range(len(xy))]
    if any(len(s) == 0 for s in idx):
        # Curved radial boundaries have independent linear facets at different heights.
        mid = geometry.create_midpoint_tree(sheet, 2, cells(sheet))
        nearest = geometry.compute_closest_entity(tree, mid, sheet, xy)
        idx = [s[0] if len(s) else nearest[i] for i, s in enumerate(idx)]
    else:
        idx = [s[0] for s in idx]
    out = np.zeros_like(points)
    out[active] = field.eval(xy, np.asarray(idx, dtype=np.int32))
    return out


@dataclass
class Excursion:
    temperature: np.ndarray
    parallel: np.ndarray
    transverse: np.ndarray


def polarization(model, temperature, parallel, transverse, history=None, switched=False):
    """Evaluate the public grain ensemble in bounded cell-by-grain batches."""
    out = np.empty_like(parallel)
    for start in range(0, len(out), 512):
        idx = slice(start, start + 512)
        hp, ht, t = parallel[idx], transverse[idx], temperature[idx]
        if history is None:
            method = model.switched_fraction if switched else model.J_descending
            out[idx] = method(hp, t, ht)
        else:
            method = model.switched_fraction_after_excursion if switched else model.J_return
            out[idx] = method(
                hp,
                t,
                excursion_T_C=history.temperature[idx],
                excursion_H_parallel_A_m=history.parallel[idx],
                excursion_H_perp_A_m=history.transverse[idx],
                return_H_perp_A_m=ht,
            )
    return np.clip(out, 0, 1) if switched else out


def magnet_susceptibility(model, temp, hp, ht, j, history, last_hp, last_j):
    """Positive easy-axis slope for the iteration only, in units of mu0.

    The backward secant spans a cliff even when both sampled endpoints have
    nearly flat tangents. Only compare samples from the current load/branch.
    """
    step = 250.0  # A/m, small compared with the switching distribution
    ahead = polarization(model, temp, hp + step, ht, history)
    slope = (ahead - j) / step
    if last_hp is not None:
        dh = hp - last_hp
        secant = np.divide(j - last_j, dh, out=slope.copy(), where=np.abs(dh) > step)
        slope = np.maximum(slope, secant)
    return np.clip(slope / MU0, 0.0, 64.0)


def tangent_flux(direction, field, dot):
    """Apply the positive rank-one split to a vector (in H units)."""
    return dot(direction, field) * direction


def physical_flux(h, relative_mu, remanence):
    """Physical B at field interpolation points, with broadcastable cell coefficients."""
    return MU0 * relative_mu * h + remanence


def _relaxation_weight(omega, error, previous_error):
    """Reduce the coupled step on a stall and recover full steps as the raw residual falls."""
    if error >= 0.9 * previous_error:
        return max(0.35, 0.5 * omega)
    if error < 0.7 * previous_error:
        return min(1.0, omega + 0.1)
    return omega


class FieldProblem:
    def __init__(self, mesh, tags, sector, radial):
        import ufl
        from dolfinx import fem
        from dolfinx.mesh import meshtags
        from .thin_arc_solver import midplane_potential

        self.mesh, self.tags, self.radial = mesh, tags, radial
        self.xyz, self.weights = centroids(mesh), volume(mesh)
        self.mu = coefficient(mesh, np.ones(len(tags)))
        self.source = coefficient(mesh, np.zeros_like(self.xyz))
        self.V = fem.functionspace(mesh, ("Lagrange", 2))
        self.boundary_value = fem.Function(self.V)
        ztop = 0.011 if radial else 0.014
        rmin, rmax = (0.026, 0.047) if radial else (0.030, 0.068)
        far = boundary_bc(
            self.V,
            [
                lambda x: np.isclose(x[2], ztop),
                lambda x: np.isclose(np.hypot(x[0], x[1]), rmin),
                lambda x: np.isclose(np.hypot(x[0], x[1]), rmax),
            ],
            fem.Function(self.V),
        )
        bcs = [far]
        if not radial:
            bcs.append(boundary_bc(self.V, [lambda x: np.isclose(x[2], 0)], self.boundary_value))
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        self.constraint = sector_constraint(self.V, sector, bcs, -1)
        self.lagged_phi = fem.Function(self.constraint.function_space)
        self.direction = coefficient(mesh, np.zeros_like(self.xyz))
        # J is DG0 evaluated at the tet centroid. Its easy-axis differential
        # acts on grad(phi) there. One-point tet quadrature integrates its
        # product with the affine P2 test gradient exactly. The vacuum/steel
        # stiffness retains full quadrature. Use the same rule on both sides.
        candidate = np.flatnonzero(tags == TAGS["ring" if radial else "magnet"]).astype(np.int32)
        integration_regions = meshtags(mesh, 3, candidate, np.ones_like(candidate))
        dx = ufl.Measure("dx", domain=mesh, subdomain_data=integration_regions)
        centroid_dx = dx(1, metadata={"quadrature_degree": 1})

        def correction(p):
            return ufl.inner(tangent_flux(self.direction, ufl.grad(p), ufl.dot), ufl.grad(v)) * centroid_dx

        a = self.mu * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx + correction(u)
        L = ufl.inner(self.source, ufl.grad(v)) * dx + correction(self.lagged_phi)
        self.linear = problem(a, L, self.constraint, bcs, warm_start=True)
        self.steel = (tags == TAGS["rotor"]) | (radial & (tags == TAGS["stator"]))
        self.midplane = midplane_potential
        self.previous_log_mu = np.full(self.steel.sum(), np.log(500.0))
        self.flux_space = fem.functionspace(mesh, ("DG", 1, (3,)))
        self.cell_ids = cells(mesh)
        self.gradient = fem.Expression(
            ufl.grad(self.linear.u), self.flux_space.element.interpolation_points()
        )

    def _field(self, hs):
        # For affine tetrahedra the mean of the four P2-gradient vertex
        # values equals the gradient at the centroid.
        return hs[:, None, :] - self.gradient.eval(self.mesh, self.cell_ids).reshape(-1, 4, 3)

    def solve(self, model, mask, axis, temp, hs, demand=0.0, history=None):
        from dolfinx import fem

        self.boundary_value.interpolate(lambda x: self.midplane(x, demand))
        steel_name = "M19" if self.radial else "1018"
        log_mu = self.previous_log_mu.copy()
        memory_x, memory_r = [], []
        field = self._field(hs)

        def components(h):
            hm = h[mask].mean(axis=1)
            parallel = np.einsum("ij,ij->i", hm, axis)
            return parallel, np.linalg.norm(hm - parallel[:, None] * axis, axis=1)

        hp, ht = components(field)
        j = polarization(model, temp, hp, ht, history)
        last_hp = last_j = None
        direction = np.zeros_like(hs)
        krylov_iterations = 0
        omega, previous_error = 1.0, np.inf
        for iteration in range(1, 121):
            chi = magnet_susceptibility(model, temp, hp, ht, j, history, last_hp, last_j)
            direction[mask] = np.sqrt(chi)[:, None] * axis
            assign(self.direction, direction)
            mu = np.ones(len(mask))
            mu[self.steel] = np.exp(log_mu)
            src = mu[:, None] * hs
            src[mask] += axis * j[:, None] / MU0
            assign(self.mu, mu)
            assign(self.source, src)
            # Preserve the backsubstituted P2 field for the exact split RHS.
            # PETSc solves the reduced system, whose slave entries start at zero.
            self.lagged_phi.x.array[:] = self.linear.u.x.array
            self.constraint.homogenize(self.linear.u)
            self.linear.solve()
            krylov_iterations += self.linear.solver.getIterationNumber()
            new_field = self._field(hs)
            h = new_field.mean(axis=1)
            new_hp, new_ht = components(new_field)
            new_j = polarization(model, temp, new_hp, new_ht, history)
            physical_mu = steel_mu(np.linalg.norm(h[self.steel], axis=1), steel_name)
            steel_residual = np.log(physical_mu) - log_mu
            dh = new_field[mask] - field[mask]
            delta_h = np.linalg.norm(dh, axis=2).max()
            delta_j = np.max(abs(new_j - j))
            split_error = MU0 * np.max(chi * abs(new_hp - hp))
            error = np.max([np.max(abs(steel_residual)), delta_j, MU0 * delta_h, split_error])
            if not np.isfinite(error):
                raise ValueError("Nonfinite constitutive residual")
            if error < 2e-4:
                self.previous_log_mu[:] = np.log(physical_mu)
                mu[self.steel] = physical_mu
                remanence = np.zeros_like(h)
                remanence[mask] = new_j[:, None] * axis
                b = fem.Function(self.flux_space)
                b.x.array.reshape(-1, 3)[self.flux_space.dofmap.list] = physical_flux(
                    new_field, mu[:, None, None], remanence[:, None, :]
                )
                return dict(
                    B=b,
                    H=h,
                    hp=new_hp,
                    ht=new_ht,
                    J=new_j,
                    temp=temp,
                    f_sw=polarization(model, temp, new_hp, new_ht, history, switched=True),
                    iterations=iteration,
                    krylov_iterations=krylov_iterations,
                    constitutive_residual=error,
                    delta_H_A_m=float(delta_h),
                    delta_J_T=float(delta_j),
                    split_residual_T=float(split_error),
                )

            last_hp, last_j = hp, j
            next_omega = _relaxation_weight(omega, error, previous_error)
            if next_omega < omega:
                memory_x.clear()
                memory_r.clear()
            omega, previous_error = next_omega, error
            if omega < 1.0:
                # Both potentials satisfy this frame's constraints after the first full step.
                u = self.linear.u.x
                u.array[:] = (1.0 - omega) * self.lagged_phi.x.array + omega * u.array
                u.scatter_forward()
                field = self._field(hs)
                hp, ht = components(field)
                j = polarization(model, temp, hp, ht, history)
            else:
                field, hp, ht, j = new_field, new_hp, new_ht, new_j
            # Anderson mixing applies only to the steel chord permeability.
            memory_x.append(log_mu.copy())
            memory_r.append(steel_residual)
            memory_x, memory_r = memory_x[-6:], memory_r[-6:]
            update = 0.5 * steel_residual
            if len(memory_x) > 1:
                dr = np.diff(memory_r, axis=0).T
                coeff = np.linalg.lstsq(dr, steel_residual, rcond=1e-8)[0]
                update -= (np.diff(memory_x, axis=0).T + 0.5 * dr) @ coeff
            log_mu += omega * update / max(1.0, np.max(abs(update)) / 0.8)
            log_mu = np.clip(log_mu, 0, np.log(2e4))
        raise RuntimeError(
            f"Nonlinear FEM failed (residual {error:g}, delta H {delta_h:g} A/m, "
            f"delta J {delta_j:g} T, split residual {split_error:g} T)"
        )
