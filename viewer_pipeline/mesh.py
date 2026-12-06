"""Conformal OCC partitions and exact rotational node pairing in Gmsh."""

from pathlib import Path

import numpy as np

TAGS = {
    name: i
    for i, name in enumerate(("air", "gap", "magnet", "ring", "rotor", "stator", "coil", "bond"), start=1)
}


def rotate(points, angle):
    """Rotate row vectors around the shaft by the given angle in degrees."""
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.asarray(points) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


class Partition:
    def __init__(self, occ, sector, stage):
        self.occ, self.sector, self.stage = occ, sector, Path(stage)
        self.parts = []

    def wedge(self, inner, outer, z, height, left, right):
        def cylinder(r):
            return (3, self.occ.addCylinder(0, 0, z, 0, 0, height, r, angle=np.deg2rad(right - left)))

        obj, _ = self.occ.cut([cylinder(outer)], [cylinder(inner)])
        self.occ.rotate(obj, 0, 0, 0, 0, 0, 1, np.deg2rad(left))
        return obj[0]

    def enclosure(self, inner, outer, height):
        self.box = self.wedge(inner, outer, 0, height, -self.sector / 2, self.sector / 2)

    def add(self, name, entity):
        self.parts.append((name, entity))

    def ring(self, name, inner, outer, z, height, left=None, right=None):
        low, high = -self.sector / 2, self.sector / 2
        left = low if left is None else max(left, low)
        right = high if right is None else min(right, high)
        if right - left > 1e-7:
            self.add(name, self.wedge(inner, outer, z, height, left, right))


def _pair_periodic(gmsh, sector):
    sides = [[], []]
    occ = gmsh.model.occ
    for dim, tag in gmsh.model.getEntities(2):
        if gmsh.model.getType(dim, tag) != "Plane":
            continue
        xyz = occ.getCenterOfMass(dim, tag)
        angle = np.rad2deg(np.arctan2(xyz[1], xyz[0]))
        for side, target in zip(sides, (-sector / 2, sector / 2)):
            if abs(angle - target) < 1e-6:
                side.append((tag, xyz))
    master, slave = sides
    if not master or len(master) != len(slave):
        raise ValueError("Sector boundary face counts differ")
    transform = np.eye(4)
    transform[:3, :3] = rotate(np.eye(3), sector).T
    for tag, center in master:
        distances = np.linalg.norm(np.array([p for _, p in slave]) - rotate(center, sector), axis=1)
        j = int(np.argmin(distances))
        if distances[j] > 1e-6:
            raise ValueError("Unpaired periodic CAD surface")
        other, _ = slave.pop(j)
        gmsh.model.mesh.setPeriodic(2, [other], [tag], transform.ravel())


# Gmsh lengths in mm. Through-thickness resolution is imposed by the CAD
# layers; these fields set the characteristic size within each region.
SIZE_MM = {
    "magnet": 0.72,
    "gap": 0.72,
    "rotor": 1.25,
    "ring": 0.85,
    "bond": 0.75,
    "coil": 1.8,
    "stator": 1.7,
    "air": 3.8,
}
CELL_RANGE = (14_000, 22_000)


def _resolve_fillets(gmsh):
    for _, tag in gmsh.model.getEntities(1):
        if gmsh.model.getType(1, tag) != "Circle":
            continue
        lo, hi = gmsh.model.getParametrizationBounds(1, tag)
        curvature = abs(gmsh.model.getCurvature(1, tag, (lo + hi) / 2)[0])
        if curvature >= 0.5:  # radii at or below 2 mm, including chamfer rims
            angle = gmsh.model.occ.getMass(1, tag) * curvature
            segments = max(2, int(np.ceil(angle / np.deg2rad(18))))
            gmsh.model.mesh.setTransfiniteCurve(tag, segments + 1)


def _generate_to_budget(gmsh, sector):
    """Adjust tangential and air sizes against the actual conformal cell count."""
    low, high = CELL_RANGE
    scale = 1.0
    for attempt in range(5):
        if attempt:
            gmsh.model.mesh.clear()
        gmsh.option.setNumber("Mesh.MeshSizeFactor", scale)
        _pair_periodic(gmsh, sector)
        gmsh.model.mesh.generate(3)
        _, blocks, _ = gmsh.model.mesh.getElements(3)
        count = sum(map(len, blocks))
        print(f"Mesh attempt {attempt + 1}: {count:,} cells, size factor {scale:.3f}", flush=True)
        if low <= count <= high:
            return
        # The effective dimension lies between two (layer faces) and three.
        scale *= np.clip((count / ((low + high) / 2)) ** 0.4, 0.75, 1.35)
    raise RuntimeError(f"Meshed {count} cells; target range is {low} to {high}")


def make_mesh(spec, bond, stage):
    import gmsh
    from mpi4py import MPI
    from dolfinx.io import gmshio

    gmsh.initialize()
    try:
        gmsh.model.add(spec.ID)
        cad = Partition(gmsh.model.occ, spec.GEOMETRY["sector_deg"], stage)
        area, volume = spec.build(cad, bond)
        _, children = cad.occ.fragment([cad.box], [e for _, e in cad.parts])
        cad.occ.synchronize()
        groups = {}
        for (name, _), entities in zip(cad.parts, children[1:], strict=True):
            for dim, tag in entities:
                if dim == 3:
                    if tag in groups:
                        raise ValueError("Overlapping solid volumes")
                    groups[tag] = name
        for _, tag in children[0]:
            groups.setdefault(tag, "air")
        fields = []
        for name, physical in TAGS.items():
            volumes = [tag for tag, material in groups.items() if material == name]
            if not volumes:
                continue
            gmsh.model.addPhysicalGroup(3, volumes, physical)
            size = SIZE_MM[name]
            meshfield = gmsh.model.mesh.field
            field = meshfield.add("Constant")
            meshfield.setNumbers(field, "VolumesList", volumes)
            meshfield.setNumber(field, "VIn", size)
            meshfield.setNumber(field, "VOut", SIZE_MM["air"])
            meshfield.setNumber(field, "IncludeBoundary", 1)
            fields.append(field)
        background = meshfield.add("Min")
        meshfield.setNumbers(background, "FieldsList", fields)
        meshfield.setAsBackgroundMesh(background)
        for option in ("MeshSizeExtendFromBoundary", "MeshSizeFromCurvature", "MeshSizeFromPoints"):
            gmsh.option.setNumber("Mesh." + option, 0)
        _resolve_fillets(gmsh)
        _generate_to_budget(gmsh, cad.sector)
        mesh, cells, _ = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=3)
        mesh.geometry.x[:] *= 0.001
        return mesh, cells, area, volume
    finally:
        gmsh.finalize()
