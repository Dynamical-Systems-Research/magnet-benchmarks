"""Axial single-pole model. Dimensions for CAD are in mm."""

import numpy as np

ID = "thin_arc_axial"
GEOMETRY = dict(
    r_in=40.0,
    r_out=58.0,
    arc_deg=12.0,
    pole_pitch_deg=15.0,
    poles=24,
    slots=0,
    magnet_mm=2.0,
    corner_fillet_mm=1.5,
    edge_break_mm=0.35,
    z_face_mm=2.0,
    stator_r_mm=[36.0, 62.0],
    stator_z_mm=[-1.0, 1.0],
    iron_r_mm=[38.0, 60.0],
    iron_thickness_mm=2.0,
    z_seat_mm=[4.0, 4.1],
    air_r_mm=[30.0, 68.0],
    air_z_mm=[0.0, 14.0],
    sector_deg=15.0,
)
FRAMES = [
    dict(time_ms=t, target_C=temp, external_field_kAm=h, label=label, rotor_angle_deg=0.0)
    for t, temp, h, label in [
        (0.0, 20.0, 0.0, "20 C Cold Baseline"),
        (1.5, 75.0, 0.0, "75 C Warm Cruise"),
        (3.0, 105.0, 0.0, "105 C Continuous Hot"),
        (4.5, 105.0, 45.0, "105 C Overload Pulse (50%)"),
        (6.0, 105.0, 90.0, "105 C Peak Fault Pulse"),
        (7.5, 105.0, 0.0, "105 C Post-Fault Recoil"),
        (9.0, 60.0, 0.0, "60 C Cooldown Recoil"),
        (10.0, 20.0, 0.0, "20 C Cold Return"),
    ]
]


def axial_magnet(path):
    from build123d import (
        Axis,
        BuildLine,
        BuildPart,
        BuildSketch,
        CenterArc,
        Line,
        Plane,
        chamfer,
        extrude,
        fillet,
        make_face,
        export_brep,
    )

    with BuildPart() as part:
        with BuildSketch(Plane.XY.offset(2)):
            with BuildLine():
                outer = CenterArc((0, 0), 58, -6, 12)
                inner = CenterArc((0, 0), 40, 6, -12)
                Line(outer @ 1, inner @ 0)
                Line(inner @ 1, outer @ 0)
            make_face()
        extrude(amount=2)
        fillet(part.edges().filter_by(Axis.Z), 1.5)
        rims = [e for e in part.edges() if e.bounding_box().size.Z < 1e-7]
        chamfer(rims, 0.35)
    if not export_brep(part.part, str(path)):
        raise RuntimeError("B-rep export failed")
    return part.part.area, part.part.volume


def build(cad, bond):
    cad.enclosure(30, 68, 14)
    path = cad.stage / "arc.brep"
    area, volume = axial_magnet(path)
    magnet = cad.occ.importShapes(str(path))[0]
    # Partition only the magnet. Its exterior B-rep still supplies the exact
    # fillet/chamfer distances; internal mesh interfaces are not machined faces.
    planes = [(2, cad.occ.addRectangle(35, -10, z, 30, 20)) for z in (2 + 2 / 3, 2 + 4 / 3)]
    result, fragments = cad.occ.fragment([magnet], planes)
    layers = [e for e in fragments[0] if e[0] == 3]
    if len(layers) != 3:
        raise RuntimeError("Expected three axial magnet layers")
    cad.occ.remove([e for e in result if e[0] == 2], recursive=True)
    for layer in layers:
        cad.add("magnet", layer)
    cad.ring("stator", 36, 62, 0, 1)
    cad.ring("rotor", 38, 60, 4 + bond, 2)
    if bond:
        # Bond follows the actual planar seat footprint of the chamfered magnet.
        cad.occ.synchronize()
        import gmsh

        faces = gmsh.model.getBoundary(layers, oriented=False)
        seat = max(faces, key=lambda f: cad.occ.getCenterOfMass(*f)[2])
        extruded = cad.occ.extrude([seat], 0, 0, bond)
        cad.add("bond", next(entity for entity in extruded if entity[0] == 3))
    cad.ring("gap", 40, 58, 1, 1)
    return area * 1e-6, volume * 1e-9


def midplane_potential(x, demand):
    # H = -grad(phi). Negative gap potential opposes a +z magnet.
    # The cosine changes sign under pole translation and vanishes at both seams.
    radius = np.hypot(x[0], x[1])
    window = np.clip(np.minimum((radius - 0.030) / 0.010, (0.068 - radius) / 0.010), 0.0, 1.0)
    return -window * demand * 1000 * 0.002 * np.cos(12 * np.arctan2(x[1], x[0]))
