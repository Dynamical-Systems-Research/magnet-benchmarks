"""Fixed stator and a conformal partition at every retained rotor-pole edge."""

import json
from pathlib import Path

import numpy as np

ID = "gl80_outrunner"
TRACE = json.loads((Path(__file__).parent / "data/gl80_steel10_2000_trace.json").read_text())
PITCH = 360 / 42
ARC = PITCH * 5 / 6
GEOMETRY = dict(
    poles=42,
    slots=36,
    r_stator_in=29.0,
    r_slot_bot=31.504,
    r_shoe_in=39.8,
    r_gap_stator=40.3,
    gap=0.7,
    r_mag_in=41.0,
    r_mag_out=42.0,
    r_rotor_out=43.0,
    stack=10.0,
    air_z_mm=[0.0, 11.0],
    air_r_mm=[26.0, 47.0],
    sector_deg=60.0,
    pole_pitch_deg=PITCH,
    pole_arc_deg=ARC,
    tooth_frac=30 / 84,
    shoe_frac=54 / 84,
    turns=TRACE["turns"],
    R_phase_ohm=TRACE["R_phase_ohm"],
    rpm=TRACE["rpm"],
)
FRAMES = [
    dict(
        row,
        target_C=105.0,
        rotor_angle_deg=row["time_ms"] * 0.001 * TRACE["rpm"] * 6,
        label=f"Fault at {row['time_ms']:.2f} ms",
    )
    for row in TRACE["frames"]
]


def pole(theta_deg, rotor_angle):
    relative = (np.asarray(theta_deg) - rotor_angle) / PITCH
    number = np.floor(relative + 0.5).astype(int)
    active = abs(relative - number) < ARC / (2 * PITCH) - 1e-12
    return active, np.where(active, (-1.0) ** number, 0.0)


def ring_edges_deg():
    """Unique CAD cuts for the union of the eight exact pole masks."""
    edges = {-30.0, 30.0}
    for row in FRAMES:
        for n in range(-10, 11):
            for delta in (-ARC / 2, ARC / 2):
                edge = round(row["rotor_angle_deg"] + n * PITCH + delta, 9)
                if -30 < edge < 30:
                    edges.add(edge)
    return np.array(sorted(edges))


def build(cad, bond):
    cad.enclosure(26, 47, 11)
    cad.ring("air", 26, 47, 5, 6)
    cad.ring("rotor", 42 + bond, 43 + bond, 0, 5)
    if bond:
        cad.ring("bond", 42, 42 + bond, 0, 5)
    cad.ring("stator", 29, 31.504, 0, 5)
    # Split each coil window into its two tooth-coil sides.
    for tooth in range(-3, 4):
        center = 10 * tooth
        for tag, lo, hi, width in [
            ("stator", 31.504, 39.8, 10 * 30 / 84),
            ("stator", 39.8, 40.3, 10 * 54 / 84),
        ]:
            cad.ring(tag, lo, hi, 0, 5, center - width / 2, center + width / 2)
        for sign in [-1, 1]:
            end = center + sign * 5
            start = center + sign * 5 * 30 / 84
            cad.ring("coil", 31.504, 39.8, 0, 5, min(start, end), max(start, end))
    edges = ring_edges_deg()
    for left, right in zip(edges, edges[1:]):
        # The internal cylinder guarantees two radial element layers even in
        # coarse meshes. All eight poses retain their exact angular interfaces.
        for inner, outer in ((41.0, 41.5), (41.5, 42.0)):
            cad.ring("ring", inner, outer, 0, 5, left, right)
    cad.ring("gap", 40.3, 41, 0, 5)
    angle = np.deg2rad(ARC)
    face = 0.5 * (42**2 - 41**2) * angle
    return (2 * face + 10 * (2 + 83 * angle)) * 1e-6, face * 10e-9


def slot_density(points, ampere_turns):
    """Concentrated tooth winding from the 21-pair electrical slot star.

    Each slot side carries the adjacent tooth's ampere-turns divided by
    its own cross-section. Phase A has its positive axis at tooth zero.
    """
    theta = np.rad2deg(np.arctan2(points[:, 1], points[:, 0]))
    tooth = np.floor(theta / 10 + 0.5).astype(int)
    # The six 60-degree electrical phase belts are A+, C-, B+, A-, C+, B-.
    # Integer arithmetic gives the same half-open belt at every repeated slot.
    belt = ((210 * tooth + 30) // 60) % 6
    phase = np.array([0, 2, 1, 0, 2, 1])[belt]
    sense = (-1.0) ** belt * np.sign(theta - tooth * 10)
    area = 0.5 * (0.0398**2 - 0.031504**2) * np.deg2rad(5 * (1 - 30 / 84))
    return np.asarray(ampere_turns)[phase] * sense / area
