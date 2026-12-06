import { describe, expect, it } from "vitest";
import { isI2rReference } from "../../components/ProbeHud";
import { loadBundleFromDisk } from "./fixtures";
import {
  barycentric,
  clampBarycentric,
  inGroundSkin,
  interpolate,
  marginConsistent,
  marginStatus,
  obliquityDeg,
  readProbe,
  readVertexProbe,
  rotateZ,
  tileForward,
  tileInverse,
  tileNormal,
  tileWinding,
  toCylindrical,
  type Vec3,
} from "../probeMath";
import {
  BAR_NEG_FRACTION,
  barPosition,
  glslColormaps,
  hexToRgb,
  marginColor,
  marginFromTransfer,
  marginTransfer,
} from "../colorScale";
import { capturePose, SEGMENTS, storyFrame, TOTAL_FRAMES } from "../storyboard";
import { fmtLoss, fmtPctAdaptive, fmtSigned, fmtTempC, frameChipLabel, i2rReferenceShort, peakFrameIndex } from "../format";
import { MAGNET_FRAGMENT, TUBE_FRAGMENT } from "../shaders";
import type { DisplayTile, FieldName, FrameInfo } from "../types";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const closeV = (a: Vec3, b: Vec3, eps = 1e-9) => a.forEach((x, i) => close(x, b[i], eps));

const TILES: DisplayTile[] = [
  { rotate_z_deg: -15, reflect_z: false, field_sign: -1 },
  { rotate_z_deg: -15, reflect_z: true, field_sign: -1 },
  { rotate_z_deg: 0, reflect_z: false, field_sign: 1 },
  { rotate_z_deg: 0, reflect_z: true, field_sign: 1 },
  { rotate_z_deg: 15, reflect_z: false, field_sign: -1 },
  { rotate_z_deg: 15, reflect_z: true, field_sign: -1 },
];

describe("tile transforms", () => {
  it("rotateZ is counter-clockwise about +Z (matches mesh.rotate in the pipeline)", () => {
    closeV(rotateZ([1, 0, 3], 90), [0, 1, 3]);
    closeV(rotateZ([0, 1, 0], 90), [-1, 0, 0]);
  });

  it("tileInverse exactly undoes tileForward for every display tile and rotor angle", () => {
    const p: Vec3 = [49.2, -3.1, 2.7];
    for (const t of TILES) {
      for (const rotor of [0, 12.5, -40]) {
        closeV(tileInverse(tileForward(p, t, rotor), t, rotor), p, 1e-9);
      }
    }
  });

  it("mirrored tiles place the magnet in the lower rotor (z < 0)", () => {
    expect(tileForward([50, 0, 3], TILES[3])[2]).toBe(-3);
    expect(tileForward([50, 0, 3], TILES[2])[2]).toBe(3);
  });

  it("mirrored normals negate z and winding flips so faces stay outward", () => {
    closeV(tileNormal([0, 0, 1], TILES[3]), [0, 0, -1]);
    expect(tileWinding(1, 2, 3, TILES[3])).toEqual([1, 3, 2]);
    expect(tileWinding(1, 2, 3, TILES[2])).toEqual([1, 2, 3]);
    // Geometric check: the reflected triangle's winding normal equals the reflected outward normal.
    const a: Vec3 = [50, 0, 4];
    const b: Vec3 = [51, 0, 4];
    const c: Vec3 = [50, 1, 4]; // CCW seen from +z, outward normal +z (top face)
    const t = TILES[3];
    const [i0, i1, i2] = tileWinding(0, 1, 2, t);
    const P = [a, b, c].map((v) => tileForward(v, t));
    const u = P[i1].map((x, k) => x - P[i0][k]);
    const v = P[i2].map((x, k) => x - P[i0][k]);
    const nz = u[0] * v[1] - u[1] * v[0];
    expect(Math.sign(nz)).toBe(Math.sign(tileNormal([0, 0, 1], t)[2]));
  });

  it("toCylindrical reports r, theta in degrees, z", () => {
    const c = toCylindrical([0, 50, -2]);
    close(c.r_mm, 50);
    close(c.theta_deg, 90);
    close(c.z_mm, -2);
  });
});

describe("barycentric interpolation", () => {
  const a: Vec3 = [0, 0, 0];
  const b: Vec3 = [2, 0, 0];
  const c: Vec3 = [0, 2, 0];

  it("recovers vertex, edge and interior weights", () => {
    closeV(barycentric(a, a, b, c), [1, 0, 0]);
    closeV(barycentric(b, a, b, c), [0, 1, 0]);
    closeV(barycentric([1, 1, 0], a, b, c), [0, 0.5, 0.5]);
    closeV(barycentric([0.5, 0.5, 0], a, b, c), [0.5, 0.25, 0.25]);
  });

  it("projects off-plane hits onto the triangle", () => {
    closeV(barycentric([0.5, 0.5, 0.3], a, b, c), [0.5, 0.25, 0.25]);
  });

  it("is linear: interpolating Hk90 and H_rev then subtracting equals interpolating margin", () => {
    const hk = [600, 520, 480];
    const hr = [500, 540, 470];
    const margin = hk.map((x, i) => x - hr[i]);
    const w = barycentric([0.6, 0.7, 0], a, b, c);
    close(interpolate(hk, [0, 1, 2], w) - interpolate(hr, [0, 1, 2], w), interpolate(margin, [0, 1, 2], w), 1e-9);
  });

  it("clamps slightly negative edge weights and renormalizes", () => {
    const w = clampBarycentric([1.02, -0.02, 0]);
    closeV(w, [1, 0, 0]);
    expect(w.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
  });

  it("degenerate triangles snap to the first vertex instead of producing NaN", () => {
    closeV(barycentric([1, 1, 1], a, a, a), [1, 0, 0]);
  });
});

describe("derived probe quantities", () => {
  it("obliquity matches the producer: atan2(H_perp, max(H_rev, 0)), 0 only when both vanish", () => {
    close(obliquityDeg(100, 100), 45);
    close(obliquityDeg(516.7776, 233.89163), (Math.atan2(233.89163, 516.7776) * 180) / Math.PI);
    // Pure transverse field is 90 deg, exactly as build_bundles.py writes it.
    expect(obliquityDeg(0, 250)).toBe(90);
    close(obliquityDeg(1.0, 500), (Math.atan2(500, 1) * 180) / Math.PI);
    close(obliquityDeg(0.4, 500), (Math.atan2(500, 0.4) * 180) / Math.PI);
    expect(obliquityDeg(-30, 250)).toBe(90); // reverse field is clipped at zero
    expect(obliquityDeg(0, 0)).toBe(0);
    expect(obliquityDeg(-5, 0)).toBe(0);
    expect(obliquityDeg(NaN, 10)).toBeNaN();
  });

  it("knee status is tri-state and never maps NaN to safe", () => {
    expect(marginStatus(-0.01)).toBe("violation");
    expect(marginStatus(0)).toBe("at_knee");
    expect(marginStatus(-0)).toBe("at_knee");
    expect(marginStatus(0.01)).toBe("safe");
    expect(marginStatus(NaN)).toBe("unknown");
    expect(marginStatus(Infinity)).toBe("unknown");
  });

  it("margin identity holds for a published preset snapshot (worst corner, N52 bulk 20 C)", () => {
    expect(marginConsistent(607.08417, 516.7776, 90.30658)).toBe(true);
    expect(marginConsistent(607.08417, 516.7776, 95)).toBe(false);
    expect(marginConsistent(NaN, 1, 1)).toBe(false);
  });

  it("flags the 15 um machined skin", () => {
    expect(inGroundSkin(0)).toBe(true);
    expect(inGroundSkin(15)).toBe(true);
    expect(inGroundSkin(15.01)).toBe(false);
  });

  it("readProbe interpolates every field and the sector-local coordinates", () => {
    const fields = {
      temp_C: [100, 110, 120],
      H_rev_axial_kAm: [300, 320, 340],
      H_perp_kAm: [10, 20, 30],
      Pc: [1, 1, 1],
      Hk90_kAm: [280, 300, 320],
      margin_kAm: [-20, -20, -20],
      f_sw: [0.5, 0.6, 0.7],
    } as Record<FieldName, number[]>;
    const src = {
      positions: [50, 0, 2, 52, 0, 2, 50, 2, 2],
      dist_to_surface_um: [0, 20, 40],
      fields,
    };
    const r = readProbe(src, [0, 1, 2], [0.5, 0.25, 0.25]);
    close(r.fields.temp_C, 107.5);
    close(r.fields.margin_kAm, -20);
    expect(r.margin_consistent).toBe(true);
    close(r.depth_um, 15);
    expect(r.ground_skin).toBe(true);
    close(r.local.z_mm, 2);
    close(r.local.r_mm, Math.hypot(50.5, 0.5));
    const v = readVertexProbe(src, 2);
    close(v.fields.f_sw, 0.7);
    expect(v.ground_skin).toBe(false);
  });
});

describe("shaders", () => {
  const literalSmoothsteps = (src: string) =>
    Array.from(src.matchAll(/smoothstep\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,/g)).map((m) => [Number(m[1]), Number(m[2])]);

  it("every literal smoothstep has edge0 < edge1 (GLSL ES leaves the reverse undefined)", () => {
    const edges = [...literalSmoothsteps(TUBE_FRAGMENT), ...literalSmoothsteps(MAGNET_FRAGMENT)];
    expect(edges.length).toBeGreaterThan(0);
    for (const [e0, e1] of edges) expect(e0).toBeLessThan(e1);
    expect(TUBE_FRAGMENT).toContain("1.0 - smoothstep(0.95, 1.0, vU)");
  });

  it("pulses travel toward decreasing arc length, which is +B for the exported lines", () => {
    expect(TUBE_FRAGMENT).toMatch(/fract\(vArc \/ 7\.0 \+ uTime \* 0\.5 \+ vSeed\)/);
  });
});

describe("color scale", () => {
  it("is anchored at 0 kA/m with a discontinuity between demag and safe", () => {
    expect(marginTransfer(0)).toBe(0);
    expect(marginTransfer(-1e-9)).toBeLessThanOrEqual(0);
    expect(marginColor(0)).toEqual(hexToRgb("#38BDF8"));
    expect(marginColor(-1e-6).map((x) => Math.round(x * 255))).toEqual([255, 138, 101]);
    expect(marginColor(-80)).toEqual(hexToRgb("#C81E1E"));
    expect(marginColor(-500)).toEqual(hexToRgb("#C81E1E"));
    expect(marginColor(350)).toEqual(hexToRgb("#1B4965"));
  });

  it("transfer is monotonic and invertible across the display domain", () => {
    let prev = -Infinity;
    for (let m = -80; m <= 350; m += 2.5) {
      const t = marginTransfer(m);
      expect(t).toBeGreaterThanOrEqual(prev);
      prev = t;
      close(marginFromTransfer(t), m, 1e-6);
    }
  });

  it("gives the hot +15..+200 kA/m band at least 40% of the safe ramp", () => {
    expect(marginTransfer(200) - marginTransfer(15)).toBeGreaterThan(0.4);
    expect(-marginTransfer(-63)).toBeGreaterThan(0.8);
  });

  it("legend places the knee at the negative/positive split", () => {
    close(barPosition(0), BAR_NEG_FRACTION);
    close(barPosition(-80), 0);
    close(barPosition(350), 1);
  });

  it("generated GLSL contains every ramp and no NaN constants", () => {
    const src = glslColormaps();
    expect(src).toContain("vec3 marginColor(float m)");
    expect(src).toContain("vec3 fluxColor(float b)");
    expect(src).not.toMatch(/NaN|Infinity/);
  });
});

describe("capture storyboard", () => {
  it("segments tile 0..599 with no gaps", () => {
    expect(SEGMENTS[0].start).toBe(0);
    expect(SEGMENTS[SEGMENTS.length - 1].end).toBe(TOTAL_FRAMES - 1);
    for (let i = 1; i < SEGMENTS.length; i++) expect(SEGMENTS[i].start).toBe(SEGMENTS[i - 1].end + 1);
  });

  it("uses the specified solved states at the specified frames", () => {
    expect(storyFrame(60).state).toBe("n52_catalog__finished__0");
    expect(storyFrame(170).state).toBe("n52_catalog__finished__1");
    expect(storyFrame(220).state).toBe("n52_catalog__finished__2");
    expect(storyFrame(270).state).toBe("n52_catalog__finished__4");
    expect(storyFrame(390).state).toBe("n49m_hree_free__finished__2");
    expect(storyFrame(450).state).toBe("n49m_hree_free__finished__4");
    expect(storyFrame(540).state).toBe("n49m_hree_free__finished__7");
  });

  it("snaps to exactly one solved state on every one of the 600 frames (no cross-grade blend)", () => {
    for (let f = 0; f < TOTAL_FRAMES; f++) {
      const s = storyFrame(f);
      expect(s.state).toBe(s.segment.state);
      expect(s.state.startsWith(s.segment.grade)).toBe(true);
    }
    // The N52 -> N49M swap lands cleanly on its first frame.
    expect(storyFrame(329).state).toBe("n52_catalog__finished__4");
    expect(storyFrame(330).state).toBe("n49m_hree_free__finished__2");
  });

  it("cutaway is closed at both loop ends and open through the peak and swap", () => {
    expect(storyFrame(0).cutFade).toBe(0);
    expect(storyFrame(599).cutFade).toBe(0);
    expect(storyFrame(270).cutFade).toBe(1);
    expect(storyFrame(390).cutFade).toBe(1);
  });

  it("camera orbit is periodic: frame 0 equals frame 600", () => {
    const home = { azimuthDeg: 38, elevationDeg: 27, distance: 98 };
    const p0 = capturePose(0, home);
    const u = (600 / TOTAL_FRAMES) * Math.PI * 2;
    close(home.azimuthDeg + 15 * Math.sin(u), p0.azimuthDeg, 1e-9);
    close(p0.distance, home.distance);
    // Small step continuity across the seam.
    const p599 = capturePose(599, home);
    expect(Math.abs(p599.azimuthDeg - p0.azimuthDeg)).toBeLessThan(0.2);
  });

  it("is deterministic and clamps out-of-range frames", () => {
    expect(storyFrame(-5).frame).toBe(0);
    expect(storyFrame(10_000).frame).toBe(599);
    expect(storyFrame(333)).toEqual(storyFrame(333));
  });
});

describe("formatting", () => {
  it("labels only the exact I²R reference state as baseline, not other zero-delta states", () => {
    const { states } = loadBundleFromDisk("thin_arc_axial");
    const reference = states.n52_catalog__finished__2;
    expect(reference.summary.i2r_winding_heat_delta_pct).toBe(0);
    expect(isI2rReference(reference)).toBe(true);
    for (const key of ["n49m_hree_free__finished__2", "n52_catalog__bulk__2", "n52_catalog__finished__1"]) {
      const state = states[key];
      expect(isI2rReference({ ...state, summary: { ...state.summary, i2r_winding_heat_delta_pct: 0 } })).toBe(false);
    }
  });

  it("uses a typographic minus and adaptive percentage precision", () => {
    expect(fmtSigned(-60.7)).toBe("−60.7");
    expect(fmtSigned(111.36)).toBe("+111.4");
    expect(fmtPctAdaptive(-34.6789)).toBe("−34.7%");
    expect(fmtPctAdaptive(-0.2412)).toBe("−0.24%");
    expect(fmtPctAdaptive(NaN)).toBe("n/a");
    expect(i2rReferenceShort("N52 finished, 105 C, frame 2")).toBe("N52\u00A0105\u00A0°C");
    expect(fmtTempC(105)).toBe("105\u00A0°C");
  });

  it("prints losses as positive magnitudes, never a double negative", () => {
    expect(fmtLoss(34.684)).toBe("34.7% loss");
    expect(fmtLoss(0.2441)).toBe("0.24% loss");
    expect(fmtLoss(1.2021, "B1 loss")).toBe("1.20% B1 loss");
    expect(fmtLoss(5.938, "B1 loss")).toBe("5.94% B1 loss");
    expect(fmtLoss(-0.5)).toBe("0.50% gain");
    expect(fmtLoss(NaN)).toBe("n/a");
    for (const x of [34.684, 0.2441, 1.2021, 5.938]) expect(fmtLoss(x)).not.toMatch(/[−-]/);
  });

  it("derives the axial keyframe chip labels from manifest frames", () => {
    const frames: FrameInfo[] = [
      [20, 0, "20 C Cold Baseline"],
      [75, 0, "75 C Warm Cruise"],
      [105, 0, "105 C Continuous Hot"],
      [105, 45, "105 C Overload Pulse (50%)"],
      [105, 90, "105 C Peak Fault Pulse"],
      [105, 0, "105 C Post-Fault Recoil"],
      [60, 0, "60 C Cooldown Recoil"],
      [20, 0, "20 C Cold Return"],
    ].map(([t, h, label], i) => ({
      time_ms: i * 1.5,
      target_C: t as number,
      external_field_kAm: h as number,
      label: label as string,
      rotor_angle_deg: 0,
    }));
    expect(frames.map((_, i) => frameChipLabel(frames, i, "axial_flux"))).toEqual([
      "20 C",
      "75 C",
      "105 C",
      "+45 kA/m",
      "Peak",
      "Recoil",
      "60 C",
      "Return",
    ]);
    expect(peakFrameIndex(frames, "axial_flux")).toBe(4);
  });
});
