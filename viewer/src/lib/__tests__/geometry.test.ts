import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  buildShellTiles,
  buildStreamlineTubes,
  catmullRomResample,
  isMidplaneSheet,
  smoothStreamline,
  TUBE_RADIAL_SEGMENTS,
  TUBE_MAX_TURN_DEG,
  TUBE_RADIUS_MM,
  tubePieces,
  tubeSafeVertices,
} from "../geometry";
import type { DecodedStreamlines } from "../types";
import { loadBundleFromDisk } from "./fixtures";

const loadThinArc = () => loadBundleFromDisk("thin_arc_axial");

/** Turn angles (deg) between consecutive segments of a polyline. */
function turnsDeg(pts: THREE.Vector3[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < pts.length - 1; i++) {
    const a = pts[i].clone().sub(pts[i - 1]).normalize();
    const b = pts[i + 1].clone().sub(pts[i]).normalize();
    out.push((Math.acos(Math.min(1, Math.max(-1, a.dot(b)))) * 180) / Math.PI);
  }
  return out;
}

/** Fraction of triangles whose geometric normal agrees with the mean of its vertex normals. */
function outwardFraction(g: THREE.BufferGeometry): { outward: number; total: number } {
  const pos = g.getAttribute("position");
  const nor = g.getAttribute("normal");
  const idx = g.getIndex()!;
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const n = new THREE.Vector3();
  const tmp = new THREE.Vector3();
  let outward = 0;
  const total = idx.count / 3;
  for (let t = 0; t < total; t++) {
    const [i0, i1, i2] = [idx.getX(3 * t), idx.getX(3 * t + 1), idx.getX(3 * t + 2)];
    a.fromBufferAttribute(pos, i0);
    b.fromBufferAttribute(pos, i1);
    c.fromBufferAttribute(pos, i2);
    const face = new THREE.Vector3().subVectors(b, a).cross(tmp.subVectors(c, a));
    n.set(0, 0, 0);
    for (const i of [i0, i1, i2]) n.add(new THREE.Vector3().fromBufferAttribute(nor, i));
    if (face.dot(n) > 0) outward++;
  }
  return { outward, total };
}

function helixLines(): DecodedStreamlines {
  const pts: number[] = [];
  const offsets = [0];
  const B: number[] = [];
  // A helix, a straight segment along -z, and a hairpin: tangents in every octant.
  const lines: [number, number, number][][] = [
    Array.from({ length: 40 }, (_, i) => [6 * Math.cos(i * 0.3), 6 * Math.sin(i * 0.3), 0.4 * i] as [number, number, number]),
    Array.from({ length: 8 }, (_, i) => [1, 2, -1.5 * i] as [number, number, number]),
    Array.from({ length: 21 }, (_, i) => {
      const u = (i / 20) * Math.PI;
      return [5 * Math.sin(u), 0.2 * i, 5 * Math.cos(u)] as [number, number, number];
    }),
  ];
  for (const line of lines) {
    for (const p of line) {
      pts.push(...p);
      B.push(0.5);
    }
    offsets.push(pts.length / 3);
  }
  return {
    offsets: new Uint32Array(offsets),
    positions: new Float32Array(pts),
    B_mag_T: new Float32Array(B),
    lineCount: lines.length,
  };
}

describe("streamline tubes", () => {
  it("tubeSafeVertices keeps endpoints, drops reversal spikes and sub-2r jitter, and nothing else", () => {
    const v = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z);
    // Smooth arc: untouched.
    const arc = Array.from({ length: 12 }, (_, i) => v(10 * Math.cos(i * 0.1), 10 * Math.sin(i * 0.1)));
    expect(tubeSafeVertices(arc, 0.14)).toEqual(arc.map((_, i) => i));
    // A 170 deg spike at index 3 and a 0.02 mm stutter at index 6.
    const spiky = [v(0, 0), v(1, 0), v(2, 0), v(3, 0.05), v(2.1, 0.1), v(3.2, 0.1), v(3.22, 0.1), v(4.2, 0.1), v(5.2, 0.1)];
    const kept = tubeSafeVertices(spiky, 0.14);
    expect(kept[0]).toBe(0);
    expect(kept[kept.length - 1]).toBe(spiky.length - 1);
    expect(kept).not.toContain(6);
    for (let k = 1; k < kept.length - 1; k++) {
      const a = spiky[kept[k]].clone().sub(spiky[kept[k - 1]]).normalize();
      const b = spiky[kept[k + 1]].clone().sub(spiky[kept[k]]).normalize();
      expect(a.dot(b)).toBeGreaterThanOrEqual(Math.cos(Math.PI / 2) - 1e-12);
    }
  });

  it("wind every triangle outward on synthetic helix, straight and hairpin lines", () => {
    for (const radius of [TUBE_RADIUS_MM.axial_flux, TUBE_RADIUS_MM.radial_flux, 0.14]) {
      const g = buildStreamlineTubes(helixLines(), { radius, radialSegments: TUBE_RADIAL_SEGMENTS });
      const { outward, total } = outwardFraction(g);
      expect(total).toBeGreaterThan(0);
      expect(outward).toBe(total);
    }
  });

  it.each(["thin_arc_axial", "gl80_outrunner"] as const)(
    "wind every spline-smoothed filament triangle outward on all 32 %s states",
    (id) => {
      const bundle = loadBundleFromDisk(id);
      const radius = TUBE_RADIUS_MM[bundle.manifest.topology];
      const states = Object.values(bundle.states);
      expect(states).toHaveLength(32);
      let total = 0;
      for (const state of states) {
        const g = buildStreamlineTubes(state.streamlines, { radius, radialSegments: TUBE_RADIAL_SEGMENTS });
        const r = outwardFraction(g);
        expect(r.outward).toBe(r.total);
        total += r.total;
      }
      expect(total).toBeGreaterThan(32 * 40 * TUBE_RADIAL_SEGMENTS);
    },
    60000,
  );

  it("Catmull-Rom resampling passes through every control point and keeps exact endpoints", () => {
    const v = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z);
    const ctrl = [v(0, 0), v(1, 0.2), v(2, 1.1), v(2.5, 2.4), v(2.2, 3.6)];
    const b = [0.1, 0.3, 0.6, 0.4, 0.2];
    const out = catmullRomResample(ctrl, b, 0.2);
    expect(out.pts[0].equals(ctrl[0])).toBe(true);
    expect(out.pts[out.pts.length - 1].equals(ctrl[ctrl.length - 1])).toBe(true);
    let k = 0;
    for (let i = 0; i < out.pts.length && k < ctrl.length; i++) {
      if (out.pts[i].equals(ctrl[k])) {
        expect(out.values[i]).toBe(b[k]);
        k++;
      }
    }
    expect(k).toBe(ctrl.length);
    expect(out.pts.length).toBeGreaterThan(3 * ctrl.length);
    // |B| stays within each span's endpoint values (linear interpolation, no overshoot).
    for (const x of out.values) {
      expect(x).toBeGreaterThanOrEqual(0.1);
      expect(x).toBeLessThanOrEqual(0.6);
    }
  });

  it.each(["thin_arc_axial", "gl80_outrunner"] as const)("smoothing removes sharp kinks inside every swept %s tube piece", (id) => {
    const bundle = loadBundleFromDisk(id);
    const radius = TUBE_RADIUS_MM[bundle.manifest.topology];
    let pieceWorst = 0;
    const smoothTurns: number[] = [];
    for (const state of Object.values(bundle.states)) {
      const L = state.streamlines;
      for (let l = 0; l < L.lineCount; l++) {
        const raw: THREE.Vector3[] = [];
        for (let i = L.offsets[l]; i < L.offsets[l + 1]; i++) {
          raw.push(new THREE.Vector3(L.positions[3 * i], L.positions[3 * i + 1], L.positions[3 * i + 2]));
        }
        const smooth = smoothStreamline(L, l, radius);
        // Exact endpoints survive cleaning and smoothing.
        expect(smooth.pts[0].equals(raw[0])).toBe(true);
        expect(smooth.pts[smooth.pts.length - 1].equals(raw[raw.length - 1])).toBe(true);
        // A tube is only ever swept through turns it can take without folding;
        // sharper traced turns are tube breaks (the path itself is kept).
        for (const [from, to] of tubePieces(smooth.pts.length, smooth.breaks)) {
          const t = turnsDeg(smooth.pts.slice(from, to + 1));
          for (const x of t) {
            smoothTurns.push(x);
            pieceWorst = Math.max(pieceWorst, x);
          }
        }
      }
    }
    smoothTurns.sort((a, b) => a - b);
    // 90% of sample-to-sample turns inside a swept piece are gentle.
    const p90 = smoothTurns[Math.floor(0.9 * (smoothTurns.length - 1))];
    expect(p90).toBeLessThan(20);
    expect(pieceWorst).toBeLessThanOrEqual(TUBE_MAX_TURN_DEG + 1e-9);
  });
});

describe("shell tiling", () => {
  it("the axial air-gap midplane sheet keeps geometry on all three rotations", () => {
    const bundle = loadThinArc();
    const gap = bundle.meshes.air_gap_surface;
    const meta = bundle.manifest.geometry_meta;
    expect(isMidplaneSheet(gap)).toBe(true);
    const tiles = buildShellTiles(gap, meta.display_tiles, meta.sector_deg);
    expect(tiles).toHaveLength(3);
    for (const t of tiles) {
      expect(meta.display_tiles[t.tileIndex].reflect_z).toBe(false);
      expect(t.geometry.getIndex()!.count).toBeGreaterThan(0);
      // Nothing of the sheet is lost to seam culling against the skipped mirror.
      expect(t.geometry.getIndex()!.count).toBe(3 * gap.triangleCount);
    }
  });

  it("non-midplane shells still cull their internal z = 0 and sector seams", () => {
    const bundle = loadThinArc();
    const meta = bundle.manifest.geometry_meta;
    const stator = bundle.meshes.stator_shell;
    expect(isMidplaneSheet(stator)).toBe(false);
    const tiles = buildShellTiles(stator, meta.display_tiles, meta.sector_deg);
    expect(tiles).toHaveLength(meta.display_tiles.length);
    for (const t of tiles) expect(t.geometry.getIndex()!.count).toBeGreaterThan(0);
  });
});
