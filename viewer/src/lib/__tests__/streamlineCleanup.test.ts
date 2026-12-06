import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  arrowStations,
  buildStreamlineGeometry,
  cleanPolyline,
  smoothStreamline,
  TUBE_RADIAL_SEGMENTS,
  TUBE_RADIUS_MM,
} from "../geometry";
import type { DecodedStreamlines } from "../types";
import { loadBundleFromDisk } from "./fixtures";

function rawLine(L: DecodedStreamlines, l: number): THREE.Vector3[] {
  const out: THREE.Vector3[] = [];
  for (let i = L.offsets[l]; i < L.offsets[l + 1]; i++) {
    out.push(new THREE.Vector3(L.positions[3 * i], L.positions[3 * i + 1], L.positions[3 * i + 2]));
  }
  return out;
}

function arcOf(pts: THREE.Vector3[]): number {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += pts[i].distanceTo(pts[i - 1]);
  return s;
}

/** Fraction of triangles whose geometric normal agrees with the mean of its vertex normals. */
function outward(g: THREE.BufferGeometry): { outward: number; total: number } {
  const pos = g.getAttribute("position");
  const nor = g.getAttribute("normal");
  const idx = g.getIndex()!;
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  let ok = 0;
  const total = idx.count / 3;
  for (let t = 0; t < total; t++) {
    const ids = [idx.getX(3 * t), idx.getX(3 * t + 1), idx.getX(3 * t + 2)];
    a.fromBufferAttribute(pos, ids[0]);
    b.fromBufferAttribute(pos, ids[1]);
    c.fromBufferAttribute(pos, ids[2]);
    const face = new THREE.Vector3().subVectors(b, a).cross(new THREE.Vector3().subVectors(c, a));
    const n = new THREE.Vector3();
    for (const i of ids) n.add(new THREE.Vector3().fromBufferAttribute(nor, i));
    if (face.dot(n) > 0) ok++;
  }
  return { outward: ok, total };
}

/** +B tangent (decreasing index) of the ORIGINAL bundle.bin segment nearest to p. */
function nearestOriginalPlusB(raw: THREE.Vector3[], p: THREE.Vector3): THREE.Vector3 {
  let best = Infinity;
  let bi = 0;
  const q = new THREE.Vector3();
  for (let i = 0; i < raw.length - 1; i++) {
    new THREE.Line3(raw[i], raw[i + 1]).closestPointToPoint(p, true, q);
    const d = q.distanceTo(p);
    if (d < best) {
      best = d;
      bi = i;
    }
  }
  return new THREE.Vector3().subVectors(raw[bi], raw[bi + 1]).normalize();
}

describe("streamline cleanup never collapses traced loops into chords", () => {
  it("cleanPolyline removes an isolated micro-jitter spike and keeps a full-step loop intact", () => {
    const v = (x: number, y: number) => new THREE.Vector3(x, y, 0);
    // 0.1 mm reversal spike at index 3 on a straight run.
    const spiky = [v(0, 0), v(1, 0), v(2, 0), v(2.1, 0.02), v(2.05, 0.01), v(3, 0), v(4, 0), v(5, 0)];
    expect(cleanPolyline(spiky)).not.toContain(3);
    // A traced loop with full-length steps and >90 deg turns: nothing is trimmed.
    const loop = Array.from({ length: 12 }, (_, i) => v(Math.cos(i * 2.1), Math.sin(i * 2.1)));
    expect(cleanPolyline(loop)).toEqual(loop.map((_, i) => i));
  });

  it.each(["thin_arc_axial", "gl80_outrunner"] as const)(
    "%s, all 32 states: no 2-point collapse, outward tubes, every +B cone agrees with the traced segment",
    (id) => {
      const bundle = loadBundleFromDisk(id);
      const radius = TUBE_RADIUS_MM[bundle.manifest.topology];
      const states = Object.values(bundle.states);
      expect(states).toHaveLength(32);
      let cones = 0;
      let lines = 0;
      let worstDot = 1;
      for (const state of states) {
        const L = state.streamlines;
        const raws: THREE.Vector3[][] = [];
        for (let l = 0; l < L.lineCount; l++) {
          const raw = rawLine(L, l);
          raws.push(raw);
          const kept = cleanPolyline(raw);
          // (a) never collapses: no 2-point chord, point and arc-length floors hold.
          expect(kept.length).toBeGreaterThan(2);
          expect(kept.length).toBeGreaterThanOrEqual(Math.max(4, Math.floor(raw.length * 0.6)));
          expect(arcOf(kept.map((i) => raw[i]))).toBeGreaterThanOrEqual(0.75 * arcOf(raw) - 1e-9);
          expect(smoothStreamline(L, l, radius).pts.length).toBeGreaterThan(2);
          lines++;
        }
        const { tubes, arrows } = buildStreamlineGeometry(L, { radius, radialSegments: TUBE_RADIAL_SEGMENTS });
        // (b) 100% outward tube winding.
        const w = outward(tubes);
        expect(w.total).toBeGreaterThan(0);
        expect(w.outward).toBe(w.total);
        // (c) every placed cone points along +B of the nearest segment of its own ORIGINAL trace.
        const perLine = raws.map((_, l) => arrowStations(smoothStreamline(L, l, radius)));
        expect(perLine.flat()).toHaveLength(arrows.length);
        perLine.forEach((stations, l) => {
          for (const a of stations) {
            const dot = nearestOriginalPlusB(raws[l], a.position).dot(a.direction);
            worstDot = Math.min(worstDot, dot);
            expect(dot).toBeGreaterThan(0.7);
            cones++;
          }
        });
      }
      expect(lines).toBe(32 * 48);
      expect(cones).toBeGreaterThanOrEqual(lines);
      expect(worstDot).toBeGreaterThan(0.7);
    },
    180000,
  );
});
