import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { arrowStations, buildStreamlineGeometry, plusBTangent, smoothStreamline, TUBE_RADIAL_SEGMENTS, TUBE_RADIUS_MM } from "../geometry";
import { loadBundleFromDisk } from "./fixtures";

const DEG = Math.PI / 180;

describe("+B direction cones", () => {
  it("point toward DECREASING polyline index (the exporter stitches the forward branch reversed)", () => {
    const pts = Array.from({ length: 9 }, (_, i) => new THREE.Vector3(i, 0.1 * i * i, 0));
    for (let i = 0; i < pts.length; i++) {
      const t = plusBTangent(pts, i);
      expect(t.length()).toBeCloseTo(1, 9);
      // Moving along the arrow steps back toward index 0.
      const hi = Math.min(pts.length - 1, i + 1);
      expect(t.dot(new THREE.Vector3().subVectors(pts[hi - 1], pts[hi]))).toBeGreaterThan(0);
    }
    const stations = arrowStations({ pts, b: pts.map(() => 0.5) });
    expect(stations.length).toBeGreaterThanOrEqual(1);
    for (const s of stations) expect(s.direction.x).toBeLessThan(0);
  });

  it("place one station on short lines and two on long ones, on the line itself", () => {
    const line = (len: number) => {
      const pts = Array.from({ length: 21 }, (_, i) => new THREE.Vector3((len * i) / 20, 0, 0));
      return { pts, b: pts.map((_, i) => i / 20) };
    };
    const short = arrowStations(line(6));
    const long = arrowStations(line(24));
    expect(short).toHaveLength(1);
    expect(long).toHaveLength(2);
    expect(short[0].position.x).toBeCloseTo(3, 9);
    expect(short[0].b).toBeCloseTo(0.5, 9);
    expect(long[0].position.x).toBeCloseTo(0.3 * 24, 9);
    expect(long[1].position.x).toBeCloseTo(0.7 * 24, 9);
    for (const s of [...short, ...long]) {
      expect(s.position.y).toBe(0);
      expect(s.direction.equals(new THREE.Vector3(-1, 0, 0))).toBe(true);
    }
  });

  it("agree with the magnet polarity: +z through the gap over the +z centre pole, -z over its neighbours (thin-arc)", () => {
    // The thin-arc solver magnetizes the centre-sector magnet along +z; tiles at
    // +-15 deg carry field_sign -1. Normal B is continuous, so where a filament
    // crosses the mechanical gap (|z| < 1 mm) over a pole centre, +B must follow
    // that pole's polarity.
    const bundle = loadBundleFromDisk("thin_arc_axial");
    const radius = TUBE_RADIUS_MM.axial_flux;
    let agree = 0;
    let total = 0;
    for (const state of Object.values(bundle.states)) {
      const L = state.streamlines;
      for (let l = 0; l < L.lineCount; l++) {
        const { pts } = smoothStreamline(L, l, radius);
        for (let i = 0; i < pts.length - 1; i++) {
          const p = pts[i];
          const r = Math.hypot(p.x, p.y);
          const th = Math.atan2(p.y, p.x) / DEG;
          if (Math.abs(p.z) > 1 || r < 42 || r > 56) continue;
          const pole = Math.abs(th) < 3 ? 1 : Math.abs(Math.abs(th) - 15) < 3 ? -1 : 0;
          if (pole === 0) continue;
          total++;
          if (Math.sign(plusBTangent(pts, i).z) === pole) agree++;
        }
      }
    }
    expect(total).toBeGreaterThan(500);
    expect(agree).toBe(total);
  }, 60000);

  it.each(["thin_arc_axial", "gl80_outrunner"] as const)("%s: every state yields finite, unit, on-line cones", (id) => {
    const bundle = loadBundleFromDisk(id);
    const radius = TUBE_RADIUS_MM[bundle.manifest.topology];
    for (const state of Object.values(bundle.states)) {
      const { arrows } = buildStreamlineGeometry(state.streamlines, { radius, radialSegments: TUBE_RADIAL_SEGMENTS });
      expect(arrows.length).toBeGreaterThanOrEqual(state.streamlines.lineCount);
      expect(arrows.length).toBeLessThanOrEqual(2 * state.streamlines.lineCount);
      for (const a of arrows) {
        expect(a.direction.length()).toBeCloseTo(1, 6);
        expect(Number.isFinite(a.position.x + a.position.y + a.position.z + a.b)).toBe(true);
        expect(a.b).toBeGreaterThan(0);
      }
    }
  }, 60000);
});
