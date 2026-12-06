import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { pixelsPerMm, scaleBarMm, specStrip, triadAxes } from "../instruments";
import { loadManifestFromDisk } from "./fixtures";

const DEG = Math.PI / 180;

function cameraAt(pos: THREE.Vector3, target: THREE.Vector3, fov = 30, aspect = 16 / 9): THREE.PerspectiveCamera {
  const cam = new THREE.PerspectiveCamera(fov, aspect, 0.5, 2000);
  cam.up.set(0, 0, 1);
  cam.position.copy(pos);
  cam.lookAt(target);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();
  return cam;
}

describe("metric scale bar", () => {
  it("pixelsPerMm matches the pinhole formula H / (2 d tan(fov / 2)) at the pivot", () => {
    for (const [d, fov, h] of [
      [94, 30, 900],
      [112, 30, 1080],
      [40, 45, 844],
      [240, 20, 700],
    ]) {
      const target = new THREE.Vector3(47.5, 2.5, 0);
      const cam = cameraAt(target.clone().add(new THREE.Vector3(d * Math.cos(25 * DEG), 0, d * Math.sin(25 * DEG))), target, fov, 1.6);
      const expected = h / (2 * d * Math.tan((fov * DEG) / 2));
      expect(pixelsPerMm(cam, target, 1.6 * h, h)).toBeCloseTo(expected, 6);
    }
  });

  it("scales linearly with viewport height and inversely with distance", () => {
    const t = new THREE.Vector3(0, 0, 0);
    const near = cameraAt(new THREE.Vector3(0, -50, 0), t);
    const far = cameraAt(new THREE.Vector3(0, -100, 0), t);
    expect(pixelsPerMm(near, t, 1600, 900)).toBeCloseTo(2 * pixelsPerMm(far, t, 1600, 900), 6);
    expect(pixelsPerMm(near, t, 3200, 1800)).toBeCloseTo(2 * pixelsPerMm(near, t, 1600, 900), 6);
  });

  it("honours a projection view offset (the frame shift used beside the HUD)", () => {
    const t = new THREE.Vector3(10, 0, 0);
    const cam = cameraAt(new THREE.Vector3(10, -80, 20), t, 30, 1600 / 900);
    const base = pixelsPerMm(cam, t, 1600, 900);
    cam.setViewOffset(1600, 900, -180, 40, 1600, 900);
    cam.updateProjectionMatrix();
    expect(pixelsPerMm(cam, t, 1600, 900)).toBeCloseTo(base, 6);
  });

  it("prefers a 10 mm bar and falls back to standard lengths that fit", () => {
    expect(scaleBarMm(17.9)).toBe(10);
    expect(scaleBarMm(4.5)).toBe(10);
    expect(scaleBarMm(24.4)).toBe(10);
    expect(scaleBarMm(30)).toBe(5);
    expect(scaleBarMm(1.5)).toBe(50);
    expect(scaleBarMm(0)).toBe(10);
    for (const ppm of [0.5, 1, 3, 8, 12, 25, 60, 150]) {
      const mm = scaleBarMm(ppm);
      expect(mm * ppm).toBeLessThanOrEqual(250);
    }
  });
});

describe("orientation triad", () => {
  it("a top view (camera on +Z, up +Y) shows X right, Y up, Z toward the viewer", () => {
    const cam = new THREE.PerspectiveCamera();
    cam.position.set(0, 0, 50);
    cam.up.set(0, 1, 0);
    cam.lookAt(0, 0, 0);
    const axes = triadAxes(cam.quaternion);
    const by = Object.fromEntries(axes.map((a) => [a.id, a]));
    expect(by.X.x).toBeCloseTo(1, 9);
    expect(by.X.y).toBeCloseTo(0, 9);
    expect(by.Y.y).toBeCloseTo(-1, 9); // SVG y grows downward
    expect(by.Z.depth).toBeCloseTo(1, 9);
    // Back-to-front paint order: Z (toward viewer) paints last.
    expect(axes[axes.length - 1].id).toBe("Z");
  });

  it("is sorted back to front for any orbit pose", () => {
    const t = new THREE.Vector3();
    for (let az = 0; az < 360; az += 37) {
      for (const el of [-60, -10, 15, 45, 80]) {
        const pos = new THREE.Vector3(Math.cos(el * DEG) * Math.cos(az * DEG), Math.cos(el * DEG) * Math.sin(az * DEG), Math.sin(el * DEG)).multiplyScalar(90);
        const axes = triadAxes(cameraAt(pos, t).quaternion);
        expect(axes.map((a) => a.id).sort()).toEqual(["X", "Y", "Z"]);
        for (let i = 1; i < axes.length; i++) expect(axes[i].depth).toBeGreaterThanOrEqual(axes[i - 1].depth);
        // Projections of an orthonormal frame: x^2 + y^2 + depth^2 = 1 per axis.
        for (const a of axes) expect(a.x * a.x + a.y * a.y + a.depth * a.depth).toBeCloseTo(1, 9);
      }
    }
  });
});

describe("geometry spec strip", () => {
  it("derives both benchmark strips strictly from geometry_meta", () => {
    expect(specStrip(loadManifestFromDisk("thin_arc_axial"))).toBe("24P AXIAL / 2.0 MM MAGNET / 4.0 MM GAP");
    expect(specStrip(loadManifestFromDisk("gl80_outrunner"))).toBe("36S/42P GL80 / 1.0 MM MAGNET / 0.7 MM GAP / 10 MM STACK");
  });
});
