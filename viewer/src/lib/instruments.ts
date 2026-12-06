/**
 * Pure math for the viewport instruments: the live X / Y / Z orientation triad,
 * the metric scale bar measured at the orbit pivot, and the geometry spec strip.
 * No DOM here, so every number is unit-testable.
 */
import * as THREE from "three";
import type { Manifest } from "./types";

export type AxisId = "X" | "Y" | "Z";

export interface TriadAxis {
  id: AxisId;
  /** Screen-space end point, unit length (x right, y DOWN, SVG convention). */
  x: number;
  y: number;
  /** View-space depth of the axis tip: negative points away from the viewer. */
  depth: number;
}

const WORLD_AXES: [AxisId, THREE.Vector3][] = [
  ["X", new THREE.Vector3(1, 0, 0)],
  ["Y", new THREE.Vector3(0, 1, 0)],
  ["Z", new THREE.Vector3(0, 0, 1)],
];

/**
 * World axes expressed in the camera frame and sorted back to front (draw order),
 * so the axis pointing toward the viewer always paints last.
 */
export function triadAxes(cameraQuaternion: THREE.Quaternion): TriadAxis[] {
  const inv = cameraQuaternion.clone().invert();
  return WORLD_AXES.map(([id, a]) => {
    const v = a.clone().applyQuaternion(inv);
    return { id, x: v.x, y: -v.y, depth: v.z };
  }).sort((p, q) => p.depth - q.depth);
}

/**
 * Screen pixels per millimetre at `target` along the camera's right vector.
 * Uses the camera's real projection (including any view offset), so the bar
 * matches what is drawn. `widthPx` / `heightPx` are the canvas CSS size.
 */
export function pixelsPerMm(camera: THREE.Camera, target: THREE.Vector3, widthPx: number, heightPx: number, probeMm = 10): number {
  camera.updateMatrixWorld();
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion()));
  const a = target.clone().project(camera);
  const b = target.clone().addScaledVector(right, probeMm).project(camera);
  const dx = ((b.x - a.x) * widthPx) / 2;
  const dy = ((b.y - a.y) * heightPx) / 2;
  const px = Math.hypot(dx, dy) / probeMm;
  return Number.isFinite(px) ? px : 0;
}

/** Candidate bar lengths in mm; 10 mm is preferred whenever it fits. */
export const SCALE_STEPS_MM = [1, 2, 5, 10, 20, 50, 100] as const;

/**
 * Bar length for a given pixel density: 10 mm when that spans [minPx, maxPx],
 * otherwise the nearest standard length that does.
 */
export function scaleBarMm(pxPerMm: number, minPx = 44, maxPx = 250): number {
  if (!(pxPerMm > 0)) return 10;
  const fits = (mm: number) => mm * pxPerMm >= minPx && mm * pxPerMm <= maxPx;
  if (fits(10)) return 10;
  const ok = SCALE_STEPS_MM.filter(fits);
  if (ok.length > 0) return ok.reduce((best, mm) => (Math.abs(Math.log(mm / 10)) < Math.abs(Math.log(best / 10)) ? mm : best));
  return mmFallback(pxPerMm, maxPx);
}

function mmFallback(pxPerMm: number, maxPx: number): number {
  const under = SCALE_STEPS_MM.filter((mm) => mm * pxPerMm <= maxPx);
  return under.length > 0 ? under[under.length - 1] : SCALE_STEPS_MM[0];
}

function mm(x: number | undefined): string {
  if (x === undefined || !Number.isFinite(x)) return "?";
  return Number.isInteger(x) && x >= 10 ? x.toFixed(0) : x.toFixed(1);
}

/**
 * Quiet engineering spec strip derived strictly from manifest.geometry_meta.
 * Axial: "24P AXIAL / 2.0 MM MAGNET / 4.0 MM GAP" (face-to-face magnetic gap).
 * Radial: "36S/42P GL80 / 1.0 MM MAGNET / 0.7 MM GAP / 10 MM STACK".
 */
export function specStrip(manifest: Manifest): string {
  const g = manifest.geometry_meta;
  if (manifest.topology === "radial_flux") {
    const name = /^[A-Z0-9-]+$/.test(manifest.title.split(/\s+/)[0] ?? "") ? manifest.title.split(/\s+/)[0] : "RADIAL";
    const magnet = g.r_mag_out !== undefined && g.r_mag_in !== undefined ? g.r_mag_out - g.r_mag_in : undefined;
    const parts = [`${g.slots}S/${g.poles}P ${name}`, `${mm(magnet)} MM MAGNET`, `${mm(g.gap)} MM GAP`];
    if (g.stack !== undefined) parts.push(`${mm(g.stack)} MM STACK`);
    return parts.join(" / ");
  }
  const gap = g.z_face_mm !== undefined ? 2 * g.z_face_mm : undefined;
  return [`${g.poles}P AXIAL`, `${mm(g.magnet_mm)} MM MAGNET`, `${mm(gap)} MM GAP`].join(" / ");
}
