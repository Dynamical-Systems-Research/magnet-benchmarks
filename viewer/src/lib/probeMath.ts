/**
 * Pure probe geometry: tile transforms, barycentric interpolation, and the
 * two display-only derived quantities (obliquity and the margin identity check).
 * Field values themselves always come from the bundle.
 */
import type { DisplayTile, FieldName } from "./types";

export type Vec3 = [number, number, number];

const DEG = Math.PI / 180;

/** Rotate about +Z (shaft axis) by angle in degrees, counter-clockwise. */
export function rotateZ(p: Vec3, deg: number): Vec3 {
  const c = Math.cos(deg * DEG);
  const s = Math.sin(deg * DEG);
  return [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
}

/**
 * Sector-local -> display. Reflection in z commutes with rotation about z,
 * and the rotor angle is an additional rotation applied to rotating parts.
 */
export function tileForward(p: Vec3, tile: DisplayTile, rotorAngleDeg = 0): Vec3 {
  const q = rotateZ(p, tile.rotate_z_deg + rotorAngleDeg);
  return tile.reflect_z ? [q[0], q[1], -q[2]] : q;
}

/** Display -> sector-local, the exact inverse of tileForward. */
export function tileInverse(p: Vec3, tile: DisplayTile, rotorAngleDeg = 0): Vec3 {
  const q: Vec3 = tile.reflect_z ? [p[0], p[1], -p[2]] : [p[0], p[1], p[2]];
  return rotateZ(q, -(tile.rotate_z_deg + rotorAngleDeg));
}

/** Normals transform like positions here (rotation + mirror are orthogonal). */
export function tileNormal(n: Vec3, tile: DisplayTile): Vec3 {
  const q = rotateZ(n, tile.rotate_z_deg);
  return tile.reflect_z ? [q[0], q[1], -q[2]] : q;
}

/** Triangle winding after a mirror: (i0, i1, i2) -> (i0, i2, i1) keeps faces outward. */
export function tileWinding(i0: number, i1: number, i2: number, tile: DisplayTile): [number, number, number] {
  return tile.reflect_z ? [i0, i2, i1] : [i0, i1, i2];
}

export interface Cylindrical {
  r_mm: number;
  theta_deg: number;
  z_mm: number;
}

export function toCylindrical(p: Vec3): Cylindrical {
  return { r_mm: Math.hypot(p[0], p[1]), theta_deg: Math.atan2(p[1], p[0]) / DEG, z_mm: p[2] };
}

/** Barycentric weights of p projected onto triangle (a, b, c). Sum to 1. */
export function barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3): Vec3 {
  const v0: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v1: Vec3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const v2: Vec3 = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
  const dot = (x: Vec3, y: Vec3) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const d00 = dot(v0, v0);
  const d01 = dot(v0, v1);
  const d11 = dot(v1, v1);
  const d20 = dot(v2, v0);
  const d21 = dot(v2, v1);
  const denom = d00 * d11 - d01 * d01;
  if (!(Math.abs(denom) > 1e-18)) return [1, 0, 0]; // degenerate: snap to first vertex
  const v = (d11 * d20 - d01 * d21) / denom;
  const w = (d00 * d21 - d01 * d20) / denom;
  return [1 - v - w, v, w];
}

/** Clamp weights into the triangle (hits on edges can drift by float error). */
export function clampBarycentric(w: Vec3): Vec3 {
  const c: Vec3 = [Math.max(0, w[0]), Math.max(0, w[1]), Math.max(0, w[2])];
  const s = c[0] + c[1] + c[2];
  return s > 0 ? [c[0] / s, c[1] / s, c[2] / s] : [1, 0, 0];
}

export function interpolate(values: ArrayLike<number>, tri: [number, number, number], w: Vec3): number {
  return values[tri[0]] * w[0] + values[tri[1]] * w[1] + values[tri[2]] * w[2];
}

export function vertexOf(positions: ArrayLike<number>, i: number): Vec3 {
  return [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
}

/**
 * Knee-plane obliquity in degrees, identical to the producer
 * (viewer_pipeline/build_bundles.py): atan2(H_perp, max(H_rev, 0)), with 0 when
 * both components vanish. Pure transverse field therefore reads 90 deg.
 * Non-finite inputs propagate as NaN so the HUD prints "n/a", never a fake angle.
 */
export function obliquityDeg(hRevKAm: number, hPerpKAm: number): number {
  if (!Number.isFinite(hRevKAm) || !Number.isFinite(hPerpKAm)) return NaN;
  const rev = Math.max(hRevKAm, 0);
  if (rev === 0 && hPerpKAm === 0) return 0;
  return Math.atan2(hPerpKAm, rev) / DEG;
}

/** margin_kAm must equal Hk90_kAm - H_rev_axial_kAm (float32 written by the pipeline). */
export function marginConsistent(hk90: number, hRev: number, margin: number, tolKAm = 1e-3): boolean {
  if (![hk90, hRev, margin].every(Number.isFinite)) return false;
  return Math.abs(hk90 - hRev - margin) <= Math.max(tolKAm, 1e-6 * Math.abs(hk90));
}

export const GROUND_SKIN_UM = 15;
export function inGroundSkin(depthUm: number, skinUm = GROUND_SKIN_UM): boolean {
  return depthUm <= skinUm;
}

export interface ProbeReading {
  fields: Record<FieldName, number>;
  local: Cylindrical;
  depth_um: number;
  obliquity_deg: number;
  margin_consistent: boolean;
  ground_skin: boolean;
}

export interface ProbeSource {
  positions: ArrayLike<number>;
  dist_to_surface_um: ArrayLike<number>;
  fields: Record<FieldName, ArrayLike<number>>;
}

/** Interpolate all bundle fields at barycentric weights inside one sector-local triangle. */
export function readProbe(src: ProbeSource, tri: [number, number, number], w: Vec3): ProbeReading {
  const fields = {} as Record<FieldName, number>;
  for (const name of Object.keys(src.fields) as FieldName[]) {
    fields[name] = interpolate(src.fields[name], tri, w);
  }
  const a = vertexOf(src.positions, tri[0]);
  const b = vertexOf(src.positions, tri[1]);
  const c = vertexOf(src.positions, tri[2]);
  const p: Vec3 = [
    a[0] * w[0] + b[0] * w[1] + c[0] * w[2],
    a[1] * w[0] + b[1] * w[1] + c[1] * w[2],
    a[2] * w[0] + b[2] * w[1] + c[2] * w[2],
  ];
  const depth = interpolate(src.dist_to_surface_um, tri, w);
  return {
    fields,
    local: toCylindrical(p),
    depth_um: depth,
    obliquity_deg: obliquityDeg(fields.H_rev_axial_kAm, fields.H_perp_kAm),
    margin_consistent: marginConsistent(fields.Hk90_kAm, fields.H_rev_axial_kAm, fields.margin_kAm),
    ground_skin: inGroundSkin(depth),
  };
}

/** A vertex probe is a degenerate barycentric probe. */
export function readVertexProbe(src: ProbeSource, vertex: number): ProbeReading {
  return readProbe(src, [vertex, vertex, vertex], [1, 0, 0]);
}

/**
 * Preset probe read straight from the manifest snapshot (the producer's own
 * numbers); only the location and surface depth come from the mesh.
 */
export function readSnapshotProbe(
  src: Pick<ProbeSource, "positions" | "dist_to_surface_um">,
  vertex: number,
  snapshot: Record<FieldName, number>,
): ProbeReading {
  const fields = { ...snapshot };
  const depth = src.dist_to_surface_um[vertex];
  return {
    fields,
    local: toCylindrical(vertexOf(src.positions, vertex)),
    depth_um: depth,
    obliquity_deg: obliquityDeg(fields.H_rev_axial_kAm, fields.H_perp_kAm),
    margin_consistent: marginConsistent(fields.Hk90_kAm, fields.H_rev_axial_kAm, fields.margin_kAm),
    ground_skin: inGroundSkin(depth),
  };
}

export type MarginStatus = "violation" | "at_knee" | "safe" | "unknown";

/** Tri-state knee status. NaN or infinite margins are "unknown", never safe. */
export function marginStatus(margin: number): MarginStatus {
  if (!Number.isFinite(margin)) return "unknown";
  if (margin < 0) return "violation";
  if (margin === 0) return "at_knee";
  return "safe";
}
