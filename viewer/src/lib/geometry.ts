/**
 * Geometry helpers: sector tiles -> display geometry, seam culling for the
 * translucent shells, feature edges, and streamline tubes. All lengths in mm.
 */
import * as THREE from "three";
import { rotateZ, tileNormal, tileWinding, type Vec3 } from "./probeMath";
import type { DecodedMesh, DecodedStreamlines, DisplayTile } from "./types";

const DEG = Math.PI / 180;

export interface SeamCull {
  sectorDeg: number;
  minus: boolean; // local theta = -sector/2 abuts a neighbouring tile
  plus: boolean; // local theta = +sector/2 abuts a neighbouring tile
  z0: boolean; // the z = 0 face abuts the mirrored half
}

/** Which faces of a tile touch another tile (so they are internal and should not draw). */
export function seamCullFor(tiles: DisplayTile[], index: number, sectorDeg: number): SeamCull {
  const t = tiles[index];
  const near = (a: number, b: number) => Math.abs(a - b) < 1e-6;
  const has = (rot: number, reflect: boolean) =>
    tiles.some((o) => near(o.rotate_z_deg, rot) && o.reflect_z === reflect);
  return {
    sectorDeg,
    minus: has(t.rotate_z_deg - sectorDeg, t.reflect_z),
    plus: has(t.rotate_z_deg + sectorDeg, t.reflect_z),
    z0: has(t.rotate_z_deg, !t.reflect_z),
  };
}

function onSeam(positions: ArrayLike<number>, tri: number[], cull: SeamCull): boolean {
  const half = cull.sectorDeg / 2;
  let allMinus = cull.minus;
  let allPlus = cull.plus;
  let allZ0 = cull.z0;
  for (const i of tri) {
    const x = positions[3 * i];
    const y = positions[3 * i + 1];
    const z = positions[3 * i + 2];
    const th = Math.atan2(y, x) / DEG;
    if (Math.abs(th + half) > 0.02) allMinus = false;
    if (Math.abs(th - half) > 0.02) allPlus = false;
    if (Math.abs(z) > 1e-4) allZ0 = false;
  }
  return allMinus || allPlus || allZ0;
}

/** True when every vertex lies on z = 0 (a midplane sheet that must not be mirrored). */
export function isMidplaneSheet(mesh: DecodedMesh): boolean {
  for (let i = 2; i < mesh.positions.length; i += 3) if (Math.abs(mesh.positions[i]) > 1e-4) return false;
  return true;
}

/**
 * Bake one display tile. Vertex order is preserved so a raycast face index maps
 * straight back to bundle vertex ids; mirrored tiles swap winding and negate n.z.
 */
export function buildTileGeometry(mesh: DecodedMesh, tile: DisplayTile, cull?: SeamCull): THREE.BufferGeometry {
  const n = mesh.vertexCount;
  const pos = new Float32Array(3 * n);
  const nor = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const p: Vec3 = [mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2]];
    const q = rotateZ(p, tile.rotate_z_deg);
    pos[3 * i] = q[0];
    pos[3 * i + 1] = q[1];
    pos[3 * i + 2] = tile.reflect_z ? -q[2] : q[2];
    const m = tileNormal([mesh.normals[3 * i], mesh.normals[3 * i + 1], mesh.normals[3 * i + 2]], tile);
    nor.set(m, 3 * i);
  }
  const idx: number[] = [];
  for (let t = 0; t < mesh.triangleCount; t++) {
    const a = mesh.indices[3 * t];
    const b = mesh.indices[3 * t + 1];
    const c = mesh.indices[3 * t + 2];
    if (cull && onSeam(mesh.positions, [a, b, c], cull)) continue;
    idx.push(...tileWinding(a, b, c, tile));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
  g.computeBoundingSphere();
  g.computeBoundingBox();
  return g;
}

export interface ShellTile {
  tileIndex: number;
  geometry: THREE.BufferGeometry;
}

/**
 * Bake a translucent shell across the display tiles. A midplane sheet (every
 * vertex on z = 0, like the axial air-gap plane) is drawn once per rotation,
 * not mirrored. Seams are culled only against tiles that are actually drawn,
 * so the sheet is never culled away against its own skipped reflection.
 */
export function buildShellTiles(mesh: DecodedMesh, tiles: DisplayTile[], sectorDeg: number): ShellTile[] {
  const midplane = isMidplaneSheet(mesh);
  const drawn = tiles.map((t, i) => ({ t, i })).filter(({ t }) => !midplane || !t.reflect_z);
  const drawnTiles = drawn.map(({ t }) => t);
  return drawn.map(({ t, i }, k) => ({
    tileIndex: i,
    geometry: buildTileGeometry(mesh, t, seamCullFor(drawnTiles, k, sectorDeg)),
  }));
}

/**
 * Crease edges shared by exactly two faces with a dihedral angle above the
 * threshold. Boundary edges (open seams after culling) are skipped, so tile
 * joins never draw a false silhouette.
 */
export function featureEdges(g: THREE.BufferGeometry, thresholdDeg = 28): THREE.BufferGeometry {
  const pos = g.getAttribute("position") as THREE.BufferAttribute;
  const index = g.getIndex();
  const out: number[] = [];
  if (!index) return new THREE.BufferGeometry();
  const faces = index.count / 3;
  const normals: Vec3[] = [];
  const va = new THREE.Vector3();
  const vb = new THREE.Vector3();
  const vc = new THREE.Vector3();
  for (let f = 0; f < faces; f++) {
    va.fromBufferAttribute(pos, index.getX(3 * f));
    vb.fromBufferAttribute(pos, index.getX(3 * f + 1));
    vc.fromBufferAttribute(pos, index.getX(3 * f + 2));
    const n = new THREE.Vector3().subVectors(vc, vb).cross(new THREE.Vector3().subVectors(va, vb)).normalize();
    normals.push([n.x, n.y, n.z]);
  }
  const edgeFaces = new Map<string, number[]>();
  for (let f = 0; f < faces; f++) {
    for (let k = 0; k < 3; k++) {
      const a = index.getX(3 * f + k);
      const b = index.getX(3 * f + ((k + 1) % 3));
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      const list = edgeFaces.get(key);
      if (list) list.push(f);
      else edgeFaces.set(key, [f]);
    }
  }
  const cosT = Math.cos(thresholdDeg * DEG);
  for (const [key, list] of edgeFaces) {
    if (list.length !== 2) continue;
    const n0 = normals[list[0]];
    const n1 = normals[list[1]];
    if (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] > cosT) continue;
    const [a, b] = key.split("_").map(Number);
    out.push(pos.getX(a), pos.getY(a), pos.getZ(a), pos.getX(b), pos.getY(b), pos.getZ(b));
  }
  const e = new THREE.BufferGeometry();
  e.setAttribute("position", new THREE.Float32BufferAttribute(out, 3));
  return e;
}

export interface TubeOptions {
  radius: number;
  radialSegments: number;
}

/** Field-filament radius (mm) per topology: fine precision lines next to 1 to 2 mm magnets. */
export const TUBE_RADIUS_MM = { axial_flux: 0.068, radial_flux: 0.055 } as const;
export const TUBE_RADIAL_SEGMENTS = 8;

/** +B cone size (mm) per topology. */
export const ARROW_SIZE_MM = {
  axial_flux: { radius: 0.16, length: 0.48 },
  radial_flux: { radius: 0.13, length: 0.4 },
} as const;

/** Turns sharper than this at a polyline vertex fold a tube onto itself. */
export const TUBE_MAX_TURN_DEG = 90;

/**
 * Indices of the polyline vertices a tube of radius r can sweep without
 * folding. Display-only: drops near-duplicate points (closer than 2r to the
 * last kept point, where any bend folds the inner wall) and reversal spikes
 * (turn > TUBE_MAX_TURN_DEG), which RK45 traces show where they stall at a
 * domain boundary. Endpoints are always kept; field values travel with the
 * kept vertices, nothing is interpolated or invented.
 */
export function tubeSafeVertices(pts: THREE.Vector3[], radius: number, maxTurnDeg = TUBE_MAX_TURN_DEG): number[] {
  // Removing a reversal spike A -> B -> A' can leave A and A' closer than 2r
  // (RK45 stalls oscillate), so repeat until spacing and turns both hold.
  let idx = pts.map((_, i) => i);
  for (let pass = 0; pass < 8; pass++) {
    const kept = tubeSafePass(
      idx.map((i) => pts[i]),
      radius,
      maxTurnDeg,
    );
    if (kept.length === idx.length) return idx;
    idx = kept.map((k) => idx[k]);
  }
  return idx;
}

function tubeSafePass(pts: THREE.Vector3[], radius: number, maxTurnDeg: number): number[] {
  const n = pts.length;
  if (n <= 2) return pts.map((_, i) => i);
  const minSeg = 2 * radius;
  const keep = [0];
  for (let i = 1; i < n - 1; i++) {
    if (pts[i].distanceTo(pts[keep[keep.length - 1]]) >= minSeg) keep.push(i);
  }
  if (keep.length > 1 && pts[n - 1].distanceTo(pts[keep[keep.length - 1]]) < minSeg) keep.pop();
  keep.push(n - 1);
  const cosMax = Math.cos(maxTurnDeg * DEG);
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  for (;;) {
    let worst = -1;
    let worstCos = cosMax;
    for (let k = 1; k < keep.length - 1; k++) {
      a.subVectors(pts[keep[k]], pts[keep[k - 1]]).normalize();
      b.subVectors(pts[keep[k + 1]], pts[keep[k]]).normalize();
      const c = a.dot(b);
      if (c < worstCos) {
        worstCos = c;
        worst = k;
      }
    }
    if (worst < 0 || keep.length <= 2) return keep;
    keep.splice(worst, 1);
  }
}

/** Target spacing (mm) between spline samples; short spans get at least one sample. */
export const SPLINE_SPACING_MM = 0.22;
/** Extra samples per span so no single step turns more than this (deg). */
export const SPLINE_MAX_STEP_TURN_DEG = 10;
/** A reversal whose shorter leg is below this (mm) is RK45 step jitter, not shape (display only). */
export const MICRO_JITTER_MM = 0.35;
/** cleanPolyline never keeps fewer than max(4, floor(rawCount * 0.6)) points... */
export const CLEAN_MIN_KEEP_FRACTION = 0.6;
/** ...and never removes more than this fraction of the traced arc length. */
export const CLEAN_MAX_ARC_LOSS = 0.25;
const SPLINE_MAX_STEPS = 12;

function polylineArc(pts: THREE.Vector3[], idx: number[]): number {
  let s = 0;
  for (let k = 1; k < idx.length; k++) s += pts[idx[k]].distanceTo(pts[idx[k - 1]]);
  return s;
}

/**
 * Indices of the traced polyline kept for display. Removes ONLY isolated local
 * micro-jitter: an interior vertex with a sharp reversal (turn > maxTurnDeg)
 * whose shorter leg is under MICRO_JITTER_MM (or a zero-length duplicate).
 * Real curvature, loops and full-step reversals are never trimmed, and the
 * result never drops below max(4, floor(0.6 * rawCount)) points or loses more
 * than 25% of the traced arc length. Endpoints are always kept.
 */
export function cleanPolyline(pts: THREE.Vector3[], microMm = MICRO_JITTER_MM, maxTurnDeg = TUBE_MAX_TURN_DEG): number[] {
  const n = pts.length;
  const keep = pts.map((_, i) => i);
  if (n <= 3) return keep;
  const minKeep = Math.min(n, Math.max(4, Math.floor(n * CLEAN_MIN_KEEP_FRACTION)));
  const minArc = (1 - CLEAN_MAX_ARC_LOSS) * polylineArc(pts, keep);
  let arc = polylineArc(pts, keep);
  const cosMax = Math.cos(maxTurnDeg * DEG);
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  while (keep.length > minKeep) {
    let pick = -1;
    let pickLeg = Infinity;
    let pickArc = arc;
    for (let k = 1; k < keep.length - 1; k++) {
      const p = pts[keep[k - 1]];
      const q = pts[keep[k]];
      const r = pts[keep[k + 1]];
      a.subVectors(q, p);
      b.subVectors(r, q);
      const la = a.length();
      const lb = b.length();
      const leg = Math.min(la, lb);
      if (leg >= microMm) continue;
      const duplicate = leg < 1e-9;
      if (!duplicate && a.dot(b) / (la * lb) >= cosMax) continue;
      const nextArc = arc - la - lb + p.distanceTo(r);
      if (nextArc < minArc) continue;
      if (leg < pickLeg) {
        pick = k;
        pickLeg = leg;
        pickArc = nextArc;
      }
    }
    if (pick < 0) break;
    keep.splice(pick, 1);
    arc = pickArc;
  }
  return keep;
}

function turnAt(pts: THREE.Vector3[], i: number): number {
  if (i <= 0 || i >= pts.length - 1) return 0;
  const a = new THREE.Vector3().subVectors(pts[i], pts[i - 1]).normalize();
  const b = new THREE.Vector3().subVectors(pts[i + 1], pts[i]).normalize();
  return Math.acos(Math.min(1, Math.max(-1, a.dot(b)))) / DEG;
}

/**
 * Centripetal Catmull-Rom resampling (alpha = 0.5, Barry-Goldman form) through
 * every control point. Centripetal parameterization never forms cusps or
 * self-intersections inside a span, so the smoothed path stays on the traced
 * field line between samples. The first and last points are copied exactly,
 * every control point is reproduced exactly, and |B| is interpolated linearly
 * in the span parameter (display only; probes never read streamlines).
 */
export function catmullRomResample(
  pts: THREE.Vector3[],
  values: number[],
  spacing = SPLINE_SPACING_MM,
  minSpacing = 0,
): { pts: THREE.Vector3[]; values: number[] } {
  const n = pts.length;
  if (n < 3) return { pts: pts.map((p) => p.clone()), values: values.slice() };
  const outP: THREE.Vector3[] = [pts[0].clone()];
  const outV: number[] = [values[0]];
  const knot = (a: THREE.Vector3, b: THREE.Vector3) => Math.max(1e-6, Math.sqrt(a.distanceTo(b)));
  const a1 = new THREE.Vector3();
  const a2 = new THREE.Vector3();
  const a3 = new THREE.Vector3();
  const b1 = new THREE.Vector3();
  const b2 = new THREE.Vector3();
  for (let i = 0; i < n - 1; i++) {
    const p1 = pts[i];
    const p2 = pts[i + 1];
    // Reflected phantom points at the ends keep the end tangents along the first/last chord.
    const p0 = i > 0 ? pts[i - 1] : p1.clone().multiplyScalar(2).sub(p2);
    const p3 = i + 2 < n ? pts[i + 2] : p2.clone().multiplyScalar(2).sub(p1);
    const t0 = 0;
    const t1 = t0 + knot(p0, p1);
    const t2 = t1 + knot(p1, p2);
    const t3 = t2 + knot(p2, p3);
    const bend = Math.max(turnAt(pts, i), turnAt(pts, i + 1));
    const span = p1.distanceTo(p2);
    // Never sample closer than minSpacing (the tube's fold-free spacing).
    const cap = minSpacing > 0 ? Math.max(1, Math.floor(span / minSpacing)) : SPLINE_MAX_STEPS;
    const steps = Math.min(
      SPLINE_MAX_STEPS,
      cap,
      Math.max(1, Math.ceil(span / spacing), Math.ceil(bend / SPLINE_MAX_STEP_TURN_DEG)),
    );
    for (let s = 1; s <= steps; s++) {
      const f = s / steps;
      if (s === steps) {
        outP.push(p2.clone());
        outV.push(values[i + 1]);
        continue;
      }
      const t = t1 + (t2 - t1) * f;
      a1.copy(p0).multiplyScalar((t1 - t) / (t1 - t0)).addScaledVector(p1, (t - t0) / (t1 - t0));
      a2.copy(p1).multiplyScalar((t2 - t) / (t2 - t1)).addScaledVector(p2, (t - t1) / (t2 - t1));
      a3.copy(p2).multiplyScalar((t3 - t) / (t3 - t2)).addScaledVector(p3, (t - t2) / (t3 - t2));
      b1.copy(a1).multiplyScalar((t2 - t) / (t2 - t0)).addScaledVector(a2, (t - t0) / (t2 - t0));
      b2.copy(a2).multiplyScalar((t3 - t) / (t3 - t1)).addScaledVector(a3, (t - t1) / (t3 - t1));
      outP.push(new THREE.Vector3().copy(b1).multiplyScalar((t2 - t) / (t2 - t1)).addScaledVector(b2, (t - t1) / (t2 - t1)));
      outV.push(values[i] + (values[i + 1] - values[i]) * f);
    }
  }
  return { pts: outP, values: outV };
}

/** One display-ready streamline: micro-jitter cleaned, spline-smoothed, with |B| per sample. */
export interface SmoothLine {
  pts: THREE.Vector3[];
  b: number[];
  /**
   * Sample indices where the tube breaks: a turn above TUBE_MAX_TURN_DEG that a
   * tube of this radius cannot sweep without folding. The traced path is kept;
   * the tube simply ends at the vertex and restarts from it.
   */
  breaks?: number[];
  /** The original traced polyline (bundle order), for cone validation. */
  raw?: THREE.Vector3[];
}

function turnCos(pts: THREE.Vector3[], i: number): number {
  const a = new THREE.Vector3().subVectors(pts[i], pts[i - 1]);
  const b = new THREE.Vector3().subVectors(pts[i + 1], pts[i]);
  const d = a.length() * b.length();
  return d > 0 ? a.dot(b) / d : 1;
}

/**
 * cleanPolyline (micro-jitter only), centripetal Catmull-Rom smoothing through
 * every kept traced point, then a spacing-only 2r pass: a ring segment folds
 * unless its length is at least r (tan(a / 2) + tan(b / 2)) for the turns a, b
 * at its ends, which 2r spacing guarantees for every turn up to
 * TUBE_MAX_TURN_DEG. Any sharper turn left in the traced path becomes a tube
 * break rather than a deleted vertex, so loops are never collapsed into chords.
 * Polyline order is preserved: index still increases along -B (see plusBTangent).
 */
export function smoothStreamline(lines: DecodedStreamlines, l: number, radius: number): SmoothLine {
  const P = lines.positions;
  const start = lines.offsets[l];
  const end = lines.offsets[l + 1];
  const raw: THREE.Vector3[] = [];
  for (let i = start; i < end; i++) raw.push(new THREE.Vector3(P[3 * i], P[3 * i + 1], P[3 * i + 2]));
  const kept = cleanPolyline(raw);
  const spline = catmullRomResample(
    kept.map((i) => raw[i]),
    kept.map((i) => lines.B_mag_T[start + i]),
    SPLINE_SPACING_MM,
    2.4 * radius,
  );
  // Spacing only: drop samples closer than 2r to the last kept one (endpoints stay).
  const sp = spline.pts;
  const n = sp.length;
  const safe = [0];
  for (let i = 1; i < n - 1; i++) if (sp[i].distanceTo(sp[safe[safe.length - 1]]) >= 2 * radius) safe.push(i);
  if (n > 1) {
    if (safe.length > 2 && sp[n - 1].distanceTo(sp[safe[safe.length - 1]]) < 2 * radius) safe.pop();
    safe.push(n - 1);
  }
  const pts = safe.map((i) => sp[i]);
  const cosMax = Math.cos(TUBE_MAX_TURN_DEG * DEG);
  const breaks: number[] = [];
  for (let i = 1; i < pts.length - 1; i++) if (turnCos(pts, i) < cosMax) breaks.push(i);
  return { pts, b: safe.map((i) => spline.values[i]), breaks, raw };
}

/** Split sample indices [0, n) into tube pieces at the break vertices (each break is shared). */
export function tubePieces(n: number, breaks: number[] = []): [number, number][] {
  const out: [number, number][] = [];
  let from = 0;
  for (const k of breaks) {
    if (k > from && k < n - 1) {
      out.push([from, k]);
      from = k;
    }
  }
  if (n - 1 > from) out.push([from, n - 1]);
  return out;
}

/* ------------------------------------------------------------------ */
/* +B direction arrows                                                 */
/* ------------------------------------------------------------------ */

export interface ArrowStation {
  position: THREE.Vector3;
  /** Unit tangent along +B. */
  direction: THREE.Vector3;
  b: number;
}

/**
 * Arc-length stations for direction cones. The exporter stitches VTK's forward
 * branch REVERSED ahead of the backward branch, so polyline index (and arc
 * length) grows along -B: the +B tangent points toward DECREASING index.
 */
export function plusBTangent(pts: THREE.Vector3[], i: number): THREE.Vector3 {
  const n = pts.length;
  const hi = Math.min(n - 1, i + 1);
  const lo = Math.max(0, hi - 1);
  return new THREE.Vector3().subVectors(pts[lo], pts[hi]).normalize();
}

/** +B tangent (decreasing index) of the traced segment nearest to `p`. */
export function nearestRawPlusB(raw: THREE.Vector3[], p: THREE.Vector3): THREE.Vector3 | null {
  let best = Infinity;
  let bi = -1;
  const seg = new THREE.Line3();
  const q = new THREE.Vector3();
  for (let i = 0; i < raw.length - 1; i++) {
    if (raw[i].distanceToSquared(raw[i + 1]) === 0) continue;
    seg.set(raw[i], raw[i + 1]).closestPointToPoint(p, true, q);
    const d = q.distanceToSquared(p);
    if (d < best) {
      best = d;
      bi = i;
    }
  }
  return bi < 0 ? null : new THREE.Vector3().subVectors(raw[bi], raw[bi + 1]).normalize();
}

/** A cone must agree with the traced direction at least this well (cos), or it is not placed. */
export const CONE_MIN_TRACE_DOT = 0.8;
/** Cones stay this far (mm of arc) from a tube break, where the path reverses. */
const CONE_BREAK_CLEARANCE_MM = 0.5;
/** Turns (deg) at the cone's own segment ends above this mean the cone would sit on a kink. */
const CONE_MAX_LOCAL_TURN_DEG = 45;
const CONE_SEARCH = [0, 0.04, -0.04, 0.08, -0.08, 0.12, -0.12, 0.16, -0.16];

/**
 * Stations at fractions of arc length (1 station on short lines, 2 on long
 * ones). A station is nudged along the line (up to 16% of its length) until
 * the cone sits on a straight-enough run away from any tube break and agrees
 * with the nearest traced segment's +B direction; if no such spot exists, that
 * single cone is skipped rather than drawn backwards.
 */
export function arrowStations(line: SmoothLine, longLineMm = 10): ArrowStation[] {
  const { pts, b } = line;
  const n = pts.length;
  if (n < 2) return [];
  const arc = [0];
  for (let i = 1; i < n; i++) arc.push(arc[i - 1] + pts[i].distanceTo(pts[i - 1]));
  const total = arc[n - 1];
  if (!(total > 0)) return [];
  const breakArcs = (line.breaks ?? []).map((k) => arc[k]);
  const cosLocal = Math.cos(CONE_MAX_LOCAL_TURN_DEG * DEG);
  const place = (f: number): ArrowStation | null => {
    if (f <= 0.05 || f >= 0.95) return null;
    const s = f * total;
    if (breakArcs.some((x) => Math.abs(x - s) < CONE_BREAK_CLEARANCE_MM)) return null;
    let i = 0;
    while (i < n - 2 && arc[i + 1] < s) i++;
    const span = arc[i + 1] - arc[i];
    if (!(span > 0)) return null;
    if (i > 0 && turnCos(pts, i) < cosLocal) return null;
    if (i + 1 < n - 1 && turnCos(pts, i + 1) < cosLocal) return null;
    const u = Math.min(1, Math.max(0, (s - arc[i]) / span));
    const position = new THREE.Vector3().lerpVectors(pts[i], pts[i + 1], u);
    const direction = new THREE.Vector3().subVectors(pts[i], pts[i + 1]).normalize();
    if (line.raw) {
      const traced = nearestRawPlusB(line.raw, position);
      if (!traced || traced.dot(direction) < CONE_MIN_TRACE_DOT) return null;
    }
    return { position, direction, b: b[i] + (b[i + 1] - b[i]) * u };
  };
  const fractions = total >= longLineMm ? [0.3, 0.7] : [0.5];
  const out: ArrowStation[] = [];
  for (const f of fractions) {
    for (const d of CONE_SEARCH) {
      const st = place(f + d);
      if (st) {
        out.push(st);
        break;
      }
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Display-only Taubin smoothing of a per-vertex surface scalar        */
/* ------------------------------------------------------------------ */

/**
 * Taubin iterations used for the on-screen margin shading. Two iterations remove
 * about 60% of isolated sign-flip vertices on the decimated DG0 display meshes;
 * six remove 77 to 91% before returns flatten (measured on both public bundles).
 */
export const DISPLAY_TAUBIN = { iterations: 6, lambda: 0.45, mu: -0.47 } as const;

export interface VertexAdjacency {
  offsets: Uint32Array;
  neighbors: Uint32Array;
}

/** Unique 1-ring neighbours of every vertex from a triangle index buffer (CSR layout). */
export function vertexAdjacency(indices: ArrayLike<number>, vertexCount: number): VertexAdjacency {
  const sets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    if (a === b || b === c || a === c) continue;
    sets[a].add(b).add(c);
    sets[b].add(a).add(c);
    sets[c].add(a).add(b);
  }
  const offsets = new Uint32Array(vertexCount + 1);
  for (let i = 0; i < vertexCount; i++) offsets[i + 1] = offsets[i] + sets[i].size;
  const neighbors = new Uint32Array(offsets[vertexCount]);
  for (let i = 0; i < vertexCount; i++) neighbors.set([...sets[i]].sort((x, y) => x - y), offsets[i]);
  return { offsets, neighbors };
}

/**
 * Taubin (lambda | mu) smoothing of a scalar over a triangle mesh, for DISPLAY
 * ONLY: it removes the triangular stair-stepping of one-sided DG0 samples in
 * the 0 kA/m contour. Each half-step is clamped into the [min, max] of the
 * vertex's ORIGINAL closed 1-ring (discrete maximum principle), so smoothing
 * never overshoots, never invents a new extremum, and never turns an
 * all-positive state negative. Non-finite inputs are left untouched and are
 * ignored as neighbours. Returns a new array; `values` is never modified.
 */
export function smoothSurfaceScalar(
  indices: ArrayLike<number>,
  values: ArrayLike<number>,
  iterations = 2,
  lambda = 0.45,
  mu = -0.47,
  adjacency?: VertexAdjacency,
): Float32Array {
  const n = values.length;
  const adj = adjacency ?? vertexAdjacency(indices, n);
  const lo = new Float64Array(n);
  const hi = new Float64Array(n);
  let cur = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    cur[i] = v;
    lo[i] = v;
    hi[i] = v;
    if (!Number.isFinite(v)) continue;
    for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) {
      const w = values[adj.neighbors[k]];
      if (!Number.isFinite(w)) continue;
      if (w < lo[i]) lo[i] = w;
      if (w > hi[i]) hi[i] = w;
    }
  }
  let next = new Float64Array(n);
  const pass = (factor: number) => {
    for (let i = 0; i < n; i++) {
      const v = cur[i];
      let sum = 0;
      let count = 0;
      if (Number.isFinite(v)) {
        for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) {
          const w = cur[adj.neighbors[k]];
          if (!Number.isFinite(w)) continue;
          sum += w;
          count++;
        }
      }
      if (count === 0) {
        next[i] = v;
        continue;
      }
      const s = v + factor * (sum / count - v);
      next[i] = s < lo[i] ? lo[i] : s > hi[i] ? hi[i] : s;
    }
    [cur, next] = [next, cur];
  };
  for (let it = 0; it < iterations; it++) {
    pass(lambda);
    pass(mu);
  }
  return Float32Array.from(cur);
}

export interface StreamlineGeometry {
  tubes: THREE.BufferGeometry;
  arrows: ArrowStation[];
}

/** Tubes plus +B arrow stations, both from the same smoothed polylines. */
export function buildStreamlineGeometry(lines: DecodedStreamlines, opts: TubeOptions): StreamlineGeometry {
  const smooth = Array.from({ length: lines.lineCount }, (_, l) => smoothStreamline(lines, l, opts.radius));
  return { tubes: tubesFromLines(smooth, opts), arrows: smooth.flatMap((s) => arrowStations(s)) };
}

/**
 * Merge every streamline into one tube mesh with per-vertex arc length, |B|,
 * normalized line parameter and a per-line phase seed. Frames use parallel
 * transport so thin tubes never twist or pinch at inflections.
 */
export function buildStreamlineTubes(lines: DecodedStreamlines, opts: TubeOptions): THREE.BufferGeometry {
  return buildStreamlineGeometry(lines, opts).tubes;
}

function tubesFromLines(lines: SmoothLine[], opts: TubeOptions): THREE.BufferGeometry {
  const seg = opts.radialSegments;
  const positions: number[] = [];
  const normals: number[] = [];
  const arcs: number[] = [];
  const bs: number[] = [];
  const params: number[] = [];
  const seeds: number[] = [];
  const indices: number[] = [];
  for (let l = 0; l < lines.length; l++) {
    const all = lines[l].pts;
    const bAll = lines[l].b;
    const count = all.length;
    if (count < 2) continue;
    // Arc length, line parameter and pulse phase run continuously across tube breaks.
    const arcAll = [0];
    for (let i = 1; i < count; i++) arcAll.push(arcAll[i - 1] + all[i].distanceTo(all[i - 1]));
    const total = arcAll[count - 1] || 1;
    const seed = ((l * 0.6180339887) % 1 + 1) % 1;
    for (const [from, to] of tubePieces(count, lines[l].breaks)) {
      const pts = all.slice(from, to + 1);
      const n = pts.length;
      const tangents = pts.map((_, i) => {
        const a = pts[Math.max(0, i - 1)];
        const b = pts[Math.min(n - 1, i + 1)];
        return new THREE.Vector3().subVectors(b, a).normalize();
      });
      // Initial normal: any vector not parallel to the first tangent.
      const t0 = tangents[0];
      const helper = Math.abs(t0.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
      let nrm = new THREE.Vector3().crossVectors(t0, helper).normalize();
      const base = positions.length / 3;
      const pieceStart = arcAll[from];
      const pieceEnd = arcAll[to];
      const endTaper = 3 * opts.radius;
      for (let i = 0; i < n; i++) {
        if (i > 0) {
          // Parallel transport: rotate previous normal by the tangent change.
          const axis = new THREE.Vector3().crossVectors(tangents[i - 1], tangents[i]);
          const len = axis.length();
          if (len > 1e-8) {
            // atan2 keeps the full 0..180 deg range (asin folds turns past 90 deg).
            const ang = Math.atan2(len, tangents[i - 1].dot(tangents[i]));
            nrm.applyAxisAngle(axis.multiplyScalar(1 / len), ang);
          }
          nrm = nrm.sub(tangents[i].clone().multiplyScalar(nrm.dot(tangents[i]))).normalize();
        }
        const bin = new THREE.Vector3().crossVectors(tangents[i], nrm).normalize();
        const s = arcAll[from + i];
        const u = s / total;
        // Gentle taper into both line ends (and into each tube break) so tubes
        // terminate as points of light, not cut pipes.
        const lineTaper = Math.min(1, u / 0.07) * Math.min(1, (1 - u) / 0.07);
        const pieceTaper = Math.min(1, (s - pieceStart) / endTaper, (pieceEnd - s) / endTaper);
        const taper = 0.25 + 0.75 * Math.min(lineTaper, from > 0 || to < count - 1 ? pieceTaper : 1);
        const r = opts.radius * taper;
        for (let k = 0; k < seg; k++) {
          const a = (k / seg) * Math.PI * 2;
          const dx = Math.cos(a) * nrm.x + Math.sin(a) * bin.x;
          const dy = Math.cos(a) * nrm.y + Math.sin(a) * bin.y;
          const dz = Math.cos(a) * nrm.z + Math.sin(a) * bin.z;
          positions.push(pts[i].x + r * dx, pts[i].y + r * dy, pts[i].z + r * dz);
          normals.push(dx, dy, dz);
          arcs.push(s);
          bs.push(bAll[from + i]);
          params.push(u);
          seeds.push(seed);
        }
      }
      // Ring k advances by +angle (d/da = -sin(a) n + cos(a) b) and rings advance
      // along +t. (a, b, c) gives (dAngle x t) = +radial, so faces wind outward and
      // agree with the vertex normals under FrontSide culling.
      for (let i = 0; i < n - 1; i++) {
        for (let k = 0; k < seg; k++) {
          const a = base + i * seg + k;
          const b = base + i * seg + ((k + 1) % seg);
          const c = base + (i + 1) * seg + k;
          const d = base + (i + 1) * seg + ((k + 1) % seg);
          indices.push(a, b, c, b, d, c);
        }
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  g.setAttribute("aArc", new THREE.Float32BufferAttribute(arcs, 1));
  g.setAttribute("aB", new THREE.Float32BufferAttribute(bs, 1));
  g.setAttribute("aU", new THREE.Float32BufferAttribute(params, 1));
  g.setAttribute("aSeed", new THREE.Float32BufferAttribute(seeds, 1));
  g.setIndex(indices);
  g.computeBoundingSphere();
  return g;
}
