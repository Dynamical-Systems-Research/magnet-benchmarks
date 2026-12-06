import { describe, expect, it } from "vitest";
import { DISPLAY_TAUBIN, smoothSurfaceScalar, vertexAdjacency } from "../geometry";
import { readProbe } from "../probeMath";
import { MAGNET_FRAGMENT } from "../shaders";
import { MAGNET_MESHES } from "../types";
import { loadBundleFromDisk } from "./fixtures";

/** n x n vertex grid split into 2(n-1)^2 triangles. */
function grid(n: number): { indices: Uint32Array; count: number } {
  const idx: number[] = [];
  for (let j = 0; j < n - 1; j++) {
    for (let i = 0; i < n - 1; i++) {
      const a = j * n + i;
      idx.push(a, a + 1, a + n, a + 1, a + n + 1, a + n);
    }
  }
  return { indices: new Uint32Array(idx), count: n * n };
}

function ringRange(indices: ArrayLike<number>, values: ArrayLike<number>, v: number): [number, number] {
  const adj = vertexAdjacency(indices, values.length);
  let lo = values[v];
  let hi = values[v];
  for (let k = adj.offsets[v]; k < adj.offsets[v + 1]; k++) {
    lo = Math.min(lo, values[adj.neighbors[k]]);
    hi = Math.max(hi, values[adj.neighbors[k]]);
  }
  return [lo, hi];
}

describe("Taubin display smoothing", () => {
  it("builds a symmetric, duplicate-free 1-ring", () => {
    const { indices, count } = grid(4);
    const adj = vertexAdjacency(indices, count);
    for (let v = 0; v < count; v++) {
      const ring = Array.from(adj.neighbors.slice(adj.offsets[v], adj.offsets[v + 1]));
      expect(new Set(ring).size).toBe(ring.length);
      expect(ring).not.toContain(v);
      for (const w of ring) expect(Array.from(adj.neighbors.slice(adj.offsets[w], adj.offsets[w + 1]))).toContain(v);
    }
    // Interior vertex of a diagonal-split grid has 6 neighbours.
    expect(adj.offsets[6] - adj.offsets[5]).toBe(6);
  });

  it("leaves constant fields and the input array untouched", () => {
    const { indices, count } = grid(6);
    const values = new Float32Array(count).fill(42.5);
    const copy = values.slice();
    const out = smoothSurfaceScalar(indices, values);
    expect(Array.from(out)).toEqual(Array.from(copy));
    expect(Array.from(values)).toEqual(Array.from(copy));
    expect(out).not.toBe(values);
  });

  it("softens a jagged step but never leaves each vertex's original 1-ring range", () => {
    const n = 12;
    const { indices, count } = grid(n);
    const values = new Float32Array(count);
    // A stair-stepped zero contour: -40 on one side of a jagged diagonal, +60 on the other.
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) values[j * n + i] = i + (j % 2) * 1.5 > n / 2 ? 60 : -40;
    const out = smoothSurfaceScalar(indices, values, 2, 0.45, -0.47);
    let changed = 0;
    for (let v = 0; v < count; v++) {
      const [lo, hi] = ringRange(indices, values, v);
      expect(out[v]).toBeGreaterThanOrEqual(lo - 1e-4);
      expect(out[v]).toBeLessThanOrEqual(hi + 1e-4);
      if (Math.abs(out[v] - values[v]) > 1e-3) changed++;
    }
    expect(changed).toBeGreaterThan(0);
    expect(Math.min(...out)).toBeGreaterThanOrEqual(-40);
    expect(Math.max(...out)).toBeLessThanOrEqual(60);
  });

  it("cuts isolated sign-flip vertices (contour islands) on both public bundles", () => {
    for (const id of ["thin_arc_axial", "gl80_outrunner"] as const) {
      const bundle = loadBundleFromDisk(id);
      const islands = (iterations: number) => {
        let count = 0;
        for (const name of MAGNET_MESHES) {
          const mesh = bundle.meshes[name];
          const adj = vertexAdjacency(mesh.indices, mesh.vertexCount);
          for (const state of Object.values(bundle.states)) {
            const exact = state.fields[name].margin_kAm;
            const v = iterations ? smoothSurfaceScalar(mesh.indices, exact, iterations, DISPLAY_TAUBIN.lambda, DISPLAY_TAUBIN.mu, adj) : exact;
            for (let i = 0; i < v.length; i++) {
              let n = 0;
              let same = 0;
              for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) {
                n++;
                if (Math.sign(v[adj.neighbors[k]]) === Math.sign(v[i])) same++;
              }
              if (n > 0 && same === 0) count++;
            }
          }
        }
        return count;
      };
      const exact = islands(0);
      expect(islands(2)).toBeLessThan(0.5 * exact);
      expect(islands(DISPLAY_TAUBIN.iterations)).toBeLessThan(0.25 * exact);
    }
  }, 60000);

  it("never creates a false negative from an all-positive field (no false 0 kA/m contour)", () => {
    const { indices, count } = grid(10);
    const values = new Float32Array(count);
    for (let v = 0; v < count; v++) values[v] = v % 7 === 0 ? 0.25 : 300 * ((v * 7919) % 13) / 13 + 0.5;
    for (const [lambda, mu, it] of [[0.45, -0.47, 2], [0.9, -0.95, 6], [0.5, -0.53, 20]] as const) {
      const out = smoothSurfaceScalar(indices, values, it, lambda, mu);
      expect(Math.min(...out)).toBeGreaterThan(0);
    }
  });

  it("skips non-finite vertices and ignores them as neighbours", () => {
    const { indices, count } = grid(4);
    const values = new Float32Array(count).fill(10);
    values[5] = Number.NaN;
    values[6] = -5;
    const out = smoothSurfaceScalar(indices, values);
    expect(Number.isNaN(out[5])).toBe(true);
    for (let v = 0; v < count; v++) if (v !== 5) expect(Number.isFinite(out[v])).toBe(true);
  });

  it.each(["thin_arc_axial", "gl80_outrunner"] as const)(
    "%s: every state stays inside its 1-ring ranges, safe states stay safe, and bundle arrays are untouched",
    (id) => {
      const bundle = loadBundleFromDisk(id);
      let safeMeshes = 0;
      for (const name of MAGNET_MESHES) {
        const mesh = bundle.meshes[name];
        const adj = vertexAdjacency(mesh.indices, mesh.vertexCount);
        for (const state of Object.values(bundle.states)) {
          const exact = state.fields[name].margin_kAm;
          const before = exact.slice();
          for (const iterations of [2, DISPLAY_TAUBIN.iterations]) {
            const out = smoothSurfaceScalar(mesh.indices, exact, iterations, DISPLAY_TAUBIN.lambda, DISPLAY_TAUBIN.mu, adj);
            expect(Array.from(exact)).toEqual(Array.from(before));
            let exactMin = Infinity;
            for (let v = 0; v < exact.length; v++) {
              let lo = exact[v];
              let hi = exact[v];
              for (let k = adj.offsets[v]; k < adj.offsets[v + 1]; k++) {
                lo = Math.min(lo, exact[adj.neighbors[k]]);
                hi = Math.max(hi, exact[adj.neighbors[k]]);
              }
              expect(out[v]).toBeGreaterThanOrEqual(lo);
              expect(out[v]).toBeLessThanOrEqual(hi);
              exactMin = Math.min(exactMin, exact[v]);
            }
            if (exactMin > 0) {
              safeMeshes++;
              expect(Math.min(...out)).toBeGreaterThan(0);
            }
          }
        }
      }
      // N49M states exist in which no displayed vertex is below the knee.
      expect(safeMeshes).toBeGreaterThan(0);
    },
    60000,
  );

  it("matches the Methods drawer's six-pass claim and caps the contour derivative width", () => {
    // MethodsDrawer states "six-pass locally clamped Taubin smoothing".
    expect(DISPLAY_TAUBIN.iterations).toBe(6);
    // Grazing triangles cannot widen the 0 kA/m hairline past 14 kA/m of margin.
    expect(MAGNET_FRAGMENT).toContain("float w = min(max(fwidth(vMargin), 1e-4), 14.0);");
  });

  it("probe readings and preset snapshots still read the exact bundle arrays", () => {
    const bundle = loadBundleFromDisk("thin_arc_axial");
    for (const state of Object.values(bundle.states)) {
      for (const p of state.presets) {
        const mesh = bundle.meshes[p.mesh];
        const r = readProbe(
          { positions: mesh.positions, dist_to_surface_um: mesh.dist_to_surface_um, fields: state.fields[p.mesh] },
          [p.vertex_index, p.vertex_index, p.vertex_index],
          [1, 0, 0],
        );
        expect(r.fields.margin_kAm).toBe(state.fields[p.mesh].margin_kAm[p.vertex_index]);
      }
    }
  });
});
