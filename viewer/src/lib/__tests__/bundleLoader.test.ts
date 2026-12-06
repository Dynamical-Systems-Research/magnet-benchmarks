import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { BundleError, decodeBundle, fetchManifest, isBundleAvailable, loadBundle, readView, type FetchLike } from "../bundleLoader";
import { marginConsistent, obliquityDeg, readSnapshotProbe, readVertexProbe } from "../probeMath";
import { buildActs, excursionPhrase } from "../storyboard";
import { FIELD_NAMES, MAGNET_MESHES, type BinaryView, type Manifest } from "../types";

const BUNDLES = fileURLToPath(new URL("../../../public/bundles/", import.meta.url));

function loadFromDisk(id: string): { manifest: Manifest; buffer: ArrayBuffer } {
  const manifest = JSON.parse(readFileSync(`${BUNDLES}${id}/manifest.json`, "utf-8")) as Manifest;
  const bin = readFileSync(`${BUNDLES}${id}/bundle.bin`);
  const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
  return { manifest, buffer };
}

/** Serve files from public/bundles like a static host (and like Vite's SPA fallback for misses). */
const diskFetch: FetchLike = async (url) => {
  const path = url.replace(/^.*bundles\//, "");
  const file = `${BUNDLES}${path}`;
  if (!existsSync(file)) return new Response("<!doctype html><html></html>", { status: 200, headers: { "content-type": "text/html" } });
  return new Response(readFileSync(file), { status: 200 });
};

function view(offset: number, count: number, dtype: BinaryView["dtype"], shape: number[] = [count]): BinaryView {
  const item = dtype === "int16" ? 2 : 4;
  return { byte_offset: offset, byte_length: count * item, count, dtype, shape };
}

describe("readView bounds validation (mirrors schema.read_view)", () => {
  const buf = new ArrayBuffer(64);
  new Float32Array(buf, 0, 4).set([1, 2, 3, 4]);
  new Int16Array(buf, 16, 4).set([-3, 7, 32767, -32768]);
  new Uint32Array(buf, 24, 2).set([5, 6]);

  it("slices float32, int16 and uint32 views zero-copy", () => {
    const f = readView(buf, view(0, 4, "float32", [2, 2]), "float32");
    expect(Array.from(f)).toEqual([1, 2, 3, 4]);
    expect(f.buffer).toBe(buf);
    expect(Array.from(readView(buf, view(16, 4, "int16"), "int16"))).toEqual([-3, 7, 32767, -32768]);
    expect(Array.from(readView(buf, view(24, 2, "uint32"), "uint32"))).toEqual([5, 6]);
  });

  it("rejects misaligned, overflowing, empty, inconsistent and mistyped views", () => {
    expect(() => readView(buf, view(2, 2, "float32"))).toThrow(BundleError);
    expect(() => readView(buf, view(48, 8, "float32"))).toThrow(/bounds/);
    expect(() => readView(buf, view(0, 0, "float32"))).toThrow(BundleError);
    expect(() => readView(buf, { ...view(0, 4, "float32"), byte_length: 12 })).toThrow(BundleError);
    expect(() => readView(buf, view(0, 4, "float32", [3]))).toThrow(BundleError);
    expect(() => readView(buf, view(-4, 1, "float32"))).toThrow(BundleError);
    expect(() => readView(buf, view(0, 4, "uint32"), "float32")).toThrow(/Expected float32/);
  });
});

describe("manifest discovery", () => {
  it("treats an HTML SPA fallback as 'not available'", async () => {
    expect(await fetchManifest("/bundles", "gl80_outrunner", async () => new Response("<!doctype html>", { status: 200 }))).toBeNull();
  });

  it("treats a 404 and a network error as 'not available'", async () => {
    expect(await isBundleAvailable("/bundles", "gl80_outrunner", async () => new Response("", { status: 404 }))).toBe(false);
    expect(
      await isBundleAvailable("/bundles", "gl80_outrunner", async () => {
        throw new TypeError("offline");
      }),
    ).toBe(false);
  });

  it("rejects a manifest for a different benchmark or schema", async () => {
    const wrong = JSON.stringify({ benchmark_id: "thin_arc_axial", schema_version: "1.0.0" });
    expect(await fetchManifest("/bundles", "gl80_outrunner", async () => new Response(wrong))).toBeNull();
    const old = JSON.stringify({ benchmark_id: "gl80_outrunner", schema_version: "0.9.0" });
    expect(await fetchManifest("/bundles", "gl80_outrunner", async () => new Response(old))).toBeNull();
  });
});

describe("published thin_arc_axial bundle", () => {
  const { manifest, buffer } = loadFromDisk("thin_arc_axial");
  const bundle = decodeBundle(manifest, buffer);

  it("decodes schema 1.0.0 with every mesh, override and all 32 states", () => {
    expect(manifest.schema_version).toBe("1.0.0");
    expect(manifest.evidence_class).toBe("modeled_design_prior");
    expect(bundle.byteLength).toBe(manifest.bundle_bytes.raw);
    expect(Object.keys(bundle.states)).toHaveLength(32);
    expect(bundle.meshes.magnet_exterior.vertexCount).toBe(850);
    expect(bundle.meshes.magnet_cutaway.vertexCount).toBe(331);
    expect(bundle.backIronOverride.finished?.vertexCount).toBe(650);
    expect(manifest.geometry_meta.display_tiles).toHaveLength(6);
  });

  it("finished back iron is the +0.10 mm bondline-shifted seat", () => {
    const zMin = (p: Float32Array) => Math.min(...Array.from(p).filter((_, i) => i % 3 === 2));
    const base = zMin(bundle.meshes.rotor_back_iron.positions);
    const shifted = zMin(bundle.backIronOverride.finished!.positions);
    expect(shifted - base).toBeCloseTo(0.1, 4);
  });

  it("preset snapshots equal the decoded vertex values exactly (float32)", () => {
    for (const state of Object.values(bundle.states)) {
      for (const p of state.presets) {
        const r = readVertexProbe(
          {
            positions: bundle.meshes[p.mesh].positions,
            dist_to_surface_um: bundle.meshes[p.mesh].dist_to_surface_um,
            fields: state.fields[p.mesh],
          },
          p.vertex_index,
        );
        for (const f of FIELD_NAMES) expect(Math.fround(r.fields[f])).toBe(Math.fround(p.snapshot[f]));
        // Capture mode prints the snapshot; location, depth and obliquity agree with the vertex read.
        const snap = readSnapshotProbe(bundle.meshes[p.mesh], p.vertex_index, p.snapshot);
        expect(snap.local).toEqual(r.local);
        expect(snap.depth_um).toBe(r.depth_um);
        expect(Math.fround(snap.obliquity_deg)).toBeCloseTo(Math.fround(r.obliquity_deg), 4);
      }
    }
  });

  it("margin_kAm == Hk90_kAm - H_rev_axial_kAm at every vertex of every state", () => {
    let checked = 0;
    for (const state of Object.values(bundle.states)) {
      for (const mesh of MAGNET_MESHES) {
        const f = state.fields[mesh];
        for (let i = 0; i < f.margin_kAm.length; i++) {
          if (!marginConsistent(f.Hk90_kAm[i], f.H_rev_axial_kAm[i], f.margin_kAm[i])) {
            throw new Error(`${state.key}.${mesh}[${i}] margin mismatch`);
          }
          checked++;
        }
      }
    }
    expect(checked).toBe(32 * (850 + 331));
  });

  it("summary min_margin matches the vertex field minimum to within cell sampling", () => {
    for (const state of Object.values(bundle.states)) {
      let min = Infinity;
      for (const mesh of MAGNET_MESHES) for (const v of state.fields[mesh].margin_kAm) min = Math.min(min, v);
      // Vertices sample DG0 cells, so the vertex minimum can only be >= the cell minimum.
      expect(min).toBeGreaterThanOrEqual(state.summary.min_margin_kAm - 1e-3);
    }
  });

  it("matches the storyboard headline numbers from the solved states", () => {
    const s = (k: string) => bundle.states[k].summary;
    expect(s("n52_catalog__finished__0").B1_gap_T).toBeCloseTo(0.633, 3);
    expect(s("n52_catalog__finished__0").min_margin_kAm).toBeCloseTo(111.4, 1);
    expect(s("n52_catalog__finished__4").min_margin_kAm).toBeCloseTo(-60.7, 1);
    expect(s("n52_catalog__finished__4").vol_frac_demag_pct).toBeCloseTo(98.6, 1);
    expect(s("n52_catalog__finished__4").B1_gap_T).toBeCloseTo(0.303, 3);
    expect(s("n49m_hree_free__finished__2").min_margin_kAm).toBeCloseTo(60.5, 1);
    expect(s("n49m_hree_free__finished__2").i2r_winding_heat_delta_pct).toBeCloseTo(-47.2, 1);
    expect(s("n49m_hree_free__finished__4").min_margin_kAm).toBeCloseTo(31.7, 1);
    expect(s("n52_catalog__finished__7").perm_cold_return_loss_pct).toBeCloseTo(34.7, 1);
    expect(s("n49m_hree_free__finished__7").perm_cold_return_loss_pct).toBeCloseTo(0.24, 2);
  });

  it("streamlines are already tiled across the three poles and both rotors", () => {
    const sl = bundle.states["n52_catalog__finished__0"].streamlines;
    expect(sl.lineCount).toBe(48);
    let yMin = Infinity;
    let yMax = -Infinity;
    let zMin = Infinity;
    let zMax = -Infinity;
    for (let i = 0; i < sl.positions.length; i += 3) {
      yMin = Math.min(yMin, sl.positions[i + 1]);
      yMax = Math.max(yMax, sl.positions[i + 1]);
      zMin = Math.min(zMin, sl.positions[i + 2]);
      zMax = Math.max(zMax, sl.positions[i + 2]);
    }
    expect(yMin).toBeLessThan(-15);
    expect(yMax).toBeGreaterThan(15);
    expect(zMin).toBeLessThan(-4);
    expect(zMax).toBeGreaterThan(4);
  });

  it("obliquity of the worst-corner preset follows atan2(H_perp, H_rev)", () => {
    const p = bundle.states["n52_catalog__bulk__0"].presets[0];
    expect(obliquityDeg(p.snapshot.H_rev_axial_kAm, p.snapshot.H_perp_kAm)).toBeCloseTo(24.35, 1);
  });

  it("loadBundle goes through fetch and validates the declared byte size", async () => {
    const b = await loadBundle("/bundles", "thin_arc_axial", diskFetch);
    expect(Object.keys(b.states)).toHaveLength(32);
    const truncated: FetchLike = async (url) =>
      url.endsWith("bundle.bin") ? new Response(new Uint8Array(16)) : diskFetch(url);
    await expect(loadBundle("/bundles", "thin_arc_axial", truncated)).rejects.toThrow(/bytes/);
  });

  it("rejects a corrupted view or a wrong schema version", () => {
    const bad = structuredClone(manifest);
    bad.meshes.magnet_exterior.indices.byte_offset += 2;
    expect(() => decodeBundle(bad, buffer)).toThrow(BundleError);
    const old = { ...manifest, schema_version: "0.9.0" } as unknown as Manifest;
    expect(() => decodeBundle(old, buffer)).toThrow(/schema_version/);
  });

  describe("strict validation", () => {
    const KEY = "n52_catalog__finished__2";
    const mutate = (fn: (m: Manifest) => void) => {
      const m = structuredClone(manifest);
      fn(m);
      return m;
    };

    it("rejects a NaN inside a decoded field array", () => {
      const view = manifest.states[KEY].fields.magnet_exterior.margin_kAm;
      const poisoned = buffer.slice(0);
      new Float32Array(poisoned, view.byte_offset, view.count)[17] = NaN;
      expect(() => decodeBundle(manifest, poisoned)).toThrow(/margin_kAm has a non-finite value at element 17/);
    });

    it("rejects NaN streamline and mesh scalar data", () => {
      const s = manifest.states[KEY].streamlines.B_mag_T;
      const b1 = buffer.slice(0);
      new Float32Array(b1, s.byte_offset, s.count)[0] = Infinity;
      expect(() => decodeBundle(manifest, b1)).toThrow(/B_mag_T has a non-finite value/);
      const d = manifest.meshes.magnet_cutaway.dist_to_surface_um;
      const b2 = buffer.slice(0);
      new Float32Array(b2, d.byte_offset, d.count)[3] = NaN;
      expect(() => decodeBundle(manifest, b2)).toThrow(/dist_to_surface_um has a non-finite value/);
    });

    it("rejects a fractional or out-of-range preset vertex_index", () => {
      const frac = mutate((m) => (m.states[KEY].preset_probes[0].vertex_index = 214.5));
      expect(() => decodeBundle(frac, buffer)).toThrow(/vertex_index 214.5 is not an integer/);
      const n = manifest.meshes.magnet_cutaway.positions.shape[0];
      const high = mutate((m) => {
        m.states[KEY].preset_probes[0].mesh = "magnet_cutaway";
        m.states[KEY].preset_probes[0].vertex_index = n;
      });
      expect(() => decodeBundle(high, buffer)).toThrow(BundleError);
    });

    it("rejects a string reflect_z, a non-finite rotation or a missing field_sign", () => {
      const str = mutate((m) => ((m.geometry_meta.display_tiles[1] as unknown as { reflect_z: string }).reflect_z = "true"));
      expect(() => decodeBundle(str, buffer)).toThrow(/boolean reflect_z/);
      const rot = mutate((m) => (m.geometry_meta.display_tiles[0].rotate_z_deg = NaN));
      expect(() => decodeBundle(rot, buffer)).toThrow(/display_tiles\[0\]/);
      const sign = mutate((m) => delete (m.geometry_meta.display_tiles[2] as Partial<{ field_sign: number }>).field_sign);
      expect(() => decodeBundle(sign, buffer)).toThrow(/display_tiles\[2\]/);
    });

    it("rejects a bundle missing any grade x condition x keyframe state", () => {
      const missing = mutate((m) => delete m.states["n49m_hree_free__bulk__5"]);
      expect(() => decodeBundle(missing, buffer)).toThrow(/missing required state n49m_hree_free__bulk__5/);
    });

    it("rejects a non-finite summary min_margin_kAm or decomposition frame", () => {
      const nan = mutate((m) => (m.states[KEY].summary.min_margin_kAm = null as unknown as number));
      expect(() => decodeBundle(nan, buffer)).toThrow(/min_margin_kAm is not finite/);
      const frame = mutate((m) => (m.states[KEY].summary.decomposition_frame = 8));
      expect(() => decodeBundle(frame, buffer)).toThrow(/decomposition_frame/);
    });

    it("rejects a view shape with zero, negative or fractional dimensions", () => {
      const zero = mutate((m) => (m.meshes.magnet_exterior.positions.shape = [0, 3]));
      expect(() => decodeBundle(zero, buffer)).toThrow(/positive integer/);
      const frac = mutate((m) => (m.meshes.magnet_exterior.r_mm.shape = [850.5]));
      expect(() => decodeBundle(frac, buffer)).toThrow(/positive integer/);
    });
  });

  describe("storyboard captions are derived from the manifest", () => {
    it("Act 2 reports the first solved knee violation (75 °C warm cruise, not 105 °C)", () => {
      expect(manifest.states["n52_catalog__finished__1"].summary.min_margin_kAm).toBeCloseTo(-20.73, 2);
      expect(manifest.states["n52_catalog__finished__1"].summary.vol_frac_demag_pct).toBeCloseTo(61.5, 1);
      const acts = buildActs(manifest);
      expect(acts.map((a) => a.title)).toEqual([
        "Cold baseline. Catalog N52, finished part, 20\u00A0°C",
        "Warm cruise to peak pulse. Knee violated at 75\u00A0°C",
        "Drop-in swap. HRE-free N49M holds at 105\u00A0°C",
        "Cold return to 20\u00A0°C. What stays lost",
      ]);
      expect(excursionPhrase(manifest)).toBe("20\u00A0°C to 105\u00A0°C peak and back");
    });

    it("captions follow the data, not literals", () => {
      const m = structuredClone(manifest);
      m.frames[0].target_C = 25;
      m.frames[1].target_C = 80;
      m.states["n49m_hree_free__finished__4"].summary.min_margin_kAm = -1;
      const titles = buildActs(m).map((a) => a.title);
      expect(titles[0]).toContain("25\u00A0°C");
      expect(titles[1]).toContain("80\u00A0°C");
      expect(titles[2]).toBe("Drop-in swap. N49M also crosses the knee at 105\u00A0°C");
    });
  });
});

const gl80 = existsSync(`${BUNDLES}gl80_outrunner/manifest.json`) && existsSync(`${BUNDLES}gl80_outrunner/bundle.bin`);

describe.skipIf(!gl80)("published gl80_outrunner bundle", () => {
  it("decodes with radial extras and rotor angles", () => {
    const { manifest, buffer } = loadFromDisk("gl80_outrunner");
    const bundle = decodeBundle(manifest, buffer);
    expect(manifest.topology).toBe("radial_flux");
    expect(manifest.mass_ledger).toBeDefined();
    expect(manifest.fault_comparison).toBeDefined();
    const s = Object.values(bundle.states)[0].summary;
    expect(typeof s.phase_current_peak_A).toBe("number");
    expect(typeof s.rotor_angle_deg).toBe("number");
  });
});
