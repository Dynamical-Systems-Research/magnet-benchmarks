/**
 * Fetches manifest.json + bundle.bin and slices zero-copy typed views.
 * Validation mirrors viewer_pipeline/schema.py read_view exactly. No physics
 * is computed here: every number the viewer shows is read from the bundle.
 */
import {
  CONDITION_IDS,
  FIELD_NAMES,
  GRADE_IDS,
  MAGNET_MESHES,
  PRESET_PROBE_IDS,
  SCHEMA_VERSION,
  SHELL_MESHES,
  type BenchmarkId,
  type BinaryView,
  type DecodedBundle,
  type DecodedMagnetMesh,
  type DecodedMesh,
  type DecodedState,
  type DecodedStreamlines,
  type DisplayTile,
  type FieldName,
  type MagnetMeshName,
  type MagnetMeshViews,
  type Manifest,
  type MeshViews,
  type StateEntry,
  type StateSummary,
  stateKey,
} from "./types";

export class BundleError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BundleError";
  }
}

const ITEM_SIZE = { float32: 4, uint32: 4, int16: 2 } as const;

type ViewArray<D extends BinaryView["dtype"]> = D extends "float32"
  ? Float32Array
  : D extends "uint32"
    ? Uint32Array
    : Int16Array;

/** Strictly validated typed view into the bundle buffer (no copy). */
export function readView<D extends BinaryView["dtype"]>(
  buffer: ArrayBuffer,
  view: BinaryView,
  expectDtype?: D,
): ViewArray<D> {
  const { byte_offset: offset, byte_length: size, count, dtype, shape } = view;
  if (expectDtype && dtype !== expectDtype) {
    throw new BundleError(`Expected ${expectDtype} view, got ${dtype}`);
  }
  if (!(dtype in ITEM_SIZE)) throw new BundleError(`Unsupported dtype ${String(dtype)}`);
  const item = ITEM_SIZE[dtype];
  requirePositiveShape(view, "view");
  const product = shape.reduce((a, b) => a * b, 1);
  if (
    !Number.isInteger(offset) ||
    !Number.isInteger(size) ||
    !Number.isInteger(count) ||
    offset < 0 ||
    offset % 4 !== 0 ||
    count <= 0 ||
    size !== count * item ||
    offset + size > buffer.byteLength ||
    product !== count
  ) {
    throw new BundleError(
      `Invalid binary view bounds (offset ${offset}, length ${size}, count ${count}, buffer ${buffer.byteLength})`,
    );
  }
  switch (dtype) {
    case "float32":
      return new Float32Array(buffer, offset, count) as ViewArray<D>;
    case "uint32":
      return new Uint32Array(buffer, offset, count) as ViewArray<D>;
    default:
      return new Int16Array(buffer, offset, count) as ViewArray<D>;
  }
}

function requirePositiveShape(view: BinaryView, label: string): void {
  const { shape } = view;
  if (!Array.isArray(shape) || shape.length === 0 || !shape.every((d) => Number.isInteger(d) && d > 0)) {
    throw new BundleError(`${label} has shape ${JSON.stringify(shape)}: every dimension must be a positive integer`);
  }
}

function expectShape(view: BinaryView, cols: number | null, label: string): number {
  requirePositiveShape(view, label);
  const ok = cols === null ? view.shape.length === 1 : view.shape.length === 2 && view.shape[1] === cols;
  if (!ok) throw new BundleError(`${label} has shape [${view.shape.join(", ")}]`);
  return view.shape[0];
}

/** Every float in a decoded array must be finite; NaN never reaches a shader or the HUD. */
function requireFinite(arr: Float32Array, label: string): Float32Array {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) throw new BundleError(`${label} has a non-finite value at element ${i}`);
  }
  return arr;
}

function decodeMesh(buffer: ArrayBuffer, views: MeshViews, label: string): DecodedMesh {
  const n = expectShape(views.positions, 3, `${label}.positions`);
  if (expectShape(views.normals, 3, `${label}.normals`) !== n) {
    throw new BundleError(`${label} normals and positions differ in length`);
  }
  const m = expectShape(views.indices, 3, `${label}.indices`);
  const positions = readView(buffer, views.positions, "float32");
  const normals = readView(buffer, views.normals, "float32");
  const indices = readView(buffer, views.indices, "uint32");
  for (let i = 0; i < indices.length; i++) {
    if (indices[i] >= n) throw new BundleError(`${label} index ${indices[i]} out of range ${n}`);
  }
  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i]) || !Number.isFinite(normals[i])) {
      throw new BundleError(`${label} has non-finite geometry`);
    }
  }
  return { positions, normals, indices, vertexCount: n, triangleCount: m };
}

function decodeMagnetMesh(buffer: ArrayBuffer, views: MagnetMeshViews, label: string): DecodedMagnetMesh {
  const base = decodeMesh(buffer, views, label);
  const scalar = (v: BinaryView, name: string) => {
    if (expectShape(v, null, `${label}.${name}`) !== base.vertexCount) {
      throw new BundleError(`${label}.${name} length does not match vertex count`);
    }
    return requireFinite(readView(buffer, v, "float32"), `${label}.${name}`);
  };
  return {
    ...base,
    r_mm: scalar(views.r_mm, "r_mm"),
    theta_deg: scalar(views.theta_deg, "theta_deg"),
    z_mm: scalar(views.z_mm, "z_mm"),
    dist_to_surface_um: scalar(views.dist_to_surface_um, "dist_to_surface_um"),
  };
}

function decodeStreamlines(buffer: ArrayBuffer, entry: StateEntry, key: string): DecodedStreamlines {
  const v = entry.streamlines;
  const points = expectShape(v.positions, 3, `${key}.streamlines.positions`);
  const offsets = readView(buffer, v.offsets, "uint32");
  const positions = requireFinite(readView(buffer, v.positions, "float32"), `${key}.streamlines.positions`);
  const B = requireFinite(readView(buffer, v.B_mag_T, "float32"), `${key}.streamlines.B_mag_T`);
  if (B.length !== points) throw new BundleError(`${key} B_mag_T length mismatch`);
  if (offsets[0] !== 0 || offsets[offsets.length - 1] !== points) {
    throw new BundleError(`${key} streamline offsets do not span the point array`);
  }
  for (let i = 1; i < offsets.length; i++) {
    if (offsets[i] - offsets[i - 1] < 2) throw new BundleError(`${key} streamline ${i - 1} has < 2 points`);
  }
  return { offsets, positions, B_mag_T: B, lineCount: offsets.length - 1 };
}

/** Summary fields the HUD and storyboard print; each must be finite. */
const REQUIRED_SUMMARY: (keyof StateSummary)[] = [
  "min_margin_kAm",
  "rotor_angle_deg",
  "temp_mean_C",
  "vol_frac_demag_pct",
  "B1_gap_T",
  "grinding_damage_B1_loss_pct",
  "coating_bondline_B1_loss_pct",
  "perm_cold_return_loss_pct",
  "i2r_winding_heat_delta_pct",
];

function validateSummary(summary: StateSummary | undefined, key: string, frameCount: number): void {
  if (!summary || typeof summary !== "object") throw new BundleError(`${key} has no summary`);
  for (const f of REQUIRED_SUMMARY) {
    if (!Number.isFinite(summary[f])) throw new BundleError(`${key}.summary.${f} is not finite (${String(summary[f])})`);
  }
  const d = summary.decomposition_frame;
  if (!Number.isInteger(d) || d < 0 || d >= frameCount) {
    throw new BundleError(`${key}.summary.decomposition_frame ${String(d)} is not a keyframe index`);
  }
}

function validateTiles(tiles: unknown): void {
  if (!Array.isArray(tiles) || tiles.length === 0) throw new BundleError("No display tiles");
  tiles.forEach((t: Partial<DisplayTile> | null, i) => {
    if (
      !t ||
      !Number.isFinite(t.rotate_z_deg) ||
      typeof t.reflect_z !== "boolean" ||
      !Number.isFinite(t.field_sign)
    ) {
      throw new BundleError(
        `display_tiles[${i}] needs finite rotate_z_deg, boolean reflect_z and finite field_sign (got ${JSON.stringify(t)})`,
      );
    }
  });
}

function decodeState(
  buffer: ArrayBuffer,
  key: string,
  entry: StateEntry,
  meshes: Record<MagnetMeshName, DecodedMagnetMesh>,
  frameCount: number,
): DecodedState {
  const fields = {} as DecodedState["fields"];
  for (const mesh of MAGNET_MESHES) {
    const views = entry.fields?.[mesh];
    if (!views) throw new BundleError(`${key} is missing fields for ${mesh}`);
    const out = {} as Record<FieldName, Float32Array>;
    for (const name of FIELD_NAMES) {
      const view = views[name];
      if (!view) throw new BundleError(`${key}.${mesh} is missing ${name}`);
      const arr = requireFinite(readView(buffer, view, "float32"), `${key}.${mesh}.${name}`);
      if (arr.length !== meshes[mesh].vertexCount) {
        throw new BundleError(`${key}.${mesh}.${name} length ${arr.length} != ${meshes[mesh].vertexCount}`);
      }
      out[name] = arr;
    }
    fields[mesh] = out;
  }
  validateSummary(entry.summary, key, frameCount);
  if (!Array.isArray(entry.preset_probes)) throw new BundleError(`${key} has no preset_probes list`);
  for (const p of entry.preset_probes) {
    if (!PRESET_PROBE_IDS.includes(p.id)) throw new BundleError(`${key} has unknown preset ${String(p.id)}`);
    if (!MAGNET_MESHES.includes(p.mesh)) throw new BundleError(`${key} preset ${p.id} names unknown mesh ${String(p.mesh)}`);
    const n = meshes[p.mesh].vertexCount;
    if (!Number.isInteger(p.vertex_index) || p.vertex_index < 0 || p.vertex_index > n - 1) {
      throw new BundleError(`${key} preset ${p.id} vertex_index ${String(p.vertex_index)} is not an integer in [0, ${n - 1}]`);
    }
    for (const f of FIELD_NAMES) {
      if (!Number.isFinite(p.snapshot?.[f])) throw new BundleError(`${key} preset ${p.id} snapshot.${f} is not finite`);
    }
  }
  return {
    key,
    summary: entry.summary,
    fields,
    presets: entry.preset_probes,
    streamlines: decodeStreamlines(buffer, entry, key),
  };
}

/** Decode every view up-front so state switches are pure attribute swaps. */
export function decodeBundle(manifest: Manifest, buffer: ArrayBuffer): DecodedBundle {
  if (manifest.schema_version !== SCHEMA_VERSION) {
    throw new BundleError(`Unsupported schema_version ${String(manifest.schema_version)}`);
  }
  if (manifest.evidence_class !== "modeled_design_prior") {
    throw new BundleError(`Unexpected evidence_class ${String(manifest.evidence_class)}`);
  }
  validateTiles(manifest.geometry_meta?.display_tiles);
  const frames = manifest.frames;
  if (!Array.isArray(frames) || frames.length === 0) throw new BundleError("Bundle has no keyframes");
  frames.forEach((f, i) => {
    if (!Number.isFinite(f?.target_C) || !Number.isFinite(f?.rotor_angle_deg)) {
      throw new BundleError(`frames[${i}] needs finite target_C and rotor_angle_deg`);
    }
  });
  // Every grade x condition x keyframe must be solved: the UI can select any of them.
  for (const g of GRADE_IDS) {
    for (const c of CONDITION_IDS) {
      for (let i = 0; i < frames.length; i++) {
        const k = stateKey(g, c, i);
        if (!manifest.states?.[k]) throw new BundleError(`Bundle is missing required state ${k}`);
      }
    }
  }
  const magnet = {} as Record<MagnetMeshName, DecodedMagnetMesh>;
  for (const name of MAGNET_MESHES) magnet[name] = decodeMagnetMesh(buffer, manifest.meshes[name], name);
  const shells = {} as Record<(typeof SHELL_MESHES)[number], DecodedMesh>;
  for (const name of SHELL_MESHES) shells[name] = decodeMesh(buffer, manifest.meshes[name], name);
  const backIronOverride: DecodedBundle["backIronOverride"] = {};
  for (const c of CONDITION_IDS) {
    const o = manifest.conditions[c]?.mesh_overrides?.rotor_back_iron;
    if (o) backIronOverride[c] = decodeMesh(buffer, o, `${c}.rotor_back_iron`);
  }
  const states: Record<string, DecodedState> = {};
  for (const [key, entry] of Object.entries(manifest.states)) {
    states[key] = decodeState(buffer, key, entry, magnet, frames.length);
  }
  return {
    manifest,
    meshes: { ...magnet, ...shells },
    backIronOverride,
    states,
    byteLength: buffer.byteLength,
  };
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

function joinUrl(base: string, ...parts: string[]): string {
  return [base.replace(/\/+$/, ""), ...parts].join("/");
}

/** Parse a manifest, returning null for HTML fallbacks or a different benchmark. */
export async function fetchManifest(
  baseUrl: string,
  id: BenchmarkId,
  fetchImpl: FetchLike = fetch,
  init?: RequestInit,
): Promise<Manifest | null> {
  let res: Response;
  try {
    res = await fetchImpl(joinUrl(baseUrl, id, "manifest.json"), init);
  } catch {
    return null;
  }
  if (!res.ok) return null;
  let parsed: unknown;
  try {
    // Dev servers answer missing files with index.html, so parse before trusting.
    parsed = JSON.parse(await res.text());
  } catch {
    return null;
  }
  const m = parsed as Partial<Manifest> | null;
  if (!m || m.benchmark_id !== id || m.schema_version !== SCHEMA_VERSION) return null;
  return m as Manifest;
}

export async function loadBundle(
  baseUrl: string,
  id: BenchmarkId,
  fetchImpl: FetchLike = fetch,
): Promise<DecodedBundle> {
  const manifest = await fetchManifest(baseUrl, id, fetchImpl);
  if (!manifest) throw new BundleError(`Bundle ${id} is not available`);
  const res = await fetchImpl(joinUrl(baseUrl, id, "bundle.bin"));
  if (!res.ok) throw new BundleError(`bundle.bin for ${id} returned HTTP ${res.status}`);
  const buffer = await res.arrayBuffer();
  if (manifest.bundle_bytes && buffer.byteLength !== manifest.bundle_bytes.raw) {
    throw new BundleError(
      `bundle.bin for ${id} is ${buffer.byteLength} bytes, manifest declares ${manifest.bundle_bytes.raw}`,
    );
  }
  return decodeBundle(manifest, buffer);
}

/** True when a complete, schema-valid manifest is on disk for this benchmark. */
export async function isBundleAvailable(
  baseUrl: string,
  id: BenchmarkId,
  fetchImpl: FetchLike = fetch,
): Promise<boolean> {
  return (await fetchManifest(baseUrl, id, fetchImpl, { cache: "no-store" })) !== null;
}
