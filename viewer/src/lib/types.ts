/**
 * Exact TypeScript mirror of the viewer bundle contract, schema_version "1.0.0".
 * Source of truth: viewer_pipeline/schema.py and viewer_pipeline/build_bundles.py.
 * Counts are scalar elements; byte_offset and byte_length are bytes into bundle.bin.
 */

export const SCHEMA_VERSION = "1.0.0" as const;

export type BenchmarkId = "thin_arc_axial" | "gl80_outrunner";
export type Topology = "axial_flux" | "radial_flux";
export type GradeId = "n52_catalog" | "n49m_hree_free";
export type ConditionId = "bulk" | "finished";
export type ViewDtype = "float32" | "uint32" | "int16";

export const GRADE_IDS: readonly GradeId[] = ["n52_catalog", "n49m_hree_free"];
export const CONDITION_IDS: readonly ConditionId[] = ["bulk", "finished"];

/** One typed slice of bundle.bin. Offsets are 4-byte aligned by the writer. */
export interface BinaryView {
  byte_offset: number;
  byte_length: number;
  count: number;
  dtype: ViewDtype;
  shape: number[];
}

export interface MeshViews {
  positions: BinaryView; // float32 [n, 3], mm, sector-local frame
  normals: BinaryView; // float32 [n, 3]
  indices: BinaryView; // uint32 [m, 3]
}

export interface MagnetMeshViews extends MeshViews {
  r_mm: BinaryView; // float32 [n]
  theta_deg: BinaryView; // float32 [n]
  z_mm: BinaryView; // float32 [n]
  dist_to_surface_um: BinaryView; // float32 [n]
}

export type MagnetMeshName = "magnet_exterior" | "magnet_cutaway";
export type ShellMeshName = "rotor_back_iron" | "stator_shell" | "air_gap_surface";
export type MeshName = MagnetMeshName | ShellMeshName;
export const MAGNET_MESHES: readonly MagnetMeshName[] = ["magnet_exterior", "magnet_cutaway"];
export const SHELL_MESHES: readonly ShellMeshName[] = ["rotor_back_iron", "stator_shell", "air_gap_surface"];

export type FieldName =
  | "temp_C"
  | "H_rev_axial_kAm"
  | "H_perp_kAm"
  | "Pc"
  | "Hk90_kAm"
  | "margin_kAm"
  | "f_sw";
export const FIELD_NAMES: readonly FieldName[] = [
  "temp_C",
  "H_rev_axial_kAm",
  "H_perp_kAm",
  "Pc",
  "Hk90_kAm",
  "margin_kAm",
  "f_sw",
];

export interface DisplayTile {
  rotate_z_deg: number;
  reflect_z: boolean;
  field_sign: number;
}

export interface GeometryMeta {
  sector_deg: number;
  units: "mm";
  poles: number;
  slots: number;
  pole_pitch_deg: number;
  cell_counts: Partial<Record<ConditionId, number>>;
  display_tiles: DisplayTile[];
  // Axial-only
  r_in?: number;
  r_out?: number;
  arc_deg?: number;
  magnet_mm?: number;
  corner_fillet_mm?: number;
  edge_break_mm?: number;
  z_face_mm?: number;
  // Radial-only
  pole_arc_deg?: number;
  r_mag_in?: number;
  r_mag_out?: number;
  stack?: number;
  gap?: number;
  rpm?: number;
  [key: string]: unknown;
}

export interface GradeInfo {
  label: string;
  Br_T: number;
  Hcj_kAm: number;
}

export interface ConditionInfo {
  coating_um: number;
  skin_um: number;
  bondline_mm: number;
  mesh_overrides?: { rotor_back_iron?: MeshViews };
}

export interface FrameInfo {
  time_ms: number;
  target_C: number;
  label: string;
  rotor_angle_deg: number;
  external_field_kAm?: number; // axial
  phase_peak_current_A?: number; // radial
  H_reverse_q99_kAm?: number; // radial
  [key: string]: unknown;
}

export interface StateSummary {
  time_ms: number;
  label: string;
  rotor_angle_deg: number;
  temp_mean_C: number;
  temp_min_C: number;
  temp_max_C: number;
  H_opp_q95_kAm: number;
  H_opp_q99_kAm: number;
  H_perp_q95_kAm: number;
  obliquity_q95_deg: number;
  min_margin_kAm: number;
  q05_margin_kAm: number;
  vol_frac_demag_pct: number;
  grinding_damage_um: number;
  coating_um: number;
  bondline_mm: number;
  B1_gap_T: number;
  B_peak_gap_T: number;
  B1_quadrature_change_T: number;
  iterations: number;
  constitutive_residual: number;
  grinding_damage_B1_loss_pct: number;
  coating_bondline_B1_loss_pct: number;
  decomposition_frame: number;
  perm_cold_return_loss_pct: number;
  cold_baseline_B1_T: number;
  cold_return_B1_T: number;
  i2r_winding_heat_delta_pct: number;
  i2r_delta_vs_cold_pct: number;
  i2r_reference_label: string;
  external_field_kAm?: number; // axial
  gap_face_heat_flux_W_m2?: number; // axial
  phase_current_peak_A?: number; // radial
  published_2d_q99_kAm?: number; // radial
  stator_heat_source_W_m3?: number; // radial
}

export type FieldSnapshot = Record<FieldName, number>;

export type PresetProbeId = "worst_corner" | "ground_skin" | "magnet_core";
export const PRESET_PROBE_IDS: readonly PresetProbeId[] = ["worst_corner", "ground_skin", "magnet_core"];

export interface PresetProbe {
  id: PresetProbeId;
  label: string;
  mesh: MagnetMeshName;
  vertex_index: number;
  snapshot: FieldSnapshot;
}

export interface StreamlineViews {
  offsets: BinaryView; // uint32 [lines + 1]
  positions: BinaryView; // float32 [points, 3], full display frame (already tiled)
  B_mag_T: BinaryView; // float32 [points]
}

export interface StateEntry {
  summary: StateSummary;
  fields: Record<MagnetMeshName, Record<FieldName, BinaryView>>;
  preset_probes: PresetProbe[];
  streamlines: StreamlineViews;
}

export interface ControlSolve {
  grade: GradeId;
  frame: number;
  skin_um: number;
  coating_um: number;
  bondline_mm: number;
  B1_gap_T: number;
}

export interface MassLedger {
  rotor_saved_g: number;
  copper_added_g: number;
  net_delta_g: number;
  conditional_steel_ring_net_delta_g: number;
}

export interface FaultComparison {
  peak_3d_q99_kAm: number;
  published_peak_frame_q99_kAm: number;
  published_material_envelope_q99_kAm: number;
  expected_regime_kAm: [number, number];
  within_expected_regime: boolean;
}

export interface Manifest {
  schema_version: typeof SCHEMA_VERSION;
  benchmark_id: BenchmarkId;
  title: string;
  subtitle: string;
  topology: Topology;
  evidence_class: "modeled_design_prior";
  solver_stack: Record<string, string>;
  geometry_meta: GeometryMeta;
  citations: string[];
  grades: Record<GradeId, GradeInfo>;
  conditions: Record<ConditionId, ConditionInfo>;
  frames: FrameInfo[];
  states: Record<string, StateEntry>;
  meshes: Record<MagnetMeshName, MagnetMeshViews> & Record<ShellMeshName, MeshViews>;
  control_solves: ControlSolve[];
  color_scale: { margin_min_kAm: number; margin_max_kAm: number; zero_contour_kAm: number };
  bundle_bytes: { raw: number; gzip: number };
  build_seconds: number;
  field_sampling: string;
  knee_definition: string;
  knee_zero_definition: string;
  obliquity_q95_definition: string;
  material_transfer: string;
  B1_definition: string;
  control_definition: string;
  thermal_model: string;
  history_definition: string;
  // Radial-only extras
  mass_ledger?: MassLedger;
  fault_comparison?: FaultComparison;
  winding_model?: string;
  coil_source?: string;
  thermal_load?: string;
  trace_sha256?: string;
}

/* ------------------------------------------------------------------ */
/* Decoded (typed-array) views                                         */
/* ------------------------------------------------------------------ */

export interface DecodedMesh {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

export interface DecodedMagnetMesh extends DecodedMesh {
  r_mm: Float32Array;
  theta_deg: Float32Array;
  z_mm: Float32Array;
  dist_to_surface_um: Float32Array;
}

export interface DecodedStreamlines {
  offsets: Uint32Array;
  positions: Float32Array;
  B_mag_T: Float32Array;
  lineCount: number;
}

export interface DecodedState {
  key: string;
  summary: StateSummary;
  fields: Record<MagnetMeshName, Record<FieldName, Float32Array>>;
  presets: PresetProbe[];
  streamlines: DecodedStreamlines;
}

export interface DecodedBundle {
  manifest: Manifest;
  meshes: Record<MagnetMeshName, DecodedMagnetMesh> & Record<ShellMeshName, DecodedMesh>;
  backIronOverride: Partial<Record<ConditionId, DecodedMesh>>;
  states: Record<string, DecodedState>;
  byteLength: number;
}

export function stateKey(grade: GradeId, condition: ConditionId, frame: number): string {
  return `${grade}__${condition}__${frame}`;
}
