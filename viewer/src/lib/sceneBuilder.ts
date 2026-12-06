/**
 * Imperative Three.js engine for the motor-magnet viewer. React owns the HUD;
 * this class owns WebGL. Everything shown is decoded from the bundle: state
 * switches only swap margin attributes, streamline meshes and the rotor angle.
 */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { bColor } from "./colorScale";
import {
  ARROW_SIZE_MM,
  buildShellTiles,
  buildStreamlineGeometry,
  DISPLAY_TAUBIN,
  buildTileGeometry,
  featureEdges,
  smoothSurfaceScalar,
  TUBE_RADIAL_SEGMENTS,
  TUBE_RADIUS_MM,
  vertexAdjacency,
  type VertexAdjacency,
} from "./geometry";
import { clampBarycentric, barycentric, interpolate, tileInverse, tileNormal, vertexOf, type Vec3 } from "./probeMath";
import { MAGNET_FRAGMENT, MAGNET_VERTEX, TUBE_FRAGMENT, TUBE_VERTEX } from "./shaders";
import type { ArrowStation } from "./geometry";
import {
  MAGNET_MESHES,
  type ConditionId,
  type DecodedBundle,
  type DecodedMesh,
  type DisplayTile,
  type MagnetMeshName,
  type PresetProbe,
} from "./types";

export interface ProbeTarget {
  mesh: MagnetMeshName;
  tileIndex: number;
  tri: [number, number, number];
  weights: Vec3;
}

export interface CameraPose {
  azimuthDeg: number;
  elevationDeg: number;
  distance: number;
}

/** One capture frame shows exactly one solved state (no cross-state blending). */
export interface CaptureFrameSpec {
  state: string;
  cutFade: number;
  pose: CameraPose;
  timeS: number;
  probe: ProbeTarget | null;
}

export interface EngineOptions {
  capture: boolean;
  reducedMotion: boolean;
}

interface Framing {
  target: THREE.Vector3;
  pose: CameraPose;
  radius: number; // mm of the hero region that must stay in frame on narrow screens
  fov: number;
  minDistance: number;
  maxDistance: number;
}

const DEG = Math.PI / 180;
const BLEND_MS = 320;
const CUT_MS = 650;
/** Shared with MAGNET_FRAGMENT: the cut wedge is discarded once uCutFade exceeds this. */
export const CUT_VISIBLE_EPS = 0.001;

function easeInOut(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export function framingFor(bundle: DecodedBundle): Framing {
  if (bundle.manifest.topology === "radial_flux") {
    return {
      target: new THREE.Vector3(33, 4, 0),
      pose: { azimuthDeg: 24, elevationDeg: 30, distance: 112 },
      radius: 30,
      fov: 30,
      minDistance: 40,
      maxDistance: 260,
    };
  }
  return {
    target: new THREE.Vector3(47.5, 2.5, 0),
    pose: { azimuthDeg: 38, elevationDeg: 25, distance: 94 },
    radius: 25,
    fov: 30,
    minDistance: 35,
    maxDistance: 240,
  };
}

function poseToPosition(target: THREE.Vector3, pose: CameraPose): THREE.Vector3 {
  const az = pose.azimuthDeg * DEG;
  const el = pose.elevationDeg * DEG;
  return new THREE.Vector3(
    target.x + pose.distance * Math.cos(el) * Math.cos(az),
    target.y + pose.distance * Math.cos(el) * Math.sin(az),
    target.z + pose.distance * Math.sin(el),
  );
}

interface MagnetTile {
  solid: THREE.Mesh;
  ghost: THREE.Mesh | null;
  tileIndex: number;
  mesh: MagnetMeshName;
  cut: boolean;
}

export class MagnetScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls | null;
  private container: HTMLElement;
  private opts: EngineOptions;
  private bundle: DecodedBundle | null = null;
  private framing: Framing | null = null;

  private rotor = new THREE.Group();
  private stator = new THREE.Group();
  private fieldGroup = new THREE.Group();
  private probeGroup = new THREE.Group();
  private probeFace = new THREE.Group();
  private hardware = new THREE.Group();
  private backIron = new THREE.Group();
  private gapPlane = new THREE.Group();

  private magnetTiles: MagnetTile[] = [];
  private marginA: Record<MagnetMeshName, THREE.BufferAttribute> | null = null;
  private marginB: Record<MagnetMeshName, THREE.BufferAttribute> | null = null;
  private thetaAttr: Record<MagnetMeshName, THREE.BufferAttribute> | null = null;
  private shared = {
    uMix: { value: 1 },
    uCutFade: { value: 0 },
    uCutLimit: { value: 6.5 },
    uGhostOpacity: { value: 0.14 },
    uContour: { value: 1 },
  };
  private tubeTime = { value: 0 };
  private tubeCache = new Map<string, FieldLineSet>();
  private tubeRadius: number = TUBE_RADIUS_MM.axial_flux;
  private arrowSize: { radius: number; length: number } = ARROW_SIZE_MM.axial_flux;
  /** Display-only Taubin-smoothed margins per state and magnet mesh (probes never read these). */
  private displayMargins = new Map<string, Record<MagnetMeshName, Float32Array>>();
  /** Minimum displayed (smoothed) margin per state, over every magnet mesh. */
  private displayMin = new Map<string, number>();
  /** States whose margins can be on screen right now (the blend's sources and target). */
  private shownKeys: string[] = [];
  private adjacency: Record<MagnetMeshName, VertexAdjacency> | null = null;
  private renderListeners = new Set<() => void>();

  private currentState: string | null = null;
  private condition: ConditionId = "finished";
  private blend: { start: number } | null = null;
  private cut = { value: 0, target: 0, from: 0, start: 0 };
  private probeTarget: ProbeTarget | null = null;
  private cameraAnim: { start: number; fromPos: THREE.Vector3; toPos: THREE.Vector3; fromT: THREE.Vector3; toT: THREE.Vector3 } | null = null;
  private fieldLinesOn = true;
  private frameShift = { x: 0, y: 0 };
  private raf = 0;
  private lastTick = 0;
  private resizeObserver: ResizeObserver | null = null;
  private disposed = false;
  private raycaster = new THREE.Raycaster();
  private pmrem: THREE.PMREMGenerator;
  private envTexture: THREE.Texture | null = null;
  /** Called after every rendered frame (interactive loop and each capture frame). */
  addRenderListener(fn: () => void): () => void {
    this.renderListeners.add(fn);
    return () => this.renderListeners.delete(fn);
  }

  constructor(container: HTMLElement, opts: EngineOptions) {
    this.container = container;
    this.opts = opts;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: opts.capture,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.setPixelRatio(opts.capture ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.domElement.className = "mmv-canvas";
    this.renderer.domElement.setAttribute("aria-label", "3D magnet assembly. Click a magnet to probe.");
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(30, 1, 0.5, 2000);
    this.camera.up.set(0, 0, 1);

    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTexture = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTexture;
    this.scene.environmentIntensity = 0.55;

    const hemi = new THREE.HemisphereLight(0xcfe3ff, 0x0b1018, 0.9);
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(60, 80, 120);
    const rim = new THREE.DirectionalLight(0x9cc8ff, 0.9);
    rim.position.set(-90, -40, 40);
    this.scene.add(hemi, key, rim);

    this.rotor.add(this.backIron, this.probeGroup);
    this.hardware.add(this.stator, this.gapPlane);
    this.scene.add(this.rotor, this.hardware, this.fieldGroup);

    if (opts.capture) {
      this.controls = null;
    } else {
      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.rotateSpeed = 0.7;
      this.controls.zoomSpeed = 0.8;
      this.controls.panSpeed = 0.6;
      this.controls.addEventListener("start", () => {
        this.cameraAnim = null;
      });
    }
    this.resize();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    if (!opts.capture) this.loop();
  }

  /* -------------------------------------------------------------- */
  /* Bundle build                                                    */
  /* -------------------------------------------------------------- */

  load(bundle: DecodedBundle, condition: ConditionId): void {
    this.clearBundle();
    this.bundle = bundle;
    this.condition = condition;
    const meta = bundle.manifest.geometry_meta;
    const tiles = meta.display_tiles;
    const radial = bundle.manifest.topology === "radial_flux";
    this.tubeRadius = TUBE_RADIUS_MM[bundle.manifest.topology];
    this.arrowSize = ARROW_SIZE_MM[bundle.manifest.topology];
    this.adjacency = {} as Record<MagnetMeshName, VertexAdjacency>;
    for (const name of MAGNET_MESHES) {
      const mesh = bundle.meshes[name];
      this.adjacency[name] = vertexAdjacency(mesh.indices, mesh.vertexCount);
    }
    this.shared.uCutLimit.value = radial ? (meta.pole_arc_deg ?? meta.pole_pitch_deg) / 2 + 0.3 : (meta.arc_deg ?? 12) / 2 + 0.5;

    // Shared, zero-copy-per-tile margin attributes: one upload updates all six tiles.
    this.marginA = {} as Record<MagnetMeshName, THREE.BufferAttribute>;
    this.marginB = {} as Record<MagnetMeshName, THREE.BufferAttribute>;
    this.thetaAttr = {} as Record<MagnetMeshName, THREE.BufferAttribute>;
    for (const name of MAGNET_MESHES) {
      const n = bundle.meshes[name].vertexCount;
      this.marginA[name] = new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
      this.marginB[name] = new THREE.BufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
      this.thetaAttr[name] = new THREE.BufferAttribute(bundle.meshes[name].theta_deg, 1);
    }

    const centerTiles = new Set(
      tiles.map((t, i) => (Math.abs(t.rotate_z_deg) < 1e-6 ? i : -1)).filter((i) => i >= 0),
    );
    tiles.forEach((tile, i) => {
      for (const name of MAGNET_MESHES) {
        const isCut = name === "magnet_cutaway";
        if (isCut && !centerTiles.has(i)) continue; // the slice plane is only opened on the centre pole
        const g = buildTileGeometry(bundle.meshes[name], tile);
        g.setAttribute("aMarginA", this.marginA![name]);
        g.setAttribute("aMarginB", this.marginB![name]);
        g.setAttribute("aTheta", this.thetaAttr![name]);
        const cutEnabled = !isCut && centerTiles.has(i);
        const solid = new THREE.Mesh(g, this.magnetMaterial(cutEnabled, false, isCut));
        solid.userData = { tileIndex: i, mesh: name };
        solid.renderOrder = 1;
        let ghost: THREE.Mesh | null = null;
        if (cutEnabled) {
          ghost = new THREE.Mesh(g, this.magnetMaterial(true, true, false));
          ghost.renderOrder = 6;
          ghost.raycast = () => undefined;
          this.rotor.add(ghost);
        }
        if (isCut) solid.visible = false;
        this.rotor.add(solid);
        this.magnetTiles.push({ solid, ghost, tileIndex: i, mesh: name, cut: cutEnabled });
      }
    });

    this.buildBackIron(condition);
    // Stator hardware (coreless PCB disc, or slotted M19 teeth and copper coils):
    // warm muted bronze-copper so it never reads as the cool steel back iron.
    this.buildShell(bundle.meshes.stator_shell, this.stator, tiles, meta.sector_deg, STATOR_LOOK);
    // A z = 0 midplane sheet is drawn once per rotation; buildShellTiles handles it.
    this.buildShell(bundle.meshes.air_gap_surface, this.gapPlane, tiles, meta.sector_deg, GAP_LOOK);

    disposeGroup(this.probeGroup);
    this.probeGroup.add(this.buildProbeMarker());
    this.probeGroup.visible = false;
    this.framing = framingFor(bundle);
    this.camera.fov = this.framing.fov;
    this.resetCamera(false);
  }

  private magnetMaterial(cutEnabled: boolean, ghost: boolean, isCutaway: boolean): THREE.ShaderMaterial {
    const m = new THREE.ShaderMaterial({
      vertexShader: MAGNET_VERTEX,
      fragmentShader: MAGNET_FRAGMENT,
      uniforms: {
        ...this.shared,
        uCutEnabled: { value: cutEnabled ? 1 : 0 },
        uGhost: { value: ghost ? 1 : 0 },
      },
      side: isCutaway ? THREE.DoubleSide : THREE.FrontSide,
      transparent: ghost,
      depthWrite: !ghost,
    });
    if (isCutaway) {
      m.polygonOffset = true;
      m.polygonOffsetFactor = -1;
      m.polygonOffsetUnits = -1;
    }
    return m;
  }

  private buildShell(
    mesh: DecodedMesh,
    group: THREE.Group,
    tiles: DisplayTile[],
    sectorDeg: number,
    look: ShellLook,
  ): void {
    const mat = new THREE.MeshPhysicalMaterial({
      color: look.color,
      metalness: look.metalness,
      roughness: look.roughness,
      transparent: true,
      opacity: look.opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
      clearcoat: look.clearcoat ?? 0,
      clearcoatRoughness: 0.5,
      // Bind the environment explicitly: with envMap null, three.js substitutes
      // scene.environmentIntensity and ignores the per-material intensity.
      envMap: this.envTexture,
      envMapIntensity: this.scene.environmentIntensity * (look.envIntensity ?? 1),
    });
    const edgeMat = new THREE.LineBasicMaterial({
      color: look.edgeColor ?? 0xc9d6e6,
      transparent: true,
      opacity: look.edgeOpacity,
      depthWrite: false,
    });
    for (const { geometry: g } of buildShellTiles(mesh, tiles, sectorDeg)) {
      const m = new THREE.Mesh(g, mat);
      m.renderOrder = 3;
      m.raycast = () => undefined;
      group.add(m);
      if (look.edgeOpacity > 0) {
        const e = new THREE.LineSegments(featureEdges(g), edgeMat);
        e.renderOrder = 4;
        e.raycast = () => undefined;
        group.add(e);
      }
    }
  }

  private buildBackIron(condition: ConditionId): void {
    const bundle = this.bundle;
    if (!bundle) return;
    disposeGroup(this.backIron);
    const mesh = bundle.backIronOverride[condition] ?? bundle.meshes.rotor_back_iron;
    this.buildShell(mesh, this.backIron, bundle.manifest.geometry_meta.display_tiles, bundle.manifest.geometry_meta.sector_deg, BACK_IRON_LOOK);
  }

  private buildProbeMarker(): THREE.Group {
    const g = new THREE.Group();
    // CAD reticle: a crisp light ring with a graphite keyline so it reads on red and teal alike.
    const light = new THREE.MeshBasicMaterial({ color: 0xf0f4f8, transparent: true, depthTest: false, side: THREE.DoubleSide });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.66, 0.78, 48), light);
    const halo = new THREE.Mesh(
      new THREE.RingGeometry(0.78, 0.9, 64),
      new THREE.MeshBasicMaterial({ color: 0x0a0e14, transparent: true, opacity: 0.7, depthTest: false, side: THREE.DoubleSide }),
    );
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.12, 24), light);
    const hair = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute(
        "position",
        new THREE.Float32BufferAttribute(
          [-1.6, 0, 0, -0.95, 0, 0, 0.95, 0, 0, 1.6, 0, 0, 0, -1.6, 0, 0, -0.95, 0, 0, 0.95, 0, 0, 1.6, 0],
          3,
        ),
      ),
      new THREE.LineBasicMaterial({ color: 0xf0f4f8, transparent: true, opacity: 0.9, depthTest: false }),
    );
    // Stem along the surface normal; the reticle itself billboards toward the camera.
    const stem = new THREE.Line(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 2.6], 3)),
      new THREE.LineBasicMaterial({ color: 0xf0f4f8, transparent: true, opacity: 0.75, depthTest: false }),
    );
    for (const o of [ring, halo, dot, hair, stem]) {
      o.renderOrder = 20;
      o.raycast = () => undefined;
    }
    this.probeFace = new THREE.Group();
    this.probeFace.add(ring, halo, dot, hair);
    g.add(stem, this.probeFace);
    return g;
  }

  /* -------------------------------------------------------------- */
  /* State                                                           */
  /* -------------------------------------------------------------- */

  /**
   * GPU margin attributes for one state: DISPLAY_TAUBIN smoothing of the exact
   * bundle values, clamped to each vertex's 1-ring range. Shading only; raycast probes,
   * presets and every readout use the unsmoothed bundle arrays.
   */
  private displayMarginsFor(key: string): Record<MagnetMeshName, Float32Array> {
    const cached = this.displayMargins.get(key);
    if (cached) return cached;
    const bundle = this.bundle;
    const state = bundle?.states[key];
    if (!bundle || !state || !this.adjacency) throw new Error(`Unknown state ${key}`);
    const out = {} as Record<MagnetMeshName, Float32Array>;
    for (const name of MAGNET_MESHES) {
      const { iterations, lambda, mu } = DISPLAY_TAUBIN;
      out[name] = smoothSurfaceScalar(bundle.meshes[name].indices, state.fields[name].margin_kAm, iterations, lambda, mu, this.adjacency[name]);
    }
    this.displayMargins.set(key, out);
    let min = Infinity;
    for (const name of MAGNET_MESHES) for (const v of out[name]) if (Number.isFinite(v) && v < min) min = v;
    this.displayMin.set(key, min);
    return out;
  }

  /**
   * The 0 kA/m knee contour is drawn only when a shown state actually reaches
   * it. An all-positive state (every displayed margin > 0) gets uContour = 0,
   * so grazing triangles with a huge screen-space derivative can never paint a
   * false knee hairline on it.
   */
  private setShownKeys(keys: string[]): void {
    this.shownKeys = [...new Set(keys)];
    const reaches = this.shownKeys.some((k) => {
      this.displayMarginsFor(k);
      return !((this.displayMin.get(k) ?? -Infinity) > 0);
    });
    this.shared.uContour.value = reaches ? 1 : 0;
  }

  private writeMargins(target: Record<MagnetMeshName, THREE.BufferAttribute>, key: string): void {
    if (!this.bundle?.states[key]) throw new Error(`Unknown state ${key}`);
    const display = this.displayMarginsFor(key);
    for (const name of MAGNET_MESHES) {
      (target[name].array as Float32Array).set(display[name]);
      target[name].needsUpdate = true;
    }
  }

  /** Interactive state switch with a short margin crossfade (HUD shows exact target values). */
  showState(key: string, animate: boolean): void {
    if (!this.bundle || !this.marginA || !this.marginB) return;
    const state = this.bundle.states[key];
    if (!state) throw new Error(`Unknown state ${key}`);
    const first = this.currentState === null;
    // A grade switch snaps like a capture frame: crossfading N52 into N49M would
    // flash N52's knee violation under the N49M header for the blend duration.
    const gradeOf = (k: string) => k.split("__")[0];
    const gradeChanged = !first && gradeOf(this.currentState!) !== gradeOf(key);
    if (first || gradeChanged || !animate || this.opts.reducedMotion) {
      this.writeMargins(this.marginA, key);
      this.writeMargins(this.marginB, key);
      this.shared.uMix.value = 1;
      this.blend = null;
      this.setShownKeys([key]);
    } else {
      // Freeze whatever is on screen into A, then blend toward B.
      const t = this.shared.uMix.value;
      for (const name of MAGNET_MESHES) {
        const a = this.marginA[name].array as Float32Array;
        const b = this.marginB[name].array as Float32Array;
        for (let i = 0; i < a.length; i++) a[i] = a[i] + (b[i] - a[i]) * t;
        this.marginA[name].needsUpdate = true;
      }
      this.writeMargins(this.marginB, key);
      this.shared.uMix.value = 0;
      this.blend = { start: performance.now() };
      this.setShownKeys([...this.shownKeys, ...(this.currentState ? [this.currentState] : []), key]);
    }
    this.currentState = key;
    // Streamlines are baked in world space for this exact rotor pose, so the
    // rotor (magnets, back iron, probe pin) snaps in the same call. Tweening the
    // angle would leave the field lines misregistered for the tween duration.
    this.setTubes([key], [1]);
    this.setRotorAngle(state.summary.rotor_angle_deg ?? 0);
  }

  private setRotorAngle(deg: number): void {
    this.rotor.rotation.z = deg * DEG;
    this.rotor.updateMatrixWorld(true);
  }

  setCondition(condition: ConditionId): void {
    if (condition === this.condition) return;
    this.condition = condition;
    this.buildBackIron(condition);
  }

  setCutaway(open: boolean, animate: boolean): void {
    const target = open ? 1 : 0;
    if (!animate || this.opts.reducedMotion) {
      this.cut = { value: target, target, from: target, start: 0 };
      this.applyCut();
      return;
    }
    this.cut = { value: this.cut.value, from: this.cut.value, target, start: performance.now() };
  }

  isCutawayOpen(): boolean {
    return this.cut.target > 0.5;
  }

  private applyCut(): void {
    const v = this.cut.value;
    this.shared.uCutFade.value = v;
    for (const t of this.magnetTiles) {
      if (t.mesh === "magnet_cutaway") t.solid.visible = v > CUT_VISIBLE_EPS;
      if (t.ghost) t.ghost.visible = v > CUT_VISIBLE_EPS;
    }
    this.probeGroup.visible = this.probeTarget !== null && this.isSurfaceRendered(this.probeTarget);
  }

  /**
   * True when the probed point lies on geometry the shaders actually draw:
   * the cut plane only while the cutaway is open, and an exterior point in the
   * opened wedge of the centre pole only while it is closed.
   */
  isSurfaceRendered(target: ProbeTarget): boolean {
    if (!this.bundle) return false;
    const open = this.cut.value > CUT_VISIBLE_EPS;
    if (target.mesh === "magnet_cutaway") return open;
    if (!open) return true;
    const tile = this.magnetTiles.find((t) => t.mesh === target.mesh && t.tileIndex === target.tileIndex);
    if (!tile?.cut) return true;
    const theta = interpolate(this.bundle.meshes[target.mesh].theta_deg, target.tri, target.weights);
    return !(theta > 0 && theta < this.shared.uCutLimit.value);
  }

  setFieldLines(on: boolean): void {
    this.fieldLinesOn = on;
    this.fieldGroup.visible = on;
  }

  setGapPlane(on: boolean): void {
    this.gapPlane.visible = on;
  }

  private tubesFor(key: string): FieldLineSet {
    const cached = this.tubeCache.get(key);
    if (cached) return cached;
    const state = this.bundle!.states[key];
    const { tubes: g, arrows: stations } = buildStreamlineGeometry(state.streamlines, {
      radius: this.tubeRadius,
      radialSegments: TUBE_RADIAL_SEGMENTS,
    });
    const mk = (halo: boolean) =>
      new THREE.ShaderMaterial({
        vertexShader: TUBE_VERTEX,
        fragmentShader: TUBE_FRAGMENT,
        uniforms: {
          uTime: this.tubeTime,
          uOpacity: { value: 1 },
          uHalo: { value: halo ? 1 : 0 },
          uInflate: { value: halo ? this.tubeRadius * 0.9 : 0 },
          uPulse: { value: 1 },
        },
        transparent: true,
        depthWrite: !halo,
        blending: halo ? THREE.AdditiveBlending : THREE.NormalBlending,
      });
    const core = new THREE.Mesh(g, mk(false));
    const halo = new THREE.Mesh(g, mk(true));
    core.renderOrder = 2;
    halo.renderOrder = 7;
    core.raycast = () => undefined;
    halo.raycast = () => undefined;
    const set = { core, halo, arrows: this.buildArrows(stations) };
    this.tubeCache.set(key, set);
    return set;
  }

  /** Small precision cones along +B (static, so direction reads in stills and reduced motion). */
  private buildArrows(stations: ArrowStation[]): THREE.InstancedMesh {
    const { radius, length } = this.arrowSize;
    const geo = new THREE.ConeGeometry(radius, length, 16, 1);
    const mat = new THREE.MeshStandardMaterial({ metalness: 0.25, roughness: 0.42, transparent: true, opacity: 0.92 });
    const mesh = new THREE.InstancedMesh(geo, mat, Math.max(1, stations.length));
    mesh.count = stations.length;
    const up = new THREE.Vector3(0, 1, 0);
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const one = new THREE.Vector3(1, 1, 1);
    const c = new THREE.Color();
    stations.forEach((st, i) => {
      q.setFromUnitVectors(up, st.direction);
      m.compose(st.position, q, one);
      mesh.setMatrixAt(i, m);
      // A lighter tint of the filament color so the arrowhead reads against its own line.
      const [r, g, b] = bColor(st.b).map((x, k) => x + (CONE_TINT[k] - x) * 0.4);
      mesh.setColorAt(i, c.setRGB(r, g, b, THREE.SRGBColorSpace));
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.renderOrder = 2;
    mesh.raycast = () => undefined;
    return mesh;
  }

  private setTubes(keys: string[], weights: number[]): void {
    this.fieldGroup.clear();
    keys.forEach((k, i) => {
      const w = weights[i];
      if (w <= 0.001) return;
      const { core, halo, arrows } = this.tubesFor(k);
      (core.material as THREE.ShaderMaterial).uniforms.uOpacity.value = 0.76 * w;
      (halo.material as THREE.ShaderMaterial).uniforms.uOpacity.value = 0.12 * w;
      this.fieldGroup.add(core, halo, arrows);
    });
    this.fieldGroup.visible = this.fieldLinesOn;
  }

  /* -------------------------------------------------------------- */
  /* Probe                                                           */
  /* -------------------------------------------------------------- */

  presetTarget(preset: PresetProbe): ProbeTarget {
    const tiles = this.bundle!.manifest.geometry_meta.display_tiles;
    const center = Math.max(
      0,
      tiles.findIndex((t) => Math.abs(t.rotate_z_deg) < 1e-6 && !t.reflect_z),
    );
    const v = preset.vertex_index;
    return { mesh: preset.mesh, tileIndex: center, tri: [v, v, v], weights: [1, 0, 0] };
  }

  setProbe(target: ProbeTarget | null): void {
    this.probeTarget = target;
    if (!target || !this.bundle) {
      this.probeGroup.visible = false;
      return;
    }
    const mesh = this.bundle.meshes[target.mesh];
    const tile = this.bundle.manifest.geometry_meta.display_tiles[target.tileIndex];
    const p: Vec3 = [0, 0, 0];
    const n: Vec3 = [0, 0, 0];
    target.tri.forEach((vi, k) => {
      const w = target.weights[k];
      const a = vertexOf(mesh.positions, vi);
      const b = vertexOf(mesh.normals, vi);
      for (let j = 0; j < 3; j++) {
        p[j] += a[j] * w;
        n[j] += b[j] * w;
      }
    });
    const world = new THREE.Vector3(...p);
    world.applyAxisAngle(new THREE.Vector3(0, 0, 1), tile.rotate_z_deg * DEG);
    if (tile.reflect_z) world.z = -world.z;
    let normal = new THREE.Vector3(...tileNormal(n, tile));
    if (normal.lengthSq() < 1e-10) normal = new THREE.Vector3(0, 0, 1);
    normal.normalize();
    // Cutaway faces are double-sided: point the pin toward the open (+theta) side.
    if (target.mesh === "magnet_cutaway") {
      const tangent = new THREE.Vector3(-Math.sin(tile.rotate_z_deg * DEG), Math.cos(tile.rotate_z_deg * DEG), 0);
      if (normal.dot(tangent) < 0) normal.negate();
    }
    this.probeGroup.position.copy(world.addScaledVector(normal, 0.06));
    this.probeGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
    this.probeGroup.visible = this.isSurfaceRendered(target);
  }

  /** Screen position of the probe pin (client px), for automated click-to-probe QA. */
  projectProbe(): { x: number; y: number } | null {
    if (!this.probeGroup.visible) return null;
    const p = this.probeGroup.getWorldPosition(new THREE.Vector3()).project(this.camera);
    const rect = this.renderer.domElement.getBoundingClientRect();
    return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height };
  }

  /** Raycast the visible magnet surfaces and return a sector-local barycentric probe. */
  pick(clientX: number, clientY: number): ProbeTarget | null {
    if (!this.bundle) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.camera.updateMatrixWorld();
    this.rotor.updateMatrixWorld(true);
    this.raycaster.setFromCamera(ndc, this.camera);
    const candidates = this.magnetTiles.filter((t) => t.solid.visible).map((t) => t.solid);
    const hits = this.raycaster.intersectObjects(candidates, false);
    const tiles = this.bundle.manifest.geometry_meta.display_tiles;
    // Same predicate as MAGNET_FRAGMENT's discard, so a click never lands on a hidden face.
    const cutOpen = this.cut.value > CUT_VISIBLE_EPS;
    for (const hit of hits) {
      if (!hit.face) continue;
      const { tileIndex, mesh } = hit.object.userData as { tileIndex: number; mesh: MagnetMeshName };
      const tile = tiles[tileIndex];
      const inRotor = this.rotor.worldToLocal(hit.point.clone());
      const local = tileInverse([inRotor.x, inRotor.y, inRotor.z], tile, 0);
      const tri: [number, number, number] = [hit.face.a, hit.face.b, hit.face.c];
      const src = this.bundle.meshes[mesh];
      const w = clampBarycentric(
        barycentric(local, vertexOf(src.positions, tri[0]), vertexOf(src.positions, tri[1]), vertexOf(src.positions, tri[2])),
      );
      // The shader tests the interpolated vertex attribute aTheta, not atan2 of
      // the fragment, so the pick interpolates the same three theta_deg values.
      const theta = interpolate(src.theta_deg, tri, w);
      const tileState = this.magnetTiles.find((t) => t.solid === hit.object);
      if (cutOpen && tileState?.cut && theta > 0 && theta < this.shared.uCutLimit.value) continue;
      return { mesh, tileIndex, tri, weights: w };
    }
    return null;
  }

  /* -------------------------------------------------------------- */
  /* Camera                                                          */
  /* -------------------------------------------------------------- */

  /** Pull back on narrow (portrait) viewports so the hero region still fits horizontally. */
  private fitPose(pose: CameraPose): CameraPose {
    if (!this.framing) return pose;
    const vfov = this.camera.fov * DEG;
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * this.camera.aspect);
    const need = this.framing.radius / Math.sin(Math.min(vfov, hfov) / 2);
    return { ...pose, distance: Math.max(pose.distance, need) };
  }

  resetCamera(animate: boolean): void {
    if (!this.framing) return;
    const pos = poseToPosition(this.framing.target, this.fitPose(this.framing.pose));
    if (this.controls) {
      this.controls.minDistance = this.framing.minDistance;
      this.controls.maxDistance = this.framing.maxDistance;
    }
    if (!animate || this.opts.reducedMotion || !this.controls) {
      this.camera.position.copy(pos);
      this.controls?.target.copy(this.framing.target);
      this.camera.lookAt(this.framing.target);
      this.cameraAnim = null;
      this.controls?.update();
      return;
    }
    this.cameraAnim = {
      start: performance.now(),
      fromPos: this.camera.position.clone(),
      toPos: pos,
      fromT: this.controls.target.clone(),
      toT: this.framing.target.clone(),
    };
  }

  /**
   * Shift the projection (not the camera) so the hero sits in the free region:
   * +x moves content right of a left HUD, +y moves content up above a bottom dock.
   */
  setFrameShift(x: number, y = 0): void {
    if (x === this.frameShift.x && y === this.frameShift.y) return;
    this.frameShift = { x, y };
    this.resize();
  }

  private resize(): void {
    const w = this.opts.capture ? 1920 : Math.max(1, this.container.clientWidth);
    const h = this.opts.capture ? 1080 : Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    if (this.frameShift.x !== 0 || this.frameShift.y !== 0) {
      this.camera.setViewOffset(w, h, -this.frameShift.x, this.frameShift.y, w, h);
    } else {
      this.camera.clearViewOffset();
    }
    this.camera.updateProjectionMatrix();
    if (this.opts.capture) this.render();
  }

  /* -------------------------------------------------------------- */
  /* Loop                                                            */
  /* -------------------------------------------------------------- */

  private loop = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now();
    const dt = this.lastTick ? Math.min(0.1, (now - this.lastTick) / 1000) : 0;
    this.lastTick = now;
    if (!this.opts.reducedMotion) this.tubeTime.value += dt;
    if (this.blend) {
      const t = Math.min(1, (now - this.blend.start) / BLEND_MS);
      this.shared.uMix.value = easeInOut(t);
      if (t >= 1) {
        this.blend = null;
        if (this.currentState) this.setShownKeys([this.currentState]);
      }
    }
    if (this.cut.value !== this.cut.target) {
      const t = Math.min(1, (now - this.cut.start) / CUT_MS);
      this.cut.value = this.cut.from + (this.cut.target - this.cut.from) * easeInOut(t);
      if (t >= 1) this.cut.value = this.cut.target;
      this.applyCut();
    }
    if (this.cameraAnim && this.controls) {
      const t = Math.min(1, (now - this.cameraAnim.start) / 700);
      const e = easeInOut(t);
      this.camera.position.lerpVectors(this.cameraAnim.fromPos, this.cameraAnim.toPos, e);
      this.controls.target.lerpVectors(this.cameraAnim.fromT, this.cameraAnim.toT, e);
      if (t >= 1) this.cameraAnim = null;
    }
    this.controls?.update();
    this.render();
  };

  private render(): void {
    if (!this.bundle) {
      this.renderer.render(this.scene, this.camera);
      return;
    }
    // Keep the probe pin a constant on-screen size, reticle facing the viewer.
    if (this.probeGroup.visible) {
      const d = this.camera.position.distanceTo(this.probeGroup.getWorldPosition(new THREE.Vector3()));
      this.probeGroup.scale.setScalar(Math.max(0.45, d / 95));
      const parentQ = this.probeGroup.getWorldQuaternion(new THREE.Quaternion()).invert();
      this.probeFace.quaternion.copy(parentQ.multiply(this.camera.quaternion));
    }
    this.renderer.render(this.scene, this.camera);
    for (const fn of this.renderListeners) fn();
  }

  /** Orbit pivot (mm, world): the scale bar is measured here. */
  lookTarget(): THREE.Vector3 {
    return (this.controls?.target ?? this.framing?.target ?? new THREE.Vector3()).clone();
  }

  /** CSS-pixel size of the drawing surface. */
  viewportSize(): { width: number; height: number } {
    if (this.opts.capture) return { width: 1920, height: 1080 };
    return { width: Math.max(1, this.container.clientWidth), height: Math.max(1, this.container.clientHeight) };
  }

  /* -------------------------------------------------------------- */
  /* Deterministic capture                                           */
  /* -------------------------------------------------------------- */

  applyCaptureFrame(spec: CaptureFrameSpec): void {
    if (!this.bundle || !this.marginA || !this.marginB || !this.framing) return;
    // Exact state on every frame: mesh, streamlines, rotor and pin agree with the HUD.
    this.writeMargins(this.marginA, spec.state);
    this.writeMargins(this.marginB, spec.state);
    this.shared.uMix.value = 1;
    this.blend = null;
    this.setShownKeys([spec.state]);
    this.currentState = spec.state;
    this.setTubes([spec.state], [1]);
    this.setRotorAngle(this.bundle.states[spec.state].summary.rotor_angle_deg ?? 0);
    this.cut = { value: spec.cutFade, target: spec.cutFade, from: spec.cutFade, start: 0 };
    this.applyCut();
    this.tubeTime.value = spec.timeS;
    this.camera.position.copy(poseToPosition(this.framing.target, spec.pose));
    this.camera.lookAt(this.framing.target);
    this.camera.updateMatrixWorld();
    this.setProbe(spec.probe);
    this.render();
  }

  homePose(): CameraPose {
    return this.fitPose({ ...(this.framing?.pose ?? { azimuthDeg: 38, elevationDeg: 25, distance: 94 }) });
  }

  /* -------------------------------------------------------------- */
  /* Teardown                                                        */
  /* -------------------------------------------------------------- */

  private clearBundle(): void {
    for (const t of this.magnetTiles) {
      t.solid.geometry.dispose();
      (t.solid.material as THREE.Material).dispose();
      if (t.ghost) (t.ghost.material as THREE.Material).dispose();
      this.rotor.remove(t.solid);
      if (t.ghost) this.rotor.remove(t.ghost);
    }
    this.magnetTiles = [];
    disposeGroup(this.backIron);
    disposeGroup(this.stator);
    disposeGroup(this.gapPlane);
    for (const { core, halo, arrows } of this.tubeCache.values()) {
      core.geometry.dispose();
      (core.material as THREE.Material).dispose();
      (halo.material as THREE.Material).dispose();
      arrows.geometry.dispose();
      (arrows.material as THREE.Material).dispose();
      arrows.dispose();
    }
    this.tubeCache.clear();
    this.displayMargins.clear();
    this.displayMin.clear();
    this.shownKeys = [];
    this.adjacency = null;
    this.fieldGroup.clear();
    this.currentState = null;
    this.blend = null;
    this.cut = { value: 0, target: 0, from: 0, start: 0 };
    this.shared.uCutFade.value = 0;
    this.rotor.rotation.z = 0;
    this.probeTarget = null;
    this.bundle = null;
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver?.disconnect();
    this.clearBundle();
    this.controls?.dispose();
    this.envTexture?.dispose();
    this.pmrem.dispose();
    this.renderListeners.clear();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

interface FieldLineSet {
  core: THREE.Mesh;
  halo: THREE.Mesh;
  arrows: THREE.InstancedMesh;
}

interface ShellLook {
  color: number;
  opacity: number;
  edgeOpacity: number;
  edgeColor?: number;
  metalness: number;
  roughness: number;
  clearcoat?: number;
  /** Scales the studio environment reflection, so a translucent shell never glares over the magnets. */
  envIntensity?: number;
}

/**
 * Rotor back iron (AISI 1018 / M19 steel): dark brushed gunmetal, cool machined edges.
 * Roughness 0.7, not a polished 0.36: at 0.36 the key light's specular lobe on this
 * translucent plate washes the magnet colormap beneath it at mid-orbit angles.
 */
export const BACK_IRON_LOOK: ShellLook = {
  color: 0x4a5666,
  metalness: 0.78,
  roughness: 0.7,
  opacity: 0.36,
  edgeColor: 0x8ea4be,
  edgeOpacity: 0.3,
  clearcoat: 0.15,
  envIntensity: 0.45,
};

/** Stator hardware (coreless PCB disc, or slotted teeth with copper coils): muted bronze-copper. */
export const STATOR_LOOK: ShellLook = {
  color: 0x7d624f,
  metalness: 0.38,
  roughness: 0.52,
  opacity: 0.25,
  edgeColor: 0xbe8e68,
  edgeOpacity: 0.32,
  envIntensity: 0.6,
};

const CONE_TINT = [0xe6 / 255, 0xec / 255, 0xf2 / 255];

/** Air-gap midplane: a barely-there cool sheet, no edges. */
const GAP_LOOK: ShellLook = { color: 0x8fa9c6, opacity: 0.045, edgeOpacity: 0, metalness: 0, roughness: 1 };

function disposeGroup(group: THREE.Group): void {
  const mats = new Set<THREE.Material>();
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.geometry) m.geometry.dispose();
    if (m.material) (Array.isArray(m.material) ? m.material : [m.material]).forEach((x) => mats.add(x));
  });
  mats.forEach((m) => m.dispose());
  group.clear();
}
