/**
 * Self-contained motor-magnet viewer. Port into a Next.js page as a client
 * component: <MotorMagnetViewer bundleBaseUrl="/bundles" defaultBenchmark="thin_arc_axial" />
 * plus the stylesheet import. No globals beyond the optional capture hooks.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { isBundleAvailable, loadBundle } from "../lib/bundleLoader";
import { readProbe, readSnapshotProbe, type ProbeReading } from "../lib/probeMath";
import { MagnetScene, type ProbeTarget } from "../lib/sceneBuilder";
import { capturePose, storyFrame, TOTAL_FRAMES } from "../lib/storyboard";
import {
  stateKey,
  type BenchmarkId,
  type ConditionId,
  type DecodedBundle,
  type DecodedState,
  type GradeId,
  type MagnetMeshName,
  type PresetProbe,
  type PresetProbeId,
} from "../lib/types";
import { peakFrameIndex } from "../lib/format";
import { CaptureOverlay } from "./CaptureOverlay";
import { ColorBar, NARROW_QUERY } from "./ColorBar";
import { ControlDock, type Availability } from "./ControlDock";
import { MethodsDrawer } from "./MethodsDrawer";
import { ProbeHud } from "./ProbeHud";
import { ViewportInstruments } from "./ViewportInstruments";

export interface MotorMagnetViewerProps {
  bundleBaseUrl: string;
  defaultBenchmark?: BenchmarkId;
  /** Deterministic broadcast mode driven by window.__setViewerFrame. */
  capture?: boolean;
  className?: string;
}

declare global {
  interface Window {
    __viewerReady?: Promise<boolean>;
    __viewerReadyFlag?: boolean;
    /** Set (and __viewerReady rejected) when capture mode cannot load or render. */
    __viewerError?: string;
    __setViewerFrame?: (frameIdx: number) => number;
    __viewerSetState?: (opts: Partial<ViewerUrlState>) => void;
    __viewerDebug?: {
      projectProbe: () => { x: number; y: number } | null;
      pick: (x: number, y: number) => ProbeTarget | null;
      /** Current probe reading (fields + obliquity) and the rotor angle of the shown state. */
      reading: () => (Record<string, number> & { rotor_angle_deg: number }) | null;
    };
  }
}

export interface ViewerUrlState {
  benchmark: BenchmarkId;
  grade: GradeId;
  condition: ConditionId;
  frame: number;
  cutaway: boolean;
  preset: PresetProbeId | null;
}

interface ActiveProbe {
  target: ProbeTarget;
  preset: PresetProbeId | null;
}

const PRESET_NAME: Record<PresetProbeId, string> = {
  worst_corner: "Worst corner",
  ground_skin: "Ground skin",
  magnet_core: "Magnet core",
};

const ALL: BenchmarkId[] = ["thin_arc_axial", "gl80_outrunner"];
const POLL_MS = 20000;

/** Capture readiness handles live at module scope so a re-render can never orphan them. */
let readyHandles: { resolve: (v: boolean) => void; reject: (e: Error) => void } | null = null;

function failCapture(message: string): void {
  if (typeof window === "undefined") return;
  window.__viewerError = message;
  window.__viewerReadyFlag = false;
  readyHandles?.reject(new Error(message));
  readyHandles = null;
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

function stateMaxMargin(state: DecodedState): number {
  let max = -Infinity;
  for (const arr of Object.values(state.fields)) for (let i = 0; i < arr.margin_kAm.length; i++) max = Math.max(max, arr.margin_kAm[i]);
  return max;
}

function probeName(p: ActiveProbe | null, state: DecodedState | null): string | null {
  if (!p) return null;
  if (p.preset) {
    const preset = state?.presets.find((x) => x.id === p.preset);
    return `${PRESET_NAME[p.preset]}${preset?.mesh === "magnet_cutaway" ? ", cut plane" : ", exterior"}`;
  }
  return `Clicked point, ${p.target.mesh === "magnet_cutaway" ? "cut plane" : "exterior"}`;
}

export function MotorMagnetViewer({ bundleBaseUrl, defaultBenchmark = "thin_arc_axial", capture = false, className }: MotorMagnetViewerProps) {
  const reducedMotion = usePrefersReducedMotion();
  const stageRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<MagnetScene | null>(null);
  const [engine, setEngine] = useState<MagnetScene | null>(null);

  const [availability, setAvailability] = useState<Record<BenchmarkId, Availability>>({
    thin_arc_axial: "checking",
    gl80_outrunner: "checking",
  });
  const [benchmark, setBenchmark] = useState<BenchmarkId>(defaultBenchmark);
  const [bundle, setBundle] = useState<DecodedBundle | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [grade, setGrade] = useState<GradeId>("n52_catalog");
  const [condition, setCondition] = useState<ConditionId>("finished");
  const [frame, setFrame] = useState(2);
  const [playing, setPlaying] = useState(false);
  const [cutaway, setCutaway] = useState(false);
  const [fieldLines, setFieldLines] = useState(true);
  const [gapPlane, setGapPlane] = useState(true);
  const [probe, setProbe] = useState<ActiveProbe | null>(null);
  const [hudCollapsed, setHudCollapsed] = useState(
    () => typeof window !== "undefined" && !!window.matchMedia?.(NARROW_QUERY).matches,
  );
  const [methodsOpen, setMethodsOpen] = useState(false);
  const [captureFrame, setCaptureFrame] = useState(0);

  /* ---------------- engine lifecycle ---------------- */
  useEffect(() => {
    if (!stageRef.current) return;
    const created = new MagnetScene(stageRef.current, { capture, reducedMotion });
    engineRef.current = created;
    setEngine(created);
    return () => {
      created.dispose();
      engineRef.current = null;
      setEngine(null);
    };
    // The engine is rebuilt only if the capture/motion mode flips.
  }, [capture, reducedMotion]);

  /* ---------------- availability + polling ---------------- */
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const check = async () => {
      const results = await Promise.all(ALL.map((id) => isBundleAvailable(bundleBaseUrl, id)));
      if (cancelled) return;
      const next = Object.fromEntries(ALL.map((id, i) => [id, results[i] ? "available" : "generating"])) as Record<
        BenchmarkId,
        Availability
      >;
      setAvailability(next);
      if (!capture && Object.values(next).some((v) => v !== "available")) {
        timer = window.setTimeout(check, POLL_MS);
      }
    };
    void check();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [bundleBaseUrl, capture]);

  // Capture always uses the public thin-arc bundle; otherwise fall back if the requested one is not on disk.
  const effectiveBenchmark: BenchmarkId = capture
    ? "thin_arc_axial"
    : availability[benchmark] === "generating"
      ? "thin_arc_axial"
      : benchmark;

  const effectiveAvailability = availability[effectiveBenchmark];

  /* ---------------- bundle load ---------------- */
  useEffect(() => {
    if (!capture && effectiveAvailability !== "available") return;
    let cancelled = false;
    setError(null);
    loadBundle(bundleBaseUrl, effectiveBenchmark)
      .then((b) => {
        if (cancelled) return;
        setBundle(b);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        const msg = e instanceof Error ? e.message : String(e);
        setError(msg);
        if (capture) failCapture(`bundle load failed: ${msg}`);
      });
    return () => {
      cancelled = true;
    };
  }, [bundleBaseUrl, effectiveBenchmark, capture, effectiveAvailability]);

  const key = bundle ? stateKey(grade, condition, Math.min(frame, bundle.manifest.frames.length - 1)) : null;
  const state = bundle && key ? bundle.states[key] ?? null : null;

  /* ---------------- build scene when the bundle arrives ---------------- */
  useEffect(() => {
    if (!engine || !bundle) return;
    engine.load(bundle, capture ? "finished" : condition);
    const startFrame = bundle.manifest.topology === "radial_flux" ? peakFrameIndex(bundle.manifest.frames, "radial_flux") : 2;
    if (!capture) {
      setFrame(startFrame);
      const k = stateKey(grade, condition, startFrame);
      engine.showState(k, false);
      const preset = bundle.states[k].presets.find((p) => p.id === "ground_skin") ?? bundle.states[k].presets[0];
      const target = engine.presetTarget(preset);
      setProbe({ target, preset: preset.id });
      setCutaway(false);
      engine.setCutaway(false, false);
    }
    // Only rebuild on a new bundle; grade/condition changes are handled below.
  }, [bundle, engine, capture]);

  /* ---------------- interactive state sync ---------------- */
  useEffect(() => {
    if (capture || !engine || !bundle || !key || !bundle.states[key]) return;
    engine.showState(key, true);
  }, [key, bundle, engine, capture]);

  useEffect(() => {
    if (capture) return;
    engine?.setCondition(condition);
  }, [condition, capture, bundle, engine]);

  useEffect(() => {
    if (capture) return;
    engine?.setCutaway(cutaway, true);
  }, [cutaway, capture, engine]);

  useEffect(() => {
    engine?.setFieldLines(fieldLines);
  }, [fieldLines, bundle, engine]);

  useEffect(() => {
    engine?.setGapPlane(gapPlane);
  }, [gapPlane, bundle, engine]);

  // Presets follow the state: the least-margin vertex moves as the excursion evolves.
  const resolvedProbe = useMemo<ActiveProbe | null>(() => {
    if (!probe || !state || !engine || !bundle) return probe;
    if (!probe.preset) return probe;
    const p = state.presets.find((x) => x.id === probe.preset);
    return p ? { target: engine.presetTarget(p), preset: p.id } : probe;
  }, [probe, state, bundle, engine]);

  useEffect(() => {
    if (capture) return;
    engine?.setProbe(resolvedProbe?.target ?? null);
  }, [resolvedProbe, capture, engine]);

  // A preset that moves onto the cut plane after a frame or grade change opens
  // the cutaway, so its pin always sits on rendered geometry. Clicked points
  // (preset null) and a manual close afterwards are left alone.
  const lastPresetMesh = useRef<{ id: PresetProbeId; mesh: MagnetMeshName } | null>(null);
  useEffect(() => {
    if (capture) return;
    const p = resolvedProbe;
    if (!p?.preset) {
      lastPresetMesh.current = null;
      return;
    }
    const prev = lastPresetMesh.current;
    lastPresetMesh.current = { id: p.preset, mesh: p.target.mesh };
    if (prev?.id === p.preset && prev.mesh !== "magnet_cutaway" && p.target.mesh === "magnet_cutaway") setCutaway(true);
  }, [resolvedProbe, capture]);

  /* ---------------- play loop ---------------- */
  useEffect(() => {
    if (!playing || !bundle || capture) return;
    const n = bundle.manifest.frames.length;
    const id = window.setInterval(() => setFrame((f) => (f + 1) % n), reducedMotion ? 2200 : 1300);
    return () => window.clearInterval(id);
  }, [playing, bundle, capture, reducedMotion]);

  /* ---------------- layout: measured dock/HUD so the hero never sits under chrome ---------------- */
  const rootRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!engine) return;
    if (capture) {
      engine.setFrameShift(150, 0);
      return;
    }
    const root = rootRef.current;
    if (!root) return;
    const update = () => {
      const w = root.clientWidth;
      const h = root.clientHeight;
      const dock = root.querySelector<HTMLElement>(".mmv-dock");
      const hud = root.querySelector<HTMLElement>(".mmv-hud");
      const bar = root.querySelector<HTMLElement>(".mmv-colorbar.is-horizontal");
      const dockH = dock ? dock.offsetHeight + 14 : 0;
      // On phones the legend is a strip above the dock: keep the hero above it too.
      const barH = bar ? bar.offsetHeight + 8 : 0;
      root.style.setProperty("--mmv-dock-h", `${dockH}px`);
      root.style.setProperty("--mmv-legend-h", `${barH}px`);
      if (w >= 1024) {
        // Centre the hero in the free band right of the HUD and above the dock.
        engine.setFrameShift(Math.round(Math.min(200, w * 0.12)), Math.round(dockH / 2 - 8));
      } else {
        const top = hud ? hud.offsetTop + hud.offsetHeight : 0;
        const free = (top + (h - dockH - barH)) / 2;
        engine.setFrameShift(0, Math.round(h / 2 - free));
      }
    };
    update();
    const ro = new ResizeObserver(update);
    const observe = () => {
      ro.observe(root);
      root.querySelectorAll(".mmv-dock, .mmv-hud, .mmv-colorbar").forEach((el) => ro.observe(el));
    };
    observe();
    // Crossing the shared breakpoint swaps the legend element (vertical <-> strip):
    // re-measure once React has committed it, so the instruments never overlap it.
    const mq = window.matchMedia?.(NARROW_QUERY);
    let raf = 0;
    const onBreakpoint = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        observe();
        update();
      });
    };
    mq?.addEventListener("change", onBreakpoint);
    return () => {
      cancelAnimationFrame(raf);
      mq?.removeEventListener("change", onBreakpoint);
      ro.disconnect();
    };
  }, [capture, engine, bundle, hudCollapsed, state !== null]);

  /* ---------------- probe reading ---------------- */
  const reading = useMemo(() => {
    if (!bundle || !state || !resolvedProbe) return null;
    const mesh = bundle.meshes[resolvedProbe.target.mesh];
    return readProbe(
      { positions: mesh.positions, dist_to_surface_um: mesh.dist_to_surface_um, fields: state.fields[resolvedProbe.target.mesh] },
      resolvedProbe.target.tri,
      resolvedProbe.target.weights,
    );
  }, [bundle, state, resolvedProbe]);
  const readingRef = useRef<{ reading: ProbeReading | null; rotor: number }>({ reading: null, rotor: 0 });
  readingRef.current = { reading, rotor: state?.summary.rotor_angle_deg ?? 0 };

  const onPreset = useCallback(
    (p: PresetProbe) => {
      if (!engine) return;
      if (p.mesh === "magnet_cutaway") setCutaway(true);
      setProbe({ target: engine.presetTarget(p), preset: p.id });
    },
    [engine],
  );

  /* ---------------- click to probe (ignore drags) ---------------- */
  const down = useRef<{ x: number; y: number; t: number } | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    down.current = { x: e.clientX, y: e.clientY, t: performance.now() };
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = down.current;
    down.current = null;
    if (!d || capture) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5 || performance.now() - d.t > 450) return;
    const hit = engineRef.current?.pick(e.clientX, e.clientY);
    if (hit) setProbe({ target: hit, preset: null });
  };

  /* ---------------- QA hook to drive interactive state deterministically ---------------- */
  useEffect(() => {
    if (capture) return;
    window.__viewerSetState = (o) => {
      flushSync(() => {
        if (o.benchmark) setBenchmark(o.benchmark);
        if (o.grade) setGrade(o.grade);
        if (o.condition) setCondition(o.condition);
        if (o.frame !== undefined) setFrame(o.frame);
        if (o.cutaway !== undefined) setCutaway(o.cutaway);
      });
      if (o.preset && bundle && engine) {
        const k = stateKey(o.grade ?? grade, o.condition ?? condition, o.frame ?? frame);
        const p = bundle.states[k]?.presets.find((x) => x.id === o.preset);
        if (p) flushSync(() => onPreset(p));
      }
    };
    window.__viewerDebug = {
      projectProbe: () => engine?.projectProbe() ?? null,
      pick: (x, y) => engine?.pick(x, y) ?? null,
      reading: () => {
        const { reading: r, rotor } = readingRef.current;
        return r ? { ...r.fields, obliquity_deg: r.obliquity_deg, rotor_angle_deg: rotor } : null;
      },
    };
    return () => {
      delete window.__viewerSetState;
      delete window.__viewerDebug;
    };
  }, [capture, bundle, engine, grade, condition, frame, onPreset]);

  /* ---------------- deterministic capture hooks ---------------- */
  if (capture && typeof window !== "undefined" && !window.__viewerReady) {
    window.__viewerReadyFlag = false;
    window.__viewerReady = new Promise<boolean>((resolve, reject) => {
      readyHandles = { resolve, reject };
    });
    // Mark handled here; capture_media.py awaits the promise and reports the rejection itself.
    window.__viewerReady.catch(() => undefined);
  }

  useEffect(() => {
    if (!capture || !bundle || !engine) return;
    const home = engine.homePose();
    const setViewerFrame = (i: number) => {
      const story = storyFrame(i);
      const state = bundle.states[story.state];
      if (!state) throw new Error(`capture state ${story.state} is not in the bundle`);
      const preset = state.presets.find((p) => p.id === story.probePreset);
      if (!preset) throw new Error(`capture state ${story.state} has no ${story.probePreset} preset`);
      flushSync(() => setCaptureFrame(story.frame));
      engine.applyCaptureFrame({
        state: story.state,
        cutFade: story.cutFade,
        pose: capturePose(story.frame, home),
        timeS: story.timeS,
        probe: engine.presetTarget(preset),
      });
      return story.frame;
    };
    window.__setViewerFrame = setViewerFrame;
    try {
      setViewerFrame(0);
    } catch (e) {
      failCapture(`first capture frame failed: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    void document.fonts.ready.then(
      () => {
        try {
          setViewerFrame(0);
          window.__viewerReadyFlag = true;
          readyHandles?.resolve(true);
          readyHandles = null;
        } catch (e) {
          failCapture(`capture frame failed after fonts loaded: ${e instanceof Error ? e.message : String(e)}`);
        }
      },
      (e: unknown) => failCapture(`fonts failed to load: ${String(e)}`),
    );
    return () => {
      delete window.__setViewerFrame;
    };
  }, [capture, bundle, engine]);

  /* ---------------- render ---------------- */
  const story = capture ? storyFrame(captureFrame) : null;
  const captureState = bundle && story ? bundle.states[story.state] ?? null : null;
  const capturePresetObj = captureState && story ? captureState.presets.find((p) => p.id === story.probePreset) ?? null : null;
  // Capture probes print the manifest preset snapshot verbatim (the producer's numbers).
  const captureReading = useMemo(() => {
    if (!bundle || !capturePresetObj) return null;
    return readSnapshotProbe(bundle.meshes[capturePresetObj.mesh], capturePresetObj.vertex_index, capturePresetObj.snapshot);
  }, [bundle, capturePresetObj]);
  const maxMargin = useMemo(() => (state ? stateMaxMargin(state) : 0), [state]);
  const captureMax = useMemo(() => (captureState ? stateMaxMargin(captureState) : 0), [captureState]);

  return (
    <div
      ref={rootRef}
      className={`mmv-root${capture ? " is-capture" : ""}${hudCollapsed ? "" : " is-hud-open"}${className ? ` ${className}` : ""}`}
      data-ready={bundle ? "1" : "0"}
    >
      <div className="mmv-vignette" aria-hidden="true" />
      <div className="mmv-stage" ref={stageRef} onPointerDown={onPointerDown} onPointerUp={onPointerUp} />

      {!bundle && !error && (
        <div className="mmv-loading" role="status">
          <span className="mmv-spinner" aria-hidden="true" />
          Loading 3D FEM bundle
        </div>
      )}
      {error && (
        <div className="mmv-loading is-error" role="alert">
          Could not load bundle. {error}
        </div>
      )}

      {engine && bundle && <ViewportInstruments engine={engine} manifest={bundle.manifest} />}

      {capture && bundle && story && (
        <CaptureOverlay
          bundle={bundle}
          story={story}
          reading={captureReading}
          probeLabel={capturePresetObj ? `${PRESET_NAME[capturePresetObj.id]}` : ""}
          surfaceMax={captureMax}
        />
      )}

      {!capture && bundle && state && (
        <>
          <ProbeHud
            manifest={bundle.manifest}
            state={state}
            condition={condition}
            reading={reading}
            probeLabel={probeName(resolvedProbe, state)}
            activePreset={resolvedProbe?.preset ?? null}
            onPreset={onPreset}
            collapsed={hudCollapsed}
            onToggleCollapsed={() => setHudCollapsed((c) => !c)}
          />
          <ColorBar volumeMin={state.summary.min_margin_kAm} surfaceMax={maxMargin} />
          <ControlDock
            manifest={bundle.manifest}
            benchmark={effectiveBenchmark}
            availability={availability}
            onBenchmark={(b) => {
              setPlaying(false);
              setBenchmark(b);
            }}
            grade={grade}
            onGrade={setGrade}
            condition={condition}
            onCondition={setCondition}
            frame={Math.min(frame, bundle.manifest.frames.length - 1)}
            onFrame={(i) => {
              setPlaying(false);
              setFrame(i);
            }}
            playing={playing}
            onPlay={() => setPlaying((p) => !p)}
            cutaway={cutaway}
            onCutaway={() => setCutaway((c) => !c)}
            fieldLines={fieldLines}
            onFieldLines={() => setFieldLines((f) => !f)}
            gapPlane={gapPlane}
            onGapPlane={() => setGapPlane((g) => !g)}
            onResetView={() => engineRef.current?.resetCamera(true)}
            onMethods={() => setMethodsOpen(true)}
          />
          {methodsOpen && <MethodsDrawer bundle={bundle} onClose={() => setMethodsOpen(false)} />}
        </>
      )}
    </div>
  );
}

export { TOTAL_FRAMES };
export default MotorMagnetViewer;
