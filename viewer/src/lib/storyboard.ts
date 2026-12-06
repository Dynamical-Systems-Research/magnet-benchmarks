/**
 * Deterministic 10 s / 600-frame social loop over REAL solved thin_arc_axial
 * states. Every frame is a pure function of its index, so captures replay
 * byte-identically and the camera ends exactly where it starts.
 *
 * State changes SNAP on segment boundaries (no margin crossfade): the 3D mesh,
 * streamlines, probe pin and HUD always show one exact solved state, so no
 * frame ever pairs one grade's badge with another grade's field.
 */
import { fmtTempC } from "./format";
import type { CameraPose } from "./sceneBuilder";
import { stateKey, type GradeId, type Manifest, type PresetProbeId } from "./types";

export const FPS = 60;
export const TOTAL_FRAMES = 600;

export type ActId = 1 | 2 | 3 | 4;

export interface Segment {
  start: number;
  end: number; // inclusive
  grade: GradeId;
  frame: number; // manifest keyframe index
  state: string;
  act: ActId;
}

function seg(start: number, end: number, grade: GradeId, frame: number, act: ActId): Segment {
  return { start, end, grade, frame, state: stateKey(grade, "finished", frame), act };
}

export const SEGMENTS: Segment[] = [
  seg(0, 149, "n52_catalog", 0, 1),
  seg(150, 194, "n52_catalog", 1, 2),
  seg(195, 254, "n52_catalog", 2, 2),
  seg(255, 329, "n52_catalog", 4, 2),
  seg(330, 410, "n49m_hree_free", 2, 3),
  seg(411, 491, "n49m_hree_free", 4, 3),
  seg(492, 599, "n49m_hree_free", 7, 4),
];

export interface ActSpan {
  act: ActId;
  start: number;
  end: number;
  kicker: string;
}

export const ACT_SPANS: ActSpan[] = [
  { act: 1, start: 0, end: 149, kicker: "Act 1" },
  { act: 2, start: 150, end: 329, kicker: "Act 2" },
  { act: 3, start: 330, end: 491, kicker: "Act 3" },
  { act: 4, start: 492, end: 599, kicker: "Act 4" },
];

export interface Act extends ActSpan {
  title: string;
}

type StoryManifest = Pick<Manifest, "frames" | "states">;

const segmentsOf = (act: ActId) => SEGMENTS.filter((s) => s.act === act);
const tempOf = (m: StoryManifest, frame: number) => m.frames[frame]?.target_C;
const minMargin = (m: StoryManifest, s: Segment) => m.states[s.state]?.summary.min_margin_kAm;

/**
 * Act captions with every temperature and every knee claim read from the
 * manifest: the knee-violation temperature is the first Act 2 keyframe whose
 * solved volume minimum margin is below zero.
 */
export function buildActs(m: StoryManifest): Act[] {
  const [a1] = segmentsOf(1);
  const act2 = segmentsOf(2);
  const act3 = segmentsOf(3);
  const [a4] = segmentsOf(4);
  const firstBad = act2.find((s) => (minMargin(m, s) ?? NaN) < 0);
  const act2Title = firstBad
    ? `Warm cruise to peak pulse. Knee violated at ${fmtTempC(tempOf(m, firstBad.frame))}`
    : "Warm cruise to peak pulse. Knee holds";
  const hot = Math.max(...act3.map((s) => tempOf(m, s.frame) ?? NaN));
  const holds = act3.every((s) => (minMargin(m, s) ?? NaN) > 0);
  const titles: Record<ActId, string> = {
    1: `Cold baseline. Catalog N52, finished part, ${fmtTempC(tempOf(m, a1.frame))}`,
    2: act2Title,
    3: holds
      ? `Drop-in swap. HRE-free N49M holds at ${fmtTempC(hot)}`
      : `Drop-in swap. N49M also crosses the knee at ${fmtTempC(hot)}`,
    4: `Cold return to ${fmtTempC(tempOf(m, a4.frame))}. What stays lost`,
  };
  return ACT_SPANS.map((a) => ({ ...a, title: titles[a.act] }));
}

/** "20 °C to 105 °C peak and back", from the cold baseline and hottest keyframe. */
export function excursionPhrase(m: Pick<Manifest, "frames">): string {
  const cold = m.frames[0]?.target_C;
  const hot = Math.max(...m.frames.map((f) => f.target_C));
  return `${fmtTempC(cold)} to ${fmtTempC(hot)} peak and back`;
}

/** Cutaway opens during the 105 C hold and closes for a seamless loop. */
const CUT_OPEN = [195, 235] as const;
const CUT_CLOSE = [520, 568] as const;

export function smooth(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
}

export interface StoryFrame {
  frame: number;
  segment: Segment;
  state: string;
  cutFade: number;
  timeS: number;
  act: ActSpan;
  probePreset: PresetProbeId;
  progress: number;
  showSummary: number; // 0..1 opacity for the Act 4 comparison card
}

export function clampFrame(i: number): number {
  if (!Number.isFinite(i)) return 0;
  return Math.min(TOTAL_FRAMES - 1, Math.max(0, Math.round(i)));
}

export function storyFrame(index: number): StoryFrame {
  const f = clampFrame(index);
  const segment = SEGMENTS.find((s) => f >= s.start && f <= s.end)!;
  const cutFade =
    f < CUT_OPEN[0]
      ? 0
      : f <= CUT_OPEN[1]
        ? smooth((f - CUT_OPEN[0]) / (CUT_OPEN[1] - CUT_OPEN[0]))
        : f < CUT_CLOSE[0]
          ? 1
          : 1 - smooth((f - CUT_CLOSE[0]) / (CUT_CLOSE[1] - CUT_CLOSE[0]));
  const act = ACT_SPANS.find((a) => f >= a.start && f <= a.end)!;
  return {
    frame: f,
    segment,
    state: segment.state,
    cutFade,
    timeS: f / FPS,
    act,
    // Exterior probe while closed; the least-margin point once the core is visible.
    probePreset: cutFade > 0.6 ? "worst_corner" : "ground_skin",
    progress: (f + 1) / TOTAL_FRAMES,
    showSummary: smooth((f - 500) / 18),
  };
}

/** Periodic hero orbit: position and velocity match at frame 0 and frame 600. */
export function capturePose(index: number, home: CameraPose): CameraPose {
  const u = (clampFrame(index) / TOTAL_FRAMES) * Math.PI * 2;
  return {
    azimuthDeg: home.azimuthDeg + 15 * Math.sin(u),
    elevationDeg: home.elevationDeg + 3.5 * Math.sin(2 * u),
    distance: home.distance * (1 - 0.15 * (0.5 - 0.5 * Math.cos(u))),
  };
}
