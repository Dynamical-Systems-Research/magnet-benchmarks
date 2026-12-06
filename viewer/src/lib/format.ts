/** Display formatting. Typographic minus (U+2212) keeps signed columns aligned. */
import type { FrameInfo, Topology } from "./types";

export const MINUS = "−";

export function fmt(x: number | undefined | null, digits = 1): string {
  if (x === undefined || x === null || !Number.isFinite(x)) return "n/a";
  const s = Math.abs(x).toFixed(digits);
  return x < 0 && Number(s) !== 0 ? `${MINUS}${s}` : s;
}

export function fmtSigned(x: number | undefined | null, digits = 1): string {
  if (x === undefined || x === null || !Number.isFinite(x)) return "n/a";
  const s = Math.abs(x).toFixed(digits);
  if (Number(s) === 0) return s;
  return `${x < 0 ? MINUS : "+"}${s}`;
}

/** Adaptive precision for percentages: 34.7 but 0.24. */
export function fmtPctAdaptive(x: number, signed = true): string {
  if (!Number.isFinite(x)) return "n/a";
  const d = Math.abs(x) >= 10 ? 1 : 2;
  return `${signed ? fmtSigned(x, d) : fmt(x, d)}%`;
}

/** Compact keyframe chip labels derived from the manifest frames. */
export function frameChipLabel(frames: FrameInfo[], i: number, topology: Topology): string {
  const f = frames[i];
  if (topology === "radial_flux") return `${f.time_ms.toFixed(2)} ms`;
  const ext = f.external_field_kAm ?? 0;
  const maxExt = Math.max(...frames.map((x) => x.external_field_kAm ?? 0));
  if (ext > 0 && ext === maxExt) return "Peak";
  if (ext > 0) return `+${ext.toFixed(0)} kA/m`;
  if (/recoil/i.test(f.label) && f.target_C >= Math.max(...frames.map((x) => x.target_C))) return "Recoil";
  if (/return/i.test(f.label)) return "Return";
  return `${f.target_C.toFixed(0)} C`;
}

/** Index of the peak fault keyframe (largest phase current, else largest applied field). */
export function peakFrameIndex(frames: FrameInfo[], topology: Topology): number {
  const score = (f: FrameInfo) =>
    topology === "radial_flux" ? f.phase_peak_current_A ?? 0 : f.external_field_kAm ?? 0;
  let best = 0;
  frames.forEach((f, i) => {
    if (score(f) > score(frames[best])) best = i;
  });
  return best;
}

/** Degrees Celsius with a non-breaking space, so "105 \u00B0C" never wraps to an orphan "\u00B0C". */
export function fmtTempC(t: number | undefined | null, digits = 0): string {
  return `${fmt(t, digits)}\u00A0\u00B0C`;
}

/**
 * Loss magnitudes without double negatives: 34.68 -> "34.7% loss", 0.244 -> "0.24% loss".
 * A negative loss is a gain and is labeled as one.
 */
export function fmtLoss(lossPct: number | undefined | null, noun = "loss"): string {
  if (lossPct === undefined || lossPct === null || !Number.isFinite(lossPct)) return "n/a";
  const word = lossPct < 0 ? "gain" : noun;
  return `${fmtPctAdaptive(Math.abs(lossPct), false)} ${word}`;
}

/** "N52 finished, 105 C, frame 2" -> "N52 105 \u00B0C" (non-breaking before the unit). */
export function i2rReferenceShort(label: string): string {
  const temp = /(\d+(?:\.\d+)?)\s*C/.exec(label)?.[1];
  const grade = /^(\S+)/.exec(label)?.[1] ?? "N52";
  return temp ? `${grade}\u00A0${temp}\u00A0\u00B0C` : label;
}
