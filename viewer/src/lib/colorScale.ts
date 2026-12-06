/**
 * Diverging knee-margin palette anchored at exactly 0 kA/m, plus the B-field
 * streamline ramp. One table drives the GLSL shader, the CSS color bar, and the
 * unit tests, so the legend can never drift from the rendered surface.
 */

export type RGB = [number, number, number];

export interface Stop {
  at: number; // position along one side of the transfer, 0..1
  hex: string;
}

/** Display range of the margin ramp. Values beyond it clamp to the end colors. */
export const MARGIN_DOMAIN = { min: -80, max: 350 } as const;

/** Exponents < 1 expand resolution near the knee: -63..0 and +15..+200 both read. */
export const NEG_GAMMA = 0.75;
export const POS_GAMMA = 0.7;

/** Negative side, from the knee (s = 0) to the deepest failure (s = 1). */
export const NEG_STOPS: Stop[] = [
  { at: 0, hex: "#FF8A65" },
  { at: 0.45, hex: "#F04438" },
  { at: 1, hex: "#C81E1E" },
];

/** Positive side, from the knee (s = 0) to the widest margin (s = 1). */
export const POS_STOPS: Stop[] = [
  { at: 0, hex: "#38BDF8" },
  { at: 0.3, hex: "#14B8A6" },
  { at: 0.62, hex: "#0D9488" },
  { at: 1, hex: "#1B4965" },
];

/** The 0 kA/m iso-contour hairline. */
export const KNEE_HEX = "#F8FAFC";

/**
 * Streamline flux-density ramp, a restrained scientific palette: deep steel
 * cobalt -> precision blue -> cool cyan -> muted titanium gold at peak flux.
 * No stop approaches white, so the 0 kA/m contour stays the brightest line.
 */
export const B_DOMAIN_T = 1.4;
export const B_GAMMA = 0.8;
export const B_STOPS: Stop[] = [
  { at: 0, hex: "#24508F" },
  { at: 0.4, hex: "#3B82B8" },
  { at: 0.72, hex: "#78BDD9" },
  { at: 1, hex: "#D6C38E" },
];

export function hexToRgb(hex: string): RGB {
  const h = hex.replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(h)) throw new Error(`Bad hex color ${hex}`);
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as RGB;
}

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

function sampleStops(stops: Stop[], s: number): RGB {
  const t = clamp01(s);
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1];
    const b = stops[i];
    if (t <= b.at) {
      const u = (t - a.at) / (b.at - a.at);
      const ca = hexToRgb(a.hex);
      const cb = hexToRgb(b.hex);
      return [0, 1, 2].map((k) => ca[k] + (cb[k] - ca[k]) * u) as RGB;
    }
  }
  return hexToRgb(stops[stops.length - 1].hex);
}

/** Signed transfer coordinate: -1 (deepest demag) .. 0 (knee) .. +1 (widest margin). */
export function marginTransfer(marginKAm: number): number {
  if (!Number.isFinite(marginKAm)) return 0;
  if (marginKAm < 0) return -Math.pow(clamp01(-marginKAm / -MARGIN_DOMAIN.min), NEG_GAMMA);
  return Math.pow(clamp01(marginKAm / MARGIN_DOMAIN.max), POS_GAMMA);
}

/** Inverse of marginTransfer (used for legend tick placement tests). */
export function marginFromTransfer(t: number): number {
  if (t < 0) return -Math.pow(clamp01(-t), 1 / NEG_GAMMA) * -MARGIN_DOMAIN.min;
  return Math.pow(clamp01(t), 1 / POS_GAMMA) * MARGIN_DOMAIN.max;
}

/** sRGB color (0..1) of a margin value, matching the shader's unlit albedo. */
export function marginColor(marginKAm: number): RGB {
  const t = marginTransfer(marginKAm);
  return t < 0 ? sampleStops(NEG_STOPS, -t) : sampleStops(POS_STOPS, t);
}

export function bColor(bT: number): RGB {
  return sampleStops(B_STOPS, Math.pow(clamp01(bT / B_DOMAIN_T), B_GAMMA));
}

export function rgbToCss(c: RGB): string {
  return `rgb(${c.map((x) => Math.round(x * 255)).join(", ")})`;
}

/** Fraction of the vertical legend occupied by the negative (demag) side. */
export const BAR_NEG_FRACTION = 0.3;

/** Legend position: 0 at the bottom (-80 kA/m) to 1 at the top (+350 kA/m). */
export function barPosition(marginKAm: number): number {
  const t = marginTransfer(marginKAm);
  return t < 0 ? BAR_NEG_FRACTION * (1 + t) : BAR_NEG_FRACTION + (1 - BAR_NEG_FRACTION) * t;
}

/** CSS gradient (bottom -> top, or left -> right) sampled from the exact shader transfer. */
export function marginCssGradient(samples = 48, direction: "to top" | "to right" = "to top"): string {
  const parts: string[] = [];
  for (let i = 0; i <= samples; i++) {
    const f = i / samples;
    const t = f < BAR_NEG_FRACTION ? f / BAR_NEG_FRACTION - 1 : (f - BAR_NEG_FRACTION) / (1 - BAR_NEG_FRACTION);
    const m = marginFromTransfer(t);
    // Hard edge at the knee so the legend shows the same discontinuity as the surface.
    if (i > 0 && f >= BAR_NEG_FRACTION && (i - 1) / samples < BAR_NEG_FRACTION) {
      parts.push(`${rgbToCss(marginColor(-1e-6))} ${(BAR_NEG_FRACTION * 100).toFixed(2)}%`);
      parts.push(`${rgbToCss(marginColor(0))} ${(BAR_NEG_FRACTION * 100).toFixed(2)}%`);
    }
    parts.push(`${rgbToCss(marginColor(m))} ${(f * 100).toFixed(2)}%`);
  }
  return `linear-gradient(${direction}, ${parts.join(", ")})`;
}

export function bCssGradient(samples = 16): string {
  const parts: string[] = [];
  for (let i = 0; i <= samples; i++) {
    const f = i / samples;
    parts.push(`${rgbToCss(bColor(f * B_DOMAIN_T))} ${(f * 100).toFixed(1)}%`);
  }
  return `linear-gradient(to right, ${parts.join(", ")})`;
}

/* ------------------------------------------------------------------ */
/* GLSL generation                                                     */
/* ------------------------------------------------------------------ */

function glslFloat(x: number): string {
  const s = x.toFixed(6);
  return s.includes(".") ? s : `${s}.0`;
}

function glslSrgb(hex: string): string {
  const [r, g, b] = hexToRgb(hex);
  return `vec3(${glslFloat(r)}, ${glslFloat(g)}, ${glslFloat(b)})`;
}

function glslRamp(name: string, stops: Stop[]): string {
  const lines = [`vec3 ${name}(float s) {`, "  s = clamp(s, 0.0, 1.0);", "  vec3 c;"];
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1];
    const b = stops[i];
    const mixExpr = `mix(${glslSrgb(a.hex)}, ${glslSrgb(b.hex)}, (s - ${glslFloat(a.at)}) / ${glslFloat(b.at - a.at)})`;
    const last = i === stops.length - 1;
    lines.push(last ? `  c = ${mixExpr};` : `  if (s <= ${glslFloat(b.at)}) return srgbToLin(${mixExpr});`);
  }
  lines.push("  return srgbToLin(c);", "}");
  return lines.join("\n");
}

/**
 * GLSL helpers returning LINEAR colors (three.js converts back to sRGB on output).
 * Stops are mixed in sRGB first, exactly like a CSS linear-gradient, then
 * linearized, so the unlit surface albedo equals the legend pixel for pixel.
 */
export function glslColormaps(): string {
  return [
    "vec3 srgbToLin(vec3 c) {",
    "  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));",
    "}",
    glslRamp("negRamp", NEG_STOPS),
    glslRamp("posRamp", POS_STOPS),
    glslRamp("bRamp", B_STOPS),
    "vec3 marginColor(float m) {",
    `  if (m < 0.0) return negRamp(pow(clamp(-m / ${glslFloat(-MARGIN_DOMAIN.min)}, 0.0, 1.0), ${glslFloat(
      NEG_GAMMA,
    )}));`,
    `  return posRamp(pow(clamp(m / ${glslFloat(MARGIN_DOMAIN.max)}, 0.0, 1.0), ${glslFloat(POS_GAMMA)}));`,
    "}",
    "vec3 fluxColor(float b) {",
    `  return bRamp(pow(clamp(b / ${glslFloat(B_DOMAIN_T)}, 0.0, 1.0), ${glslFloat(B_GAMMA)}));`,
    "}",
  ].join("\n");
}
