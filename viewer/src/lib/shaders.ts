/**
 * GLSL for the margin-mapped magnet surfaces and the B-field filaments.
 * Lighting is camera-relative studio lighting (key, fill, hemisphere, rim) so
 * fillets, chamfers and the cut plane read consistently while orbiting.
 */
import { glslColormaps, hexToRgb, KNEE_HEX } from "./colorScale";

const KNEE = `vec3(${hexToRgb(KNEE_HEX).map((c) => c.toFixed(6)).join(", ")})`;

const LIGHTING = /* glsl */ `
vec3 studioLight(vec3 albedo, vec3 N, vec3 V) {
  vec3 L = normalize(vec3(0.42, 0.78, 0.46));
  vec3 F = normalize(vec3(-0.70, -0.18, 0.40));
  float key = max(dot(N, L), 0.0);
  float fill = max(dot(N, F), 0.0);
  float hemi = 0.5 + 0.5 * N.y;
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 56.0);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 col = albedo * (0.26 + 0.20 * hemi + 0.66 * key + 0.20 * fill);
  col += vec3(0.20) * spec;
  // Restrained rim: enough to read the fillets, never enough to wash the colormap at grazing angles.
  col += fres * 0.14 * mix(albedo, vec3(0.85, 0.92, 1.0), 0.35);
  return col;
}
`;

export const MAGNET_VERTEX = /* glsl */ `
attribute float aMarginA;
attribute float aMarginB;
attribute float aTheta;
uniform float uMix;
varying float vMargin;
varying float vTheta;
varying vec3 vNormalV;
varying vec3 vViewPos;
void main() {
  vMargin = mix(aMarginA, aMarginB, uMix);
  vTheta = aTheta;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vViewPos = mv.xyz;
  vNormalV = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const MAGNET_FRAGMENT = /* glsl */ `
uniform float uCutEnabled;
uniform float uCutFade;
uniform float uCutLimit;
uniform float uGhost;
uniform float uGhostOpacity;
uniform float uContour;
varying float vMargin;
varying float vTheta;
varying vec3 vNormalV;
varying vec3 vViewPos;
${glslColormaps()}
${LIGHTING}
void main() {
  bool inCut = uCutEnabled > 0.5 && uCutFade > 0.001 && vTheta > 0.0 && vTheta < uCutLimit;
  if (uGhost > 0.5) {
    if (!inCut) discard;
  } else if (inCut) {
    discard;
  }
  vec3 N = normalize(vNormalV);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(-vViewPos);
  vec3 col = studioLight(marginColor(vMargin), N, V);
  // Screen-space anti-aliased knee contour at exactly 0 kA/m: a razor hairline
  // about one pixel wide, independent of zoom (vMargin is Taubin-smoothed for display).
  // The derivative width is capped so a grazing, edge-on triangle (huge fwidth)
  // far from 0 kA/m can never paint false contour pixels.
  float w = min(max(fwidth(vMargin), 1e-4), 14.0);
  float line = 1.0 - smoothstep(0.42 * w, 1.15 * w, abs(vMargin));
  col = mix(col, srgbToLin(${KNEE}), line * uContour);
  float alpha = uGhost > 0.5 ? mix(1.0, uGhostOpacity, uCutFade) : 1.0;
  gl_FragColor = vec4(col, alpha);
  #include <colorspace_fragment>
}
`;

export const TUBE_VERTEX = /* glsl */ `
attribute float aArc;
attribute float aB;
attribute float aU;
attribute float aSeed;
uniform float uInflate;
varying float vArc;
varying float vB;
varying float vU;
varying float vSeed;
varying vec3 vNormalV;
varying vec3 vViewPos;
void main() {
  vArc = aArc;
  vB = aB;
  vU = aU;
  vSeed = aSeed;
  vec3 p = position + normal * uInflate;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vViewPos = mv.xyz;
  vNormalV = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mv;
}
`;

export const TUBE_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uOpacity;
uniform float uHalo;
uniform float uPulse;
varying float vArc;
varying float vB;
varying float vU;
varying float vSeed;
varying vec3 vNormalV;
varying vec3 vViewPos;
${glslColormaps()}
void main() {
  vec3 N = normalize(vNormalV);
  vec3 V = normalize(-vViewPos);
  float facing = abs(dot(N, V));
  vec3 base = fluxColor(vB);
  // Energy pulses travel along +B, period 2 s. The exporter stitches VTK's
  // forward branch reversed ahead of the backward branch, so arc length grows
  // along -B and +B is the direction of DECREASING arc: phase uses +uTime.
  // The sharp rise (phase 0..0.05) sits on the low-arc side, so it leads.
  float phase = fract(vArc / 7.0 + uTime * 0.5 + vSeed);
  float pulse = smoothstep(0.0, 0.05, phase) * (1.0 - smoothstep(0.05, 0.24, phase));
  // smoothstep requires edge0 < edge1 (GLSL ES spec); fade the far end explicitly.
  float ends = smoothstep(0.0, 0.05, vU) * (1.0 - smoothstep(0.95, 1.0, vU));
  if (uHalo > 0.5) {
    // Faint aura only: no bloom, the filament itself carries the color.
    float soft = pow(facing, 3.0);
    vec3 col = base * (0.30 + 0.30 * pulse * uPulse);
    gl_FragColor = vec4(col * soft * ends * uOpacity, 1.0);
  } else {
    // Matte filament: soft facing shade, a restrained travelling pulse, a hint of specular.
    vec3 col = base * (0.62 + 0.30 * facing) + base * pulse * uPulse * 0.28 + vec3(0.035) * pow(facing, 16.0);
    gl_FragColor = vec4(col, uOpacity * (0.35 + 0.65 * ends));
  }
  #include <colorspace_fragment>
}
`;
