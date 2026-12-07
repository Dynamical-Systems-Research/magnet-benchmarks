# Motor-Magnet Viewer

Interactive 3D viewer and 10 second social loop for the public Lab Notebook 001 bundles in `public/bundles/`. Every value on screen is a modeled design prior (3D DOLFINx FEM with `magnet_benchmarks.curves`), never a measured lot curve. Finished-part bundles smear the skin transfer uniformly across all faces, which overstates grinding loss on unsegmented parts under normal load compared with 2D Maxwell FEM that resolves pole and side faces separately, and cold-return loss compares each condition's own `20 C` start and return `B1` rather than bulk `B1` or the hot frame shown on screen.

## Commands

```bash
npm install
npm run dev          # local dev server
npm test             # Vitest (probe math, color scale, storyboard, bundle loader)
npm run typecheck
npm run build        # static build in dist/ (relative base, portable to any subpath)

python3 scripts/capture_media.py --qa-only   # screenshots and assertions into qa_screenshots/
FFMPEG_BIN=/path/to/ffmpeg python3 scripts/capture_media.py --video   # media/ MP4, WebM, poster
```

`--qa-only` fails on any console or page error, horizontal overflow at 390 px, italic text, a non-deterministic capture frame, a broken click-to-probe, a HUD that does not fit above the fold at 1440 x 900 (thin-arc and GL80), a phone legend that is not a slim strip above the dock, a raw code identifier in visible chrome, or a missing, clipped or overlapping orientation triad and scale bar. When `public/bundles/gl80_outrunner/manifest.json` is on disk it also clicks a rotated GL80 keyframe and requires a finite readout. The preview runs on a free ephemeral port and video frames go to a unique per-run directory under `media/` that is removed afterwards.

## Layout

| Path | Role |
| --- | --- |
| `src/lib/types.ts` | Schema 1.0.0 manifest and decoded typed-array views |
| `src/lib/bundleLoader.ts` | Fetch, bounds-checked zero-copy views, availability probe |
| `src/lib/probeMath.ts` | Tile transforms, barycentric probe, obliquity, margin identity |
| `src/lib/colorScale.ts` | Knee-anchored diverging palette shared by GLSL and the legend |
| `src/lib/geometry.ts` | Tile baking with mirror-aware winding, seam culling, Catmull-Rom filaments, +B cones, display-only Taubin margin smoothing |
| `src/lib/instruments.ts` | Orientation triad, pixels-per-mm scale bar, geometry spec strip |
| `src/lib/sceneBuilder.ts` | Three.js engine (shaders, cutaway, field lines, probe pin, camera) |
| `src/lib/storyboard.ts` | Deterministic 600-frame storyboard and periodic camera orbit |
| `src/components/MotorMagnetViewer.tsx` | Self-contained React component |
| `src/components/ViewportInstruments.tsx` | Live X / Y / Z triad, metric scale bar and spec strip |

## Porting to a Next.js page

Copy `src/lib`, `src/components` and `src/styles/viewer.css`, then render the component from a client boundary with a sized parent.

```tsx
"use client";
import { MotorMagnetViewer } from "./components/MotorMagnetViewer";
import "./styles/viewer.css";

export default function Viewer() {
  return (
    <div style={{ height: "100dvh" }}>
      <MotorMagnetViewer bundleBaseUrl="/bundles" defaultBenchmark="thin_arc_axial" />
    </div>
  );
}
```

Serve the bundle directories under the same base URL. The viewer polls for `gl80_outrunner` and enables it once a schema-valid manifest appears.

## Capture hooks (`?capture=1`)

- `window.__viewerReady` resolves `true` after the bundle, fonts and first frame are ready, and rejects (with the reason in `window.__viewerError`) if loading or the first frame fails, so a capture never hangs.
- `window.__setViewerFrame(i)` synchronously renders frame `i` (0 to 599) with one exact solved state (no cross-state blending, so mesh, field lines, probe pin and HUD always agree), cutaway, camera orbit, streamline pulse phase `i / 60`, HUD, triad and scale bar.
- Margin shading is Taubin-smoothed for display only (each vertex clamped to its 1-ring range, so a safe state can never show a false 0 kA/m contour). Probes, presets and every readout use the exact bundle arrays.
- Act captions and every temperature in the overlay are derived from `manifest.json` frames and state summaries, and the capture probe prints the manifest preset snapshot verbatim.
