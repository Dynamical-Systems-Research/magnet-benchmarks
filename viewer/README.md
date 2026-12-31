# Motor-Magnet Viewer (`viewer/`)

Interactive Three.js 3D viewer for the public motor-magnet benchmark bundles behind [Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001) (`public/bundles/`).

[Back to repository root](../README.md) | [Lab Notebook 001](https://dynamicalsystems.ai/lab-notebook/001)

Every field displayed is a modeled 3D DOLFINx FEM design prior built from `magnet_benchmarks.curves`, never a measured lot curve. Finished-part bundles apply surface-skin transfer uniformly across faces (which overstates grinding loss on unsegmented parts under normal load compared with 2D FEM resolving pole and side faces separately), and cold-return loss compares each condition against its own `20 C` starting field rather than bulk `B1` or the hot frame on screen.

## Quick Start

```bash
npm install
npm run dev        # local dev server
npm test           # Vitest (probe math, color scale, storyboard, bundle loader)
npm run typecheck
npm run build      # portable static build in dist/
```

## Optional solver checks

Three Python tests exercise the GL80 and thin arc finite-element solves. They require DOLFINx, PyVista and build123d. From the repository root, use the [Halbach solver image](../notebook_002/halbach/README.md#reproduce-with-public-dependencies) as a base. The build downloads packages. The tests run offline with the checkout mounted read-only. They check selected frames and field consistency. They do not rebuild every viewer bundle.

```bash
docker build -t halbach-reproduction:local - < notebook_002/halbach/Dockerfile
docker build -t magnet-viewer-check:local - <<'DOCKER'
FROM halbach-reproduction:local
RUN python -m pip install --only-binary=:all: --break-system-packages --no-cache-dir pytest==9.2.0 pyvista==0.49.3 vtk==9.7.3
RUN python -m pip install --ignore-installed --no-deps --break-system-packages typing-extensions==4.16.0
RUN python -m pip install --only-binary=:all: --break-system-packages --no-cache-dir build123d==0.15.0
DOCKER
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo:ro" -w /repo \
  magnet-viewer-check:local python -m pytest -p no:cacheprovider -q tests/test_viewer_pipeline.py -k on_fem_image
```

## Project Layout

| Path | Role |
|---|---|
| `src/lib/types.ts` | Schema 1.0.0 manifest types and typed-array views |
| `src/lib/bundleLoader.ts` | Bundle fetch, bounds-checked views, and availability checks |
| `src/lib/probeMath.ts` | Tile transforms, barycentric probing, obliquity, and margin checks |
| `src/lib/colorScale.ts` | Knee-anchored diverging palette shared by shaders and legend |
| `src/lib/geometry.ts` | Mesh baking, seam culling, field filaments, cones, and display-only margin smoothing |
| `src/lib/instruments.ts` | Orientation triad, metric scale bar, and geometry spec strip |
| `src/lib/sceneBuilder.ts` | Three.js engine (shaders, cutaway, field lines, probe pin, camera) |
| `src/lib/storyboard.ts` | Deterministic 600-frame storyboard and periodic camera orbit |
| `src/components/MotorMagnetViewer.tsx` | Self-contained React component |
| `src/components/ViewportInstruments.tsx` | Live X / Y / Z triad, scale bar, and spec strip |

## Embedding in React or Next.js

Copy `src/lib`, `src/components`, and `src/styles/viewer.css`, serve `public/bundles/` under `bundleBaseUrl`, and render `MotorMagnetViewer` inside a sized client container.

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

The viewer automatically enables `gl80_outrunner` when a schema-valid manifest is served under `bundleBaseUrl`.

<details>
<summary>Media capture and automated visual checks</summary>

```bash
python3 scripts/capture_media.py --qa-only
FFMPEG_BIN=/path/to/ffmpeg python3 scripts/capture_media.py --video
```

- `--qa-only` runs against an ephemeral local preview and checks console errors, 390 px overflow, click-to-probe readouts, HUD fit at 1440 x 900, mobile legend layout, orientation triad and scale bar visibility, and rotated GL80 probe readouts when `public/bundles/gl80_outrunner/manifest.json` is present.
- In capture mode (`?capture=1`), `window.__viewerReady` resolves after bundle, font, and first-frame load (or rejects with `window.__viewerError`), and `window.__setViewerFrame(i)` synchronously renders frame `i` (`0` to `599`) for a single solved state.
- Margin shading uses display-only Taubin smoothing clamped to each vertex's 1-ring range; all probes, presets, and numeric readouts read the exact bundle arrays.

</details>
