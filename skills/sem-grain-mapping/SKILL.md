---
name: sem-grain-mapping
description: Map SEM grain boundaries on native raw TIFF micrographs using pixel-anchored watershed regions, calibrated 3D fracture and RBSD merge rules, independent raw line-intercept checks, and lab acquisition handoff guidelines.
---

# SEM Grain Mapping

Standalone characterization skill for mapping whole-grain boundaries on sintered NdFeB scanning electron micrographs without hand-labeled training masks or freehand polygon tracing. Pair with [`RUBRIC.md`](RUBRIC.md) for independent, blinded evaluation.

## Intake and Measurand Gates (G1 and G4)

- **Raw TIFFs only (G1).** Start from raw unannotated `.tif` files (or verified lossless originals from the image manifest), never from annotated screenshots. Read detector, accelerating voltage (`kV`), and horizontal field width (`HFW`) directly from the instrument metadata or burned-in data bar and verify tick-to-tick scale-bar calibration (`<= 2%` relative error). Dynamically detect the exact footer row per frame, inspect the crop, and confirm `0` banner pixels inside the active region of interest (ROI). Never conflate nominal display magnification across different microscopes.
- **Registration and overlap (G4).** Check stage coordinates and `overlap_group` before pooling specimens. Register co-registered secondary-electron (SE) and backscattered-electron (BSE) frames by phase correlation, record `(dx, dy)`, and crop to their shared overlap box. Count overlapping zoom frames as one sampled network rather than independent replicates.
- **Measurand class.**
  - **Class I** covers planar true-grain sections (etched polish, channeling BSE with visible matrix walls, or planar EBSD).
  - **Class II** covers unetched intergranular fracture surfaces (report apparent 3D fracture envelopes with a non-EBSD caveat and do not apply planar `1.5x` stereology blindly).
  - **Class III** covers flat unetched polished sections lacking matrix grain walls, broad transgranular shatter, or severe charging and defocus: abstain with `0` grains, assign all active ROI pixels to `unmeasurable_class_iii`, and emit only canonical `summary.json`.

## Stage 1 and Stage 2 Pixel-Anchored Mapping

1. **Stage 1 watershed.** Run pixel-anchored `cv2.watershed` on multiscale gradient and black-hat trough evidence (plus directional bright-vein opening on annular BSE frames) and reduce slivers to roughly `120` to `250` crisp region IDs. Re-watershed unresolved clusters locally. Keep all geometry pixel-anchored and never emit freehand VLM polygons.
2. **Stage 2 tiled merge graph.** Inspect a `2x2` or `2x3` native-resolution grid at `4x` to `6x` zoom (`20%` overlap, at most `2` crops per turn) alongside clean raw and registered twin-detector tiles. Record `MERGE` ID groups, `EXCLUDE` IDs with causes, and rare `SPLIT_FLAG` IDs, then reconcile overlaps deterministically with union-find.
3. **Whole-grain 3D polyhedron merge default.** Merge angled facets of a single 3D crystal instead of splitting on brightness jumps alone. Close thin intergranular dark shadow troughs (`< 0.35 um`) and thin bright Nd-rich veins onto their Voronoi medial lines rather than masking them as void moats, and keep frame-touching solid grains in `grain_labels` with `is_border=True`.
4. **Calibrated fracture rules.**
   - Count smooth flat transgranular river-mark cleavage patches as a single grain (`cleavage_flag=True`) when outer perimeters are clear; reserve `ambiguous_cleavage` for broad multi-grain shatter lacking clear grain outlines.
   - Mask discrete bright `1` to `2 um` pooled Nd-rich triple-junction pockets as `debris_dust` so only matrix grains enter the size distribution, while merging sub-micron (`0.2` to `0.8 um`) intragranular Nd-rich droplets into their host grain.
   - Keep well-bounded interior single-grain pull-out cavities distinct as `pullout_socket` (confining masks to true cavity footprints without swallowing dark-tilted crystal faces) and exclude border/edge-cut cavities from interior socket counts.
5. **Single-channel RBSD seam-profile rule.** Measure a perpendicular luminance profile (`+-8 px`) across every candidate seam. Merge a monotonic ramp or convex roof highlight when union solidity is `>= 0.80` without opposing waist notches, even across large intensity jumps. Keep a dark groove dip `>= 5` gray levels below the darker side, a continuous bright boundary film, or bilateral concave V-notches separate.
6. **Freeze and audit.** Save `pass1_labels.npz` before opening G3 intercept results, verify `100.0%` active-ROI pixel accounting, and perform at most one revision pass after auditing high-contrast pairs (`|Delta I| >= 30`), small regions, and low-solidity unions.

## Independent Checks (G2 and G3) and Canonical Export

- **Gate G2 feedstock and narrow-FOV checks.** Cross-check `D_n50` and `D_A50` against starting feedstock powder size. When `HFW <= 26 um`, `N_interior < 60`, and border grain area `> 25%`, compute Horvitz-Thompson Miles-Lantuejoul area-weighted `D_A50_ML` over interior grains (`w_{A,i} = A_i / [(1 - b_{x,i}/W)(1 - b_{y,i}/H)]`) while reporting raw `D_A50`, unweighted `D_n50`, and unweighted `< 2 um` fraction alongside.
- **Gate G3 decoupled raw line-intercept check.** Run a fresh independent raw counter with zero access to grain labels using identical calibrated horizontal, vertical, and diagonal lines, shared macro-exclusion clipping, pre-count run coalescence, and the same RBSD groove/roof rule. Compute porous Hilliard intercept length `L_solid / (N_GB + 0.5 * N_solid_excl)`. Acceptance requires `0.85 <= L_mask / L_raw <= 1.15`. Flag `N_interior < 150` as `distribution_underpowered`.
- **Canonical 4-file export bundle** (generated directly from arrays without hand transcription):
  - `audit_plate.png`, high-resolution 4-panel visual check sheet (raw ROI, numbered contours, Pass 1 to Pass 2 diff and exclusions, G3 ticks, and ECD histogram).
  - `masks.npz`, `grain_labels`, `exclusion_labels`, and `pass1_labels`.
  - `grains.csv`, `id,area_px,area_um2,ecd_um,ecd_erode2px_um,ecd_dilate2px_um,centroid_xy,is_border,cleavage_flag`.
  - `summary.json`, `schema_version: "SEM_SUMMARY_V2.1"` with `provenance`, `pixel_accounting`, `grain_stats`, and `gates`.

## Acquisition and Lab Handoff Guidelines

- **Pellet preservation.** Keep at least half of each sintered pellet intact (`4` to `5 mm` wide) for final mirror polishing and planar EBSD rather than fracturing pellets down to `1/8` fragments across intermediate heat treatments.
- **Detector batching and drift control.** On instruments requiring manual detector insertion, capture roughly `5` non-overlapping secondary-electron fields first (`WD ~8 mm`, fast `10` to `20 s` scan, balanced mid-range `35%` to `45%` brightness and `40%` to `50%` contrast) to avoid ferromagnetic scan drift and black-crushed tilt facets before at most one manual swap to backscattered imaging.
- **Field-width sampling.** Anchor magnification on physical `HFW`: target `41` to `72 um` for nominal `~4 um` powder and `24` to `36 um` for `~0.8` to `1 um` ball-milled powder across `3` to `5` non-overlapping spots stepped by `>= 2.5 x HFW` to reach `N >= 250` to `300` complete interior grains per specimen.
- **Surface choice.** Use fresh unetched fractures for rapid grain-envelope screening, unetched flat polish strictly for phase and porosity area fraction (never matrix grain sizing), and etched cross-sections or multi-field EBSD for true planar grain-size distributions.
