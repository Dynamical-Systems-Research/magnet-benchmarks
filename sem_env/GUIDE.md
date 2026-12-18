# SEM Microstructure Characterization Guide

Practical procedure for analyzing raw scanning electron micrographs of sintered NdFeB magnets and milled powders using stock Python (`numpy`, `scipy`, `cv2`, `skimage`, `tifffile`, `PIL`, `matplotlib`). Every measurement stays pixel-anchored and verifiable without freehand polygon tracing.

## 1. Intake, Calibration, and Registration

1. **Read raw pixels only.** Load the provided `.tif` or `.png` file directly. Never read pixel values from annotated figures or thumbnails.
2. **Detect and crop the instrument data bar dynamically.** Most micrographs carry a burned-in footer bar whose row height varies by microscope and session (from `0` rows up to `~160` rows). Any thin bright horizontal separator line immediately above the data bar belongs to the footer and must be excluded from `active_height_px`. Locate the exact footer boundary (`active_height_px`) directly from the image pixels, visually confirm `0` banner or separator pixels inside the active field, and crop before running any segmentation, histogram, or registration step.
3. **Verify calibration from the burned-in bar and header.** Extract detector type, beam voltage (`kV`), horizontal field width (`hfw_um`), and pixel size (`pixel_size_nm = hfw_um * 1000 / image_width_px`). Cross-check pixel size directly against the ticked scale bar (`<= 2%` relative error). Never infer physical scale from nominal display magnification across microscopes (nominal `5,000x` spans different field widths on different instruments). If an accompanying operator metadata file conflicts with the burned-in bar, trust the burned-in bar and flag the conflict.
4. **Deduplicate overlapping fields.** Before pooling counts across multiple frames from the same specimen, check whether frames view overlapping spots at different magnifications. Overlapping zoom views count as one sampled spatial network, not independent replicates.
5. **Register dual-detector pairs.** On secondary-electron (SE) and backscattered-electron (BSE) pairs of the same spot, crop footers first (identical footers bias phase correlation toward zero shift), measure the rigid pixel shift `(dx, dy)` by phase correlation, and crop both frames to their shared active overlap box. Define `(dx, dy)` so pixel `(x, y)` in the reference image corresponds to pixel `(x - dx, y - dy)` in the moving image (the moving image starts at `(dx, dy)` in reference coordinates).

## 2. Surface Triage and Mandatory Abstention

Classify each active field before segmenting.

- **Fracture surface (`map_fracture`).** Unetched intergranular fracture showing 3D polyhedral crystal topography. Report apparent 3D fracture grain diameters with an explicit non-planar caveat. Never blindly multiply apparent 3D fracture intercepts by a planar `1.5x` stereology factor.
- **Flat unetched polish (`abstain_flat`).** Smooth polished cross-section showing pores, bright phase specks, polishing scratches, or faint scan stripes, but lacking continuous matrix grain walls. Stop immediately, trace `0` grains, set `provenance.abstained = true` and `provenance.surface_class = "flat_unetched"`, assign `100%` of active pixels to exclusion class `5` (`unmeasurable`), and write canonical `summary.json` (plus empty `grain_labels` if `masks.npz` is written).
- **Dispersed powder (`size_particles`).** Loose milled powder particles on a background substrate. Distinguish isolated resolvable single particles from multi-particle overlapping agglomerates, and compute particle statistics across all confident single bodies (do not omit valid singles).
- **Unusable field (`abstain_unusable`).** Severe charging, defocus, or featureless multi-grain shatter lacking identifiable grain boundaries. Abstain with `0` grains.

## 3. Pixel-Anchored Grain Mapping (Two-Stage Procedure)

### Stage 1, Three-Scale Watershed Selection

1. Never draw freehand coordinate polygons. Every candidate grain must originate from gradient-locked pixel basins covering `100%` of active pixels.
2. Compute a combined boundary elevation map from bilateral-smoothed multiscale gradient magnitude, dual-scale dark-trough black-hat filtering, and (on backscatter frames with bright boundary films) directional bright-vein opening. Damp pure monotonic brightness steps lacking trough support so internal crystal facet ridges do not outrank recessed grain walls.
3. Run `cv2.watershed` or `skimage.segmentation.watershed` at three seed spacings (`0.7x`, `1.0x`, and `1.4x` nominal half-grain spacing), render one 3-panel contact sheet at native resolution, and visually pick the cleanest starting partition (high true-wall recall without single mega-regions exceeding `8%` of active area or extreme over-fragmentation).

### Stage 2, Visual Merge Graph and Exclusion Rules

Inspect native-resolution zoomed crops (`<= 1024 x 684` PNGs, at most `2` crops per turn so visual attention does not decay). On low-voltage (`<= 5 kV`) or high-contrast dark backscatter frames, inspect a local contrast-boosted (CLAHE) twin view alongside raw pixels so dark recessed troughs inside shadow ledges stay legible without over-splitting shadow steps.

Apply six domain rules consistently across adjacent regions.

1. **Whole-grain 3D merge default.** Angled facets of one 3D crystal reflect electrons at sharply different brightnesses. Never split a crystal on brightness contrast alone.
2. **Perpendicular intensity-profile test (`+-8 px`).** Along every candidate shared seam, sample perpendicular gray-level profiles. Merge a monotonic brightness step or convex roof highlight when union solidity is `>= 0.80` without opposing concave waist notches. Keep adjacent regions separate when the seam shows a recessed dark trough (`>= 5` gray levels below the darker side), a continuous bright boundary vein, or bilateral concave V-notches.
3. **Transgranular river-mark cleavage vs shatter.** Count smooth flat cleaved crystals with river-mark striations and clear outer perimeters as single grains (`cleavage_flag: true`). Exclude broad featureless multi-grain shatter lacking clear grain outlines as exclusion class `4` (`ambiguous_cleavage`).
4. **Bright triple-junction pockets vs intragranular droplets.** Exclude discrete bright `1.0` to `2.0 um` pooled Nd-rich triple-junction pockets as exclusion class `3` (`debris_dust`) so only matrix grains enter the grain-size distribution. Merge small `0.2` to `0.8 um` intragranular bright droplets into their host grain.
5. **Pull-out cavities, pores, and dark tilted faces.** Exclude pure black intergranular pores (`>= 0.5 um`) as class `1` (`void_pore`), crumbled fracture rubble as class `3` (`debris_dust`), and well-bounded concave single-grain pull-out cavities as class `2` (`pullout_socket`). Confine socket masks strictly to cavity footprints without swallowing solid dark-tilted crystal faces, and keep border-touching edge cavities out of interior socket counts.
6. **Thin-moat closure and rim-sliver hygiene.** Never carve narrow dark intergranular shadow troughs (`< 0.35 um` wide) or thin bright boundary veins (`< 0.45 um` wide) as background exclusions. Close thin seams onto Voronoi medial lines between adjacent grains, and absorb or exclude tiny `< 0.45 um` slivers along exclusion borders. Keep frame-touching solid grains inside `grain_labels` with `is_border: true` (never put border grains in `exclusion_labels`). Every solid grain ID in `grain_labels` must form a single 4-connected component (hard gate). When repairing an existing candidate segmentation, edit only the faulty regions and leave untouched regions pixel-identical.

## 4. Grounded Second-Pass Verification and Independent Checks

1. **Freeze Pass 1 before verification.** Save first-pass labels before checking line intercepts or peer critiques.
2. **Independent porous line-intercept check.** On calibrated horizontal, vertical, and diagonal test lines over the raw image (using the same seam-profile rule and clipping macro-exclusions), compute the porous Hilliard mean intercept length `L_solid / (N_boundaries + 0.5 * N_solid_exclusion_transitions)`. Mask and raw intercept lengths should agree within `0.85` to `1.15`.
3. **One grounded revision pass.** Limit revision to one targeted pass driven by fresh high-zoom (`5x` to `8x`) crops of four targets: unmasked voids/sockets/rubble still labeled as grains, low-solidity unions (`< 0.78`) and largest coarse outliers, tiny interior slivers (`< 1.0 um`), and intercept-divergent scanline segments. When reviewing peer critiques, verify every flagged ID visually on native crops and reject false critiques.

## 5. Quantitative Reporting and Canonical Export Bundle

Compute all tables and summaries directly from integer label arrays without manual transcription.

- **Exact `100%` active-ROI pixel accounting.** Every active pixel belongs to either a positive integer grain ID in `grain_labels` or a valid exclusion code (`1` `void_pore`, `2` `pullout_socket`, `3` `debris_dust`, `4` `ambiguous_cleavage`, `5` `unmeasurable`) in `exclusion_labels`, with `0` unassigned and `0` double-assigned pixels.
- **Interior-grain statistics and underpowered threshold.** Compute distribution summaries strictly over interior grains (`is_border = false`), while keeping border grains in `grain_labels` and `grains.csv` with `is_border = true`. Equivalent circular diameter is `ecd_um = 2 * sqrt(area_um2 / pi)`. Set `distribution_underpowered = true` whenever `N_interior < 150` (and `false` whenever `N_interior >= 150`).
- **Weighted median `D_A50_um` formula.** Sort interior grains by ascending `ecd_um` (`d`), take area weights `w = area_um2`, compute `cdf = np.cumsum(w) / np.sum(w)`, and evaluate `float(np.interp(0.5, cdf, d))`.
- **`+-2 px` contour sensitivity.** For each grain mask `m`, erode and dilate by a canonical `5x5` elliptical structuring element `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))`, convert resulting pixel areas to ECDs (`ecd_erode2px_um`, `ecd_dilate2px_um`), and take the median across interior grains for `D50_erode2px_um` and `D50_dilate2px_um`.
- **Narrow-field edge weighting.** Let `W = image_width_px`, `H = active_height_px`, and for each interior grain let `bx_i` and `by_i` be its pixel bounding-box width (`x_max - x_min + 1`) and height (`y_max - y_min + 1`). Whenever `hfw_um <= 26.0`, `N_interior < 60`, and border grain area exceeds `25%` of active ROI, set `narrow_field_triggered = true`. Compute Horvitz-Thompson Miles-Lantuejoul weights `w_i = area_um2_i / max(0.05, (1 - bx_i / W) * (1 - by_i / H))` and evaluate `D_A50_edge_weighted_um = float(np.interp(0.5, np.cumsum(w_sorted) / np.sum(w_sorted), d_sorted))`. Set `D_A50_reported_um = D_A50_edge_weighted_um` if `narrow_field_triggered` else `D_A50_um`.
- **Canonical 4-file output bundle** in `outputs/`:
  - `masks.npz` with keys `grain_labels` (`int32`, shape `(active_height_px, image_width_px)`) and `exclusion_labels` (`uint8`, same shape).
  - `grains.csv` with exact header `id,area_px,area_um2,ecd_um,ecd_erode2px_um,ecd_dilate2px_um,centroid_xy,is_border,cleavage_flag`.
  - `audit_plate.png` showing raw active ROI, numbered grain contours, exclusion overlay, and ECD histogram.
  - `summary.json` using the exact nested schema below (parity within `0.5%` against `masks.npz` and `grains.csv` is hard-gated):

```json
{
  "schema_version": "SEM_ENV_V1",
  "provenance": {
    "detector": "BSE",
    "voltage_kV": 7.5,
    "hfw_um": 48.0,
    "pixel_size_nm": 62.5,
    "active_roi_wh_px": [768, 512],
    "active_height_px": 512,
    "surface_class": "fracture",
    "abstained": false
  },
  "pixel_accounting": {
    "total_active_px": 393216,
    "interior_grains_px": 0,
    "border_grains_px": 0,
    "excluded_total_px": 0,
    "excluded_breakdown_px": {
      "void_pore": 0,
      "pullout_socket": 0,
      "debris_dust": 0,
      "ambiguous_cleavage": 0,
      "unmeasurable": 0
    },
    "unassigned_px": 0,
    "double_assigned_px": 0,
    "sum_pct": 100.0
  },
  "grain_stats": {
    "N_total": 0,
    "N_interior": 0,
    "N_border": 0,
    "mean_um": 0.0,
    "sd_um": 0.0,
    "D10_um": 0.0,
    "D50_um": 0.0,
    "D90_um": 0.0,
    "frac_below_2um": 0.0,
    "D_A50_um": 0.0,
    "narrow_field_triggered": false,
    "D_A50_edge_weighted_um": 0.0,
    "D_A50_reported_um": 0.0,
    "D50_erode2px_um": 0.0,
    "D50_dilate2px_um": 0.0,
    "distribution_underpowered": true
  }
}
```
