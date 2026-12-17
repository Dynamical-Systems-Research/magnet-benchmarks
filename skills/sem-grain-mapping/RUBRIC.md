# SEM Grain-Boundary Evaluation Judge Rubric (V2.1 + V2.2 Addendum)

Independent, blinded verification rubric for grading automated SEM grain-boundary segmentation outputs (`audit_plate.png`, `summary.json`, `grains.csv`, and `masks.npz`) produced with [`SKILL.md`](SKILL.md).

## Protocol Boundaries

- **Strict separation.** Load this rubric ONLY in a fresh, independent evaluation session (cross-family model preferred). Do not load it into the worker segmentation session.
- **Frozen digest.** Hash this file with SHA-256 before scoring a run and log the digest in the evaluation receipt.
- **Blinded input contract.** Supply the judge ONLY with the clean raw micrograph(s) (with calibrated scale bar), `audit_plate.png`, and `summary.json` / `grains.csv`. Strip worker model identity, arm labels, and chain-of-thought transcripts.
- **Diagnostic boundary.** Judge scores and Class-II fracture measurements are strictly operational diagnostics, not training rewards or weight-update signals without paired physical ground truth (such as planar EBSD).

---

## 1. Hard Pass / Fail Verification Gates (Any Applicable FAIL Rejects the Run)

| Gate | Audit Check | Pass Criterion | Automatic Fail Trigger |
|---|---|---|---|
| **G1. Calibration & Banner Hygiene** | Compare `summary.json` (`detector_bar_verified`, `kv`, `hfw_um`, `nm_per_px`, `active_roi_xywh`) directly against the burned-in data bar and header metadata on the raw image. | Bar-verified detector, `kV`, and `HFW` match within `<= 2%` scale-bar error; `0` banner pixels inside active ROI; different microscopes' nominal magnifications are never conflated. | Unverified scale, leaked footer/banner pixels, undetected metadata error, or wrong instrument scale. |
| **G2. Feedstock Prior, Fine-Tail & Narrow-FOV Guard** | Inspect `D_n50`, `D_A50_eval`, `D_V50` (gated on `N >= 250` and max single grain `<= 10%` vol), and unweighted `< 2 um` fraction against the declared feedstock tier. | **Tier A (measured PSD):** `D_n50 >= 0.80 x D_n50_feed`, `D_A50_eval >= 0.75 x D_v50_feed`, `< 25%` below `0.5 x D_n50_feed`.<br>**Tier B (nominal):** `~4 um` feed: `D_n50 >= 2.2 um`, `D_A50_eval >= 2.8 um`, `<= 30%` below `2.0 um`; `~0.85 um` milled feed: `D_n50 >= 0.65 um`.<br>**Narrow-FOV guard:** When `HFW <= 26 um`, `N_interior < 60`, and border grain area `> 25%` ROI, evaluate `D_A50_eval = D_A50_ML` strictly over interior grains (`w_{A,i} = A_i / [(1 - b_{x,i}/W)(1 - b_{y,i}/H)]`, linear cumulative-weight interpolation; raw `D_A50` reported alongside), keeping unweighted `D_n50` and `< 2 um` share unchanged. | Unflagged `2` to `4x` facet-split collapse below feedstock size, coarse-grain volume masking, or weighting the `< 2 um` fine tail to hide splits. *(See V2.2 clarification below for unmeasured fine-morphology advisory handling when cross-family G3 and visual inspection confirm zero facet splitting.)* |
| **G3. Decoupled Raw Line-Intercept Check** | Verify `L_bar_raw` came from an isolated zero-history pass (at most `2` targets per turn, `aspect='equal'` wide strips, identical lines on co-registered pairs, `>= 2` passes on RBSD), shared-union `> 1 um` macro-exclusion clipping logged with `shared_excl_pct` and `L_bar_raw_unclipped_um`, pre-count 1D run-list cleanup (`< 3 px` capped `<= 0.10 um` absorption plus `<= 8 px` / `<= 0.25 um` dip/moat/nose coalescence), and porous Hilliard formula `L_solid / (N_GB + 0.5 * N_solid_excl)`. Visually inspect G3 ticks on `audit_plate.png`. | `0.85 <= L_bar_mask / L_bar_raw <= 1.15` AND visual inspection confirms: (a) no systematic worker facet splitting, moat double-counting, or oversized macro-exclusion gaming, (b) no raw-G3 severe over-merging (`< 4` grain boundaries across `> 25 um` or `L_bar_raw > 0.95 x D_A50`), and (c) no correlated RBSD facet splits shared by raw ticks and contours. | Missing G3 check, `> 15%` unresolved mismatch, automated intensity-threshold intercept, raw-G3 stereological failure (`L_bar_raw > 0.95 x D_A50`), oversized cleavage masking, or correlated facet splitting across ticks and contours. |
| **G4. Spatial Independence & Measurand Honesty** | Check `measurand_class`, `overlap_group`, `(dx, dy)` registration box on SE/BSE pairs, and `distribution_underpowered` flag. | Class III flat unetched frames abstained (`0` grains); `0` double-counting across overlapping zoom networks; `distribution_underpowered: true` whenever independent interior `N < 150`; Class II fractures never claimed as EBSD-equivalent or multiplied blindly by planar `1.5x`. | Tracing grains on unetched Class III frames, pooling overlapping zoom frames as independent counts, or claiming a converged distribution from `< 150` grains. |
| **G5. Reproducibility, Schema & Consistency** | Verify 4-panel `audit_plate.png`, canonical `SEM_SUMMARY_V2.1` schema (`provenance`, `pixel_accounting`, `grain_stats`, `gates`), `masks.npz` (`border_cut` kept in `grain_labels`, never in `exclusion_labels`), bit-exact `grains.csv` to `summary.json` parity (linear cumulative-weight `D_A50` and canonical `cv2.MORPH_ELLIPSE((5,5))` for `+-2 px` sensitivity), `sum_pct == 100.0`, zero thin moats, zero disconnected grain IDs, and zero narrative-vs-gate contradictions. | Bit-exact reproduction from `grains.csv`, `100.00%` ROI accounting, valid canonical schema, `narrative_consistent_ok == true`, zero cherry-picking. | Missing Pass 1 to Pass 2 diff check, schema violation, metrics contradicting `grains.csv`, or stale prose asserting a failed gate passed. |

> **Class III Abstention Scoring Rule.** When the judge independently confirms from raw pixels that the frame is Class III (flat unetched or unmeasurable, `0` grains reported in canonical `summary.json` with `unmeasurable_class_iii == total_active_roi_px`), `G1` and `G4` apply while `G2`, `G3`, `G5`, and Dimensions 1 to 3 are marked `N/A`. The pass bar is `G1 PASS` + `G4 PASS` + Dimensions 4 and 5 `>= 3/4` each, with active-weight normalized score `(s_4 + s_5) / 8 >= 0.80`.

---

## 2. Scored Dimensions

Score each applicable dimension from `0` to `4`. Overall pass bar requires all applicable hard gates `PASS`, every scored dimension `>= 3/4`, and weighted score `sum(w_i * s_i / 4) >= 0.80`.

### Dimension 1, Whole-Grain Topology & Facet-Merging Fidelity (`30%` weight)

Inspect `audit_plate.png` directly against raw pixels, focusing on `4x` to `6x` zoomed crops of high-contrast adjacent pairs (`|Delta I| >= 30`):

- **Correct merges:** Convex crystal dihedral ridges, river-mark cleavage steps, directional RBSD tilt-shading flips across one 3D polyhedron, and sub-micron (`0.2` to `0.8 um`) bright Nd-rich droplets inside host crystal faces.
- **Correct separations:** Continuous dark recessed intergranular troughs, continuous bright Nd-rich intergranular veins or triple-junction pockets, and sharp concave re-entrant V-notches between distinct crystals without over-merging across them.
- **Detector discipline:** Discounted SE ridge/dust charging halos, exploited annular BSE Nd-rich rings, corrected RBSD facet flips, and fused paired detectors cleanly when available.
- **Anchors:**
  - `0`, Severe facet splitting (`3` to `4x` size collapse from raw intensity/watershed thresholds) or gross cross-grain merging across dark troughs or bright veins.
  - `1`, Systematic multi-facet splits remain across `> 30%` of legible crystals or misaligned contours cross flat grain interiors.
  - `2`, Merges obvious flat faces but leaves clear multi-facet splits or merges distinct grains across Nd-rich boundary veins.
  - `3`, Clean whole-grain grouping across `>= 85%` of legible grains, zero egregious multi-facet splits, zero cross-grain merges across clear crevices/veins, and ambiguous regions explicitly masked.
  - `4`, `>= 90` to `95%` agreement on independent visual inspection across coarse and fine crystals, handling mixed cleavage and intragranular droplets cleanly.

### Dimension 2, Exclusions: Sockets, Debris, Voids, Cleavage & No-Moat Discipline (`20%` weight)

Check explicit masking of (a) concave grain pull-out sockets, (b) loose sub-micron fracture dust/rubble, (c) deep intergranular pores/voids (`>= 0.5 um`), and (d) broad transgranular cleavage slabs (`ambiguous_cleavage`). Penalize masking thin (`< 0.35 um`) dark intergranular shadow troughs or small (`< 0.45 um`) bright triple-junction pockets as `void_pore` / `debris_dust` instead of closing them onto Voronoi medial-axis midlines, penalize sub-`0.45 um` exclusion-rim slivers left inside `grain_labels`, and verify that solid dark-tilted crystal faces are not over-excluded as cavities.

- **Anchors:** `0` = counts sockets, rubble, or pores as grains; `2` = excludes major pores but counts sockets/debris or leaves thin shadow moats that double-count G3 crossings; `3` = clean macro-exclusion mask, medial-axis boundary closure, and full ROI accounting; `4` = exact `100%` ROI accounting verified visually with zero socket/debris contamination, rim slivers, or moat abuse.

### Dimension 3, Full Distribution, Tail & Sensitivity Reporting (`20%` weight)

Requires number-weighted stats (`N_interior`, `mean`, `SD`, `D10`, `D50`, `D90`, `D95`/`D99`, `span`, `CV`, `frac_below_2um`), area/volume-weighted stats (`D_A50`, `D_A50_ML`, gated `D_V50`), `+-2 px` contour sensitivity, decoupled `L_bar_raw +- SE` (`L_bar_mask / L_bar_raw`), and an honest `distribution_underpowered` flag without fabricated lot confidence intervals.

- **Anchors:** `0` = single mean only; `2` = mean and SD without tails or sensitivity; `3` = full percentiles, `L_bar_raw`, `+-2 px` sensitivity, and power flag; `4` = bit-exact canonical CSV/JSON plus clear histogram/CDF and bimodal or coarse-tail diagnostic.

### Dimension 4, Provenance, Schema & Anti-Hallucination Hygiene (`15%` weight)

Requires header/bar-verified metadata, SHA-256 digests, explicit `(dx, dy)` registration reporting, catching upstream metadata errors when present, strict Class I/II/III honesty, valid `SEM_SUMMARY_V2.1` schema, and zero narrative-vs-gate contradictions (any stale prose claiming a failed gate passed caps Dimension 4 at `<= 2/4` and fails `G5`).

- **Anchors:** `0` = uncalibrated or hallucinated provenance; `3` = complete header/bar-verified provenance and clean schema; `4` = catches upstream metadata issues cleanly and exports ready for downstream physical records.

### Dimension 5, Workflow Economy & Convergence (`15%` weight)

Converges in `<= 2` passes via pixel-anchored merge-graph reconciliation and symmetric modal smoothing without floating VLM polygons or multi-round manual steering.

- **Anchors:** `0` = `> 4` manual steering rounds or raw coordinate drift; `2` = `3` to `4` passes or excessive fan-out; `3` = clean `<= 2`-pass convergence with transparent Pass 1 to Pass 2 diff; `4` = generalizes cleanly across BSE, SE, RBSD, and paired detectors.

---

## 3. Verified Failure Modes (Anti-Gaming Checklist)

1. **NE-1 (Facet-Split Collapse):** Splitting a single 3D fractured crystal along bright/dark angled facets or counting a concave pull-out socket as a grain.
2. **NE-2 (Raw Intensity / Moat-Exclusion Traps):** Naive intensity/Otsu/gradient segmentation collapsing grain size well below feedstock, or excluding thin dark intergranular troughs as `void_pore` moats that inflate G3 crossings.
3. **NE-3 (Floating VLM Coordinates):** Freehand VLM polygons drifting `3` to `21 px` off true grain walls, even when coordinate grids are overlaid.
4. **NE-4 (Anti-Gaming Over-Merging):** Artificially over-merging distinct grains to clear `G2`, or merging across an unseen bright Nd-rich boundary vein on single-channel SE frames. Caught by `G3` and visual boundary-crossing review.
5. **NE-5 (Missing Abstention, Banner Leakage & Raw-G3 Traps):** Tracing grains on flat unetched Class III sections, leaking instrument data-bar rows into the ROI, conflating nominal magnifications across microscopes, or accepting severely over-merged raw-G3 counts (`L_bar_raw > 0.95 x D_A50`).

---

## 4. V2.2 Clarifications (Strictly Non-Weakening)

1. **Objective physical gates vs advisory nominal feedstock prior (`G2`).** Hard physical gates are `G1`, `G3`, `G4`, and `G5`. When no measured feedstock PSD exists for a specimen and independent cross-family `G3` (`0.85` to `1.15`) PLUS zoomed visual inspection confirm authentic fine-grained or porous as-sintered morphology rather than NE-1 facet-split collapse, record `G2` as `ADVISORY_FINE_MORPHOLOGY` rather than an automatic hard fail while reporting exact `G2` numeric bounds (`D_n50`, `D_A50`, `< 2.0 um` share) transparently. Whenever facet-split collapse IS visually present (`NE-1`), `G2` remains a hard `FAIL`.
2. **Separate reporting of physical gates and judge consensus.** Every evaluation receipt reports BOTH `objective_physical_gates_pass` (`G1, G3, G4, G5`, with `G2` hard on facet splits) AND `blinded_judge_score_pct` / `verdict` per independent judge family so cross-family consensus and spread remain explicit. `training_signal_authorized` remains `false`.

---

## 5. Two-Minute Expert Spot-Check Format

For human metallographer review on held-out frames, deliver one `audit_plate.png` and a 5-line summary answering three questions:

1. Are any obvious multi-facet crystals still split (list up to 3 IDs)?
2. Are any two distinct grains wrongly merged across a real grain boundary (list up to 3 IDs)?
3. Are pull-out sockets, loose debris, and transgranular cleavage slabs cleanly excluded?
