# Real Micrograph Boundary

Real micrographs are sourced exclusively from the public release `Dynamical-Systems/magnet-benchmarks-sem` (`v1.1.0`, CC BY 4.0) indexed in `releases/sem/manifest.json` and `sem_env/real_metadata.json`.

## Hard boundaries

1. Never train on real micrographs. Synthetic styles `A` and `B` serve training and development, while real micrographs are reserved strictly for transfer verification and environment plumbing checks.
2. Never include excluded records. `sem_env/eval_real.py` reads `releases/sem/manifest.json` at runtime and enforces a SHA-256 and image-ID deny-list covering all 16 excluded manifest items (1 non-SEM optical image and 15 held historical frames).
3. Enforce specimen-level split integrity. The 154 public SEM frames partition cleanly into two disjoint specimen sets with zero crossing `overlap_group` clusters and zero crossing `registered_pair_id` pairs.

## Specimen partition

| Split | Count | Specimens | Allowed use |
|---|---|---|---|
| `real_plumbing` | 60 | `S-850-02`, `S-800-01`, `S-750-01` | Image loading, data-bar parser checks, and container I/O plumbing |
| `real_eval` | 94 | `S-850-01`, `S-800-02`, `S-800-03`, `S-750-02`, `S-750-03`, `POWDER-BM350` | Final out-of-domain transfer evaluation |

Within `real_eval`, confirmed `surface_prep` rows cover 37 fracture frames, 18 relief backscatter fracture frames, 16 dispersed powder frames, and 1 verified flat unetched control (`SEM-065-NdFeB_850C_Sample7_05`). The remaining 22 rows have blank `surface_prep` fields and are omitted from deterministic triage scoring.

## Opaque staging

Whenever `eval_real.py` places a real image into `/work/inputs/`, it decodes the pixels and re-encodes a fresh 8-bit grayscale PNG under an opaque hex filename (`frame_<12hex>.png`). All PNG text metadata, TIFF tags, specimen names, temperatures, and detector hints are stripped from filenames and headers so agents must read the burned-in data bar and image texture directly.

## Deterministic transfer checks

Real micrographs carry no dense ground-truth pixel masks, so real-transfer scores measure physical self-consistency rather than pixel-level accuracy and must always be reported separately from synthetic scores. `audit_real_transfer_outputs` and `grade_real_specimen_two_field` verify objective checks deterministically.

- Calibration accuracy within 2 percent of the manifest `pixel_size_nm`
- Zero traced grains and clean abstention on `SEM-065-NdFeB_850C_Sample7_05`
- Exact active-ROI shape matching `active_height_px` and `image_width_px` with 100 percent pixel accounting
- Zero thin carved moats, 4-connectivity (no major disconnected fragments), and non-periodic segmentation (`FFT ratio < 500`)
- Non-degenerate grain coverage (`N_interior >= 5`, no single grain exceeding 50% of active area, grain coverage `>= 40%`) and detector-aware boundary anchoring (`boundary_edge_contrast > 1.12` using dark-groove black-hat on SE and black-hat or bright-ridge top-hat on BSE, RBSD, and CBS without Sobel gradient bias)
- Rubric G2 fine-tail bounds on annealed stages (`D_n50 >= 2.2 um`, `D_A50_eval >= 2.8 um`, `frac_below_2um <= 0.30`), Rubric G5 bundle completeness and summary/CSV parity within 2.5 percent (`distribution_underpowered == (N_interior < 150)`), and a `4.16 um` coarse over-merge ceiling
- Cross-magnification `D_A50_reported_um` consistency within 35 percent across the frozen 19-pair `REAL_EVAL_TWO_FIELD_PAIRS_V1` table (`1.9x` to `3.3x` zoom, `17 um <= narrow HFW`, `wide HFW <= 120 um`), gated on passing all frame checks above and verified against `specimen_summary.json` parity
