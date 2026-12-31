# Validation (`validation/`)

Pre-registered blind MPMS-3 scoring protocol, audited parser diff, scorecard, and December 2026 simulation tables backing the [preprint](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification).

[Root](../README.md) | [Data](../data/README.md) | [SEM Release](../releases/sem/README.md)

## Blind Magnetometry (`mpms3/`)

Forecasts were frozen at tag `pre-cornell-freeze-20261128` and scoring rules on December 5, 2026 before compacts `#7` and `#8` were measured on December 10, 2026.

| File | Contents |
|---|---|
| `PRE_REGISTERED_VERDICT_TEMPLATES.md` | Frozen scoring rules, `#7` density safeguard, and four verdict templates |
| `FROZEN_PROTOCOL_SHA256.txt` | Pre-measurement SHA-256 digests for parser, templates, and frozen `data/predictions.csv` |
| `ingest.py` | Maintained MPMS-3 extraction and scoring CLI. The frozen digest covers the pre-release executed parser, so reverse-applying the diff to this file does not reproduce it |
| `ingest_parser_patch_dec10.diff` | Audited parser diff adding `Measure Status = 1`, `SQUID Status = 0`, and initial descending-branch slicing |
| `scorecard.json` | Blind scorecard across all six loops (`Direct` 0.28 kOe Hci MAE, 0.31 MGOe BHmax MAE; `Delta_LPD` spans `+0.78` to `+2.07` across `#7` density sensitivity, leaving model selection inconclusive) |

```bash
set -eu
out=$(mktemp -d)
git show pre-cornell-freeze-20261128:data/predictions.csv > "$out/predictions.csv"
(cd data/raw/mpms3 && sha256sum -c SHA256SUMS.txt)
grep '  data/predictions.csv ' validation/mpms3/FROZEN_PROTOCOL_SHA256.txt | cut -c1-64 | sed 's/$/  predictions.csv/' > "$out/digest"
(cd "$out" && sha256sum -c digest)
(cd validation/mpms3 && grep "  PRE_REGISTERED_VERDICT_TEMPLATES.md$" FROZEN_PROTOCOL_SHA256.txt | sha256sum -c -)

# Synthetic four-outcome self-test
python validation/mpms3/ingest.py --self-test --out-dir "$out/check"

# Reproduce the blind six-loop scorecard (verdict=neither_favored, Delta_LPD=+2.03)
D=data/raw/mpms3
python validation/mpms3/ingest.py --predictions "$out/predictions.csv" --out-dir "$out/score" \
  --dat $D/Sample7_MvH_293K_1s_halfmm.dat --specimen S-850-01 --temp-c 20 \
  --dat $D/Sample7_MvH_363K_1s_halfmm.dat --specimen S-850-01 --temp-c 90 \
  --dat $D/Sample7_MvH_378K_1s_halfmm.dat --specimen S-850-01 --temp-c 105 \
  --dat $D/Sample8_MvH_293K.dat --specimen S-850-02 --temp-c 20 \
  --dat $D/Sample8_MvH_363K.dat --specimen S-850-02 --temp-c 90 \
  --dat $D/Sample8_MvH_378K.dat --specimen S-850-02 --temp-c 105
cmp "$out/score/scorecard.json" validation/mpms3/scorecard.json
```

The checkout’s annotated predictions table gives the same verdict. The tag binds the original bytes.

### Reproduce the parser correction

An independent recovery found the executed December 10 parser. Reversing the published patch restored the exact pre-measurement SHA-256 in `FROZEN_PROTOCOL_SHA256.txt`. The patch’s two Git blob IDs match both recovered files. The portable v1.0.0 versions differ from those files only in the two default directory assignments on lines 39 and 40. The original paths remain private.

The following check uses the existing public tag, GNU patch and the output directory from the preceding commands. It leaves the checked-out sources and the original scorecard unchanged.

```bash
git show v1.0.0:validation/cornell/ingest_cornell_mpms3.py > "$out/portable.py"
patch --batch --fuzz=0 -R -o "$out/before.py" "$out/portable.py" < validation/mpms3/ingest_parser_patch_dec10.diff
(cd "$out" && sha256sum -c - <<'SUMS'
0c21c4927158a7b55b5a4d3328c67fcb8655ac44db5a18904c328ba248a470cd  before.py
bae3c9fd2d2d52c76d88f2ccb56d8f59f4934d47848a81170c89b9ec67f84170  portable.py
SUMS
)
patch --batch --fuzz=0 -o "$out/after.py" "$out/before.py" < validation/mpms3/ingest_parser_patch_dec10.diff
cmp "$out/after.py" "$out/portable.py"
```

Running the pre-patch parser on the six loops produces a spurious 48.630 kOe for compact #7 at 293 K and a bench-nuisance verdict. Status filtering and the initial descending branch give 8.813 kOe. All five other coercivity values are unchanged. [The regression test](../tests/test_mpms3.py) checks both outcomes if the historical tag is available. The public check establishes numerical reproduction. Byte verification of the original source requires the private copy.

Neither compact had a measured density after its final anneal. The calculation uses a density sensitivity range for #7 and the earlier post-900 °C measurement of 7.58 g/cm³ as a proxy for #8. Count two specimens in one campaign.

## Simulation Tables (`december_analysis/`)

| File | Contents |
|---|---|
| `stage_progression_4um_20261204.csv` | Stage medians and 90% intervals for the 4 um route (`-0.49 kG` Direct vs `+0.55 kG` Linked across 900 C anneal) |
| `postfreeze_crossed_matrix_20261205.csv` | 472-row matrix across 208 manufacturing schedules (800 C separation vs 850 C convergence) |
| `unrun_route_stress_test_20261205.csv` | 4,000-draw stress test for an untested 825 C dwell extension (`5` to `10 min`) |
| `rq3_grain_survival_20261205.csv` | Fine-grain survival across four competing grain-growth models for 2 um feedstock |
| `rq3_ndox_crossover_20261205.csv` | Conditional Nd2O3 grain-boundary wetting oxygen ceilings across 4 to 1 um |
| `rq4_planning_accounting_20261205.csv` | Prospective pre-validation planning comparison (`8` vs `21` additional compacts) |
| `rq2_variance_budget_20261205.csv` | Paired 300 K variance decomposition across the 900 C anneal |
