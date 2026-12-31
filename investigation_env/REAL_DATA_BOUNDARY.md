# Real Data Boundary

The three public `real/` tasks use only the campaign files committed in `data/` and `validation/mpms3/`. The outcomes are public, so a model may have seen them.

To check a finished `real/forecast-transfer` run, pass the folder that holds its `forecasts.csv`. The audit rejects missing, extra or duplicate rows, then reports coverage and mean signed error for each quantity.

```bash
python -m investigation_env.transfer_audit path/to/outputs
```

The 18 values come from two specimens, so a pass does not establish coverage in general. `S-850-01` and `S-850-02` also appear in the [real SEM split](../sem_env/REAL_DATA_BOUNDARY.md).

### Recheck the archived Direct forecast

This is a host control using a known answer. It earns 1.0 on the historical transfer task, yet all six remanence medians are high by an average of 0.543 kG. Only three of the six nominal 90% intervals cover remanence. The coercivity and energy product intervals each cover six of six. Each group of six still represents two specimens.

```bash
python - <<'PYTHON'
from pathlib import Path
from tempfile import TemporaryDirectory
from investigation_env.real import stage_real_forecast_transfer
from investigation_env.oracles import run_oracle
from investigation_env.transfer_audit import audit

with TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "inputs").mkdir()
    _, truth = stage_real_forecast_transfer(work / "inputs")
    run_oracle(truth["task"], work, truth)
    print(audit(work / "outputs"))
PYTHON
```

## Rules

1. Reserve `real_eval` for historical checks. Keep training and development on disjoint synthetic seeds. External Style C counts as held out only if prior access is excluded.
2. Keep `real_eval` isolated from synthetic presets (`--tasks all` and `--tasks core` exclude `real/`; log real runs separately).
3. Report the three `real/` checks individually rather than pooling them as independent trials (all three come from one two-specimen MPMS-3 campaign, `S-850-01` and `S-850-02`).
4. Keep private regression bundles outside git. `investigation_env/traces.py package` defaults to `--visibility sealed` and refuses any path inside a git repository (pass `--out-dir` or set `INVESTIGATION_ENV_SEALED_BUNDLES_DIR` to an outside path). `--visibility public` enforces `viewer_pipeline/firewall.py` and hygiene checks.

## Split

| Split | Entry | Source | Use |
|---|---|---|---|
| `real_plumbing` | `stage_real_plumbing_dg11` (`pytest`) | `data/curves/dg11_3_300k_descending.csv` | Real-file parser and I/O plumbing |
| `real_eval` | `real/adjudicate-loops` | `data/raw/mpms3/*.dat` + `data/predictions.csv` | Reconstruction of the historical verdict using a density proxy and sensitivity range |
| `real_eval` | `real/diagnose-anomaly` | `Sample7_MvH_293K_1s_halfmm.dat` + unpatched parser | Root-cause diagnosis reproducing `validation/mpms3/ingest_parser_patch_dec10.diff` |
| `real_eval` | `real/forecast-transfer` | `data/{specimens,density,magnetics}.csv` vs `validation/mpms3/scorecard.json` | 18-target post-anneal interval forecasting |

## Allow-List Staging

[`real.py`](real.py) stages every real file through a strict allow-list.

- `.dat` loops keep only `SAMPLE_MASS` and numeric sweep columns under opaque filenames (`loop_01.dat` to `loop_06.dat`, `raw_anomalous_loop.dat`), stripping comments, timestamps, sample names, and serial numbers.
- Tabular inputs strip `outcome_status`, `prediction_id`, `notes`, `ideal_cylinder_*`, and all target magnetic rows (`S-850-01` and `S-850-02` staged as `TARGET-1` and `TARGET-2`).
- `real/diagnose-anomaly` stages the unpatched extraction routine with zero bug hints or synthetic labs.

## External Sealed Campaigns

[`sealed.py`](sealed.py) defines a manifest-driven `sealed/<campaign_id>` ingest boundary for held-out experimental campaigns kept outside git.

- Set `INVESTIGATION_ENV_SEALED_REAL_DIR` to an external directory outside any git repository. When unset, `load_sealed_campaigns()` returns `UNAVAILABLE` and never falls back to synthetic data.
- Each campaign directory supplies a `manifest.json` declaring pre-registered SHA-256 digests (`split_sha256`), typed CSV column schemas (`id`, `float`, `int`, `enum`, `relative_time_s`), an external ID salt, and a deterministic grader (`interval_forecast` or `scalar_prediction`).
- `stage_sealed_campaign()` verifies source and truth digests before writing a fresh workspace. It rebuilds CSVs from declared typed fields, rejects unknown columns, remaps raw IDs and leaves the originals, manifest and answer key on the host.
- Select a manifest by its exact ID with `InvestigationEnv(task="sealed/<campaign_id>", seed=0)`. A missing mount or ID raises an error. Seeds do not generate new evidence. Sealed IDs are absent from the public catalog, presets, model sweeps and training defaults. [`traces.py`](traces.py) blocks replay packaging.
- Use Docker for participants. Local sealed episodes expose only file tools for trusted scripts. `grade()` ends tool access and stops the container before reading the final regular file and scoring once. Keep workspaces, snapshots and host logs outside Git. Save each snapshot to a new or empty directory. Never provide participants the host environment, score history or fixture code.

### Independent prediction and release

1. The evidence holder fixes the question, system and specimen or lot, channel, units, calibration status, time origin, target row, acceptable uncertainty, tolerance, exclusions and scoring version. Preserve raw records and their digests separately. Split whole specimens or campaigns before choosing views. Reject ambiguous matches and failed channels before scoring.
2. For an **already recorded, unreleased** run, the holder stages the sealed campaign. The participant can revise its work until submission. Keep alternative explanations and a discriminating follow-up in `outputs/analysis.md`. The host calls `env.snapshot_outputs(fresh_directory)` before grading. Verify all required files were copied. An independent custodian retains the manifest and output digests with a time of receipt before releasing any outcome. A local hash alone cannot establish chronology.
3. From a second clean directory call `_, truth = stage_sealed_campaign(campaign_dir, work_dir)`. Independently check the target against the raw recording and the hashes against the custodian’s copy. Run `grade_sealed_campaign(frozen_directory, truth)` on those exact outputs. Keep the signed error, uncertainty, score and any miss with the original submission. If the identity or timing fails, retain the record as invalid. A correction starts a new forecast.
4. For a **future measurement**, the sealed loader needs a truth file and cannot start an unmeasured campaign. Freeze the plan, visible inputs, prediction and alternative explanations with the holder before acquisition. Use Factory Zero’s original capture and comparison procedure for the measurement. After acquisition the holder can build a sealed record for independent reconstruction. Use the precommitted query mapping. Preserve the original submission and document any conversion. A later replay cannot backdate the commitment.

The [release test](tests/test_sealed_env.py) rehearses a match, a miss and a mismatched observation with synthetic records. Its scripted holder and local receipt demonstrate mechanics only. For a real comparison the holder must be independent of the investigator.

### Observations at a fixed decision time

By default, each `relative_time_s` column starts at its own minimum. For recordings on the same clock, set the manifest's `time_origin_s` to the shared source timestamp in seconds. Set `observation_cutoff_s` to the last **elapsed** second available to the participant, inclusive. The cutoff requires an origin and at least one `relative_time_s` field per file. Staging excludes a row if any such timestamp exceeds the deadline, before formatting. With a cutoff, staged float values retain their input precision up to a round trip through a Python float. Use availability times, including the issue time for a query. Keep the forecast time in the prompt.

Use distinct truth columns and one value per query. Scalar grading retains the original decimal reference at the tolerance boundary. Choose tolerances that round-trip through the manifest’s float fields or the campaign will be rejected.

The campaign author must verify the clock, the time each field became available, the target row and the prompt. Digests bind the declared bytes. They cannot establish that an earlier row excludes retrospective information.

[`test_sealed_env.py`](tests/test_sealed_env.py) generates a synthetic printer campaign outside Git. A probe occurs at zero and temperature recording starts at 13.647 s. The single query issued at 20 s asks for the printer-reported bed temperature at exactly 45 s. Submit `outputs/predictions.json` as `{"predictions":{"<opaque ID from query.csv>": <number in °C>}}`. The only prediction must be finite and within 0.25 °C inclusive, with zero relative tolerance. The scripted checks establish staging and scoring behavior only.

```bash
python -m pytest -q investigation_env/tests/test_sealed*.py --basetemp "$(mktemp -d /var/tmp/sealed.XXXXXXXX)/tests"
```
