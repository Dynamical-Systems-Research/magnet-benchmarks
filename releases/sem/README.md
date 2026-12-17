# SEM Microscopy Release (`releases/sem/`)

The image files behind [`data/images.csv`](../../data/images.csv) are not stored in Git. They are distributed under CC BY 4.0 in GitHub Release `v1.1.0` of this repository and on Hugging Face at `Dynamical-Systems/magnet-benchmarks-sem`.

- **Campaign images (155).** 154 SEM micrographs and one macroscopic optical photograph, in the images archive. A separate archive holds the native TIFF acquisitions of the 154 SEM micrographs.
- **Historical images (15, `HIST-A` through `HIST-E`).** Held (`held_reason` `held_pending_jmmm`). They stay listed in the manifest with their existing digests and metadata but are never placed in an archive, a Hugging Face row or a derivative.

## `manifest.json`

One deterministic JSON file (schema 1), keyed by `image_id` and serialized with `json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False)` plus a trailing newline, images sorted by `image_id`. It carries no local paths and no operator or administrative metadata.

- **Per archive.** Name, kind, byte count, SHA-256, member count, availability, and the GitHub and Hugging Face download URLs.
- **Per image.** One entry for every row of `data/images.csv`, with the same `sha256`, `specimen_id` and `stage`, plus collection, modality, availability, `held_reason`, `permitted_uses`, format, the archive member and digest of the distributed file (`is_original` is true only when those bytes hash to `sha256`), native TIFF provenance where one exists (`null` for the optical photograph and the historical items), and the Hugging Face row.
- **Pending entries.** While an archive is still being built its entry has an empty `sha256` and `0` for `bytes` and `members`, and the per-image digests, sizes and TIFF fields that depend on it may also be empty, `0` or `null`. Pending archives cannot be fetched or verified.

### Availability

| `availability` | Meaning |
|---|---|
| `staged` | Packaged in an archive, not public |
| `held` | Withheld, with a `held_reason`, and kept out of every archive and Hugging Face row |
| `released` | Public, set only after the publication is verified |
| `excluded` | Not part of any public output |

`release_status` stays `staged` until the publication is verified.

### Permitted uses

Each image carries `permitted_uses` with `web_display`, `original_download`, `dataset_redistribution` and `native_tiff_redistribution`, each `true`, `false` or `"pending"`. Only `true` lets an item into that channel.

### License

The repository's Apache-2.0 license covers code. The released microscopy images and sanitized native TIFFs are licensed under CC BY 4.0 (`CC-BY-4.0` in `manifest.json`).

## Fetch and Verify

`magnet_benchmarks/sem_release.py` uses only the Python standard library. Run it from a checkout so it finds `releases/sem/manifest.json` and `data/images.csv`, or pass `--manifest` and `--images-csv`. Keep downloads outside the Git tree.

```bash
# Download the image archive and verify it (add --tiff for native TIFFs, --source huggingface for the mirror)
python -m magnet_benchmarks.sem_release fetch --dest ../magnet-benchmarks-sem

# Check an archive you already have
python -m magnet_benchmarks.sem_release verify ../magnet-benchmarks-sem/magnet-benchmarks-sem-v1.1.0-images.tar

# Verify, then extract into images/<image_id>.<ext>
python -m magnet_benchmarks.sem_release extract ../magnet-benchmarks-sem/magnet-benchmarks-sem-v1.1.0-images.tar --dest ../magnet-benchmarks-sem/files
```

`fetch` refuses while `release_status` is not `released`. `fetch --allow-staged DIR` copies the archives from a local directory of staged assets instead of downloading, so every check can run offline before publication, and `extract --allow-staged` does the same for extraction. Under `--allow-staged` a `"pending"` use passes, while `false` never does.

Every check runs before anything is written.

1. The archive's byte count and SHA-256 must match the manifest.
2. Every tar header is screened. Absolute paths, `..` components, symlinks, hard links, device files, FIFOs, duplicate entries, held items and anything the manifest does not place in that archive are rejected, as are missing members and size mismatches.
3. Every member is hashed as a stream and compared with the manifest, and the manifest must join `data/images.csv` row for row on `image_id`, `sha256`, `specimen_id` and `stage`.
4. Each item's relevant use must be permitted, `original_download` for images and `native_tiff_redistribution` for TIFFs, plus `dataset_redistribution` when fetching from the Hugging Face mirror.

To check an archive by hand, compare `sha256sum` of the file with that archive's `sha256` in `manifest.json`.

[`tests/test_sem_release.py`](../../tests/test_sem_release.py) checks the manifest contract and runs the helper against small synthetic archives. Set `MAGNET_SEM_STAGED_DIR` to a directory of staged assets to also verify the real archives end to end.
