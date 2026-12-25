# SEM Microscopy Release (`releases/sem/`)

The image files behind [`data/images.csv`](../../data/images.csv) are kept outside Git and distributed under **CC BY 4.0** on [Hugging Face](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) and in GitHub Release [`v1.1.0`](https://github.com/Dynamical-Systems-Research/magnet-benchmarks/releases/tag/v1.1.0).

[Back to repository root](../../README.md) | [Hugging Face dataset](https://huggingface.co/datasets/Dynamical-Systems/magnet-benchmarks-sem) | [SEM grain-mapping skill](../../skills/sem-grain-mapping/SKILL.md) | [Evaluation rubric](../../skills/sem-grain-mapping/RUBRIC.md)

## What Is Included

- **155 campaign images (released under CC BY 4.0).** 154 scanning electron micrographs and 1 macroscopic optical photograph from our sintered NdFeB campaign, plus 154 metadata-sanitized native TIFF acquisitions.
- **15 historical images (`HIST-A` through `HIST-E`, held).** Listed in `data/images.csv` and `manifest.json` for catalog completeness, but withheld pending partner publication and excluded from all archives and Hugging Face rows.

## Get the Images

### Load from Hugging Face

```python
from datasets import load_dataset

ds = load_dataset("Dynamical-Systems/magnet-benchmarks-sem", revision="v1.1.0", split="train")
```

### Download and Verify GitHub Release Archives

`magnet_benchmarks/sem_release.py` uses only the Python standard library. Run it from a repository checkout and place downloads outside the Git tree.

```bash
# Download and verify the image archive (add --tiff for native TIFFs, --source huggingface for the mirror)
python -m magnet_benchmarks.sem_release fetch --dest ../magnet-benchmarks-sem

# Verify an archive already on disk
python -m magnet_benchmarks.sem_release verify ../magnet-benchmarks-sem/magnet-benchmarks-sem-v1.1.0-images.tar

# Verify, then extract into images/<image_id>.<ext>
python -m magnet_benchmarks.sem_release extract ../magnet-benchmarks-sem/magnet-benchmarks-sem-v1.1.0-images.tar --dest ../magnet-benchmarks-sem/files
```

## Manifest Overview (`manifest.json`)

[`manifest.json`](manifest.json) joins every row of [`data/images.csv`](../../data/images.csv) on `image_id` and records each file's modality, availability (`released` or `held`), permitted channels, archive membership, native TIFF provenance, and checksums. It contains no local paths or operator metadata.

<details>
<summary>Verification checks and offline testing</summary>

Before writing any file to disk, `magnet_benchmarks.sem_release` checks the following.

1. Archive byte size and SHA-256 digest match `manifest.json`.
2. Every tar header is screened against absolute paths, `..` traversal, symlinks, hard links, device files, duplicates, held items, unexpected members, and size mismatches.
3. Every member is streamed and hashed against `manifest.json`, which must join `data/images.csv` row for row on `image_id`, `sha256`, `specimen_id`, and `stage`.
4. Each item's permitted-use flags authorize the requested channel (`original_download` for images, `native_tiff_redistribution` for TIFFs, and `dataset_redistribution` when pulling from Hugging Face).

To run the test suite offline against local release archives, set `MAGNET_SEM_STAGED_DIR` to the archive directory and run `pytest tests/test_sem_release.py` (or pass `--allow-staged DIR` to `fetch` and `extract` when testing local builds).

</details>

## Attribution

Campaign images were collected jointly with Rensselaer Polytechnic Institute (Ziyi Wu, Nicolas Fox, Saurabh Sharma, and Jie Lian).

## License

Apache License 2.0 covers the code and manifest helper in this repository. CC BY 4.0 covers the released microscopy images and native TIFFs.
