"""SEM companion release: manifest contract, archive verification and the opt-in staged check.

Synthetic archives are built in a temporary directory, so these tests stay fast and offline.
Set MAGNET_SEM_STAGED_DIR to a directory of staged release assets to also run the end-to-end
check against the real archives.
"""

from __future__ import annotations

import copy
import csv
import getpass
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from magnet_benchmarks import sem_release as sr
from viewer_pipeline.firewall import HYGIENE_PATTERNS, check_tree

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "releases" / "sem" / "manifest.json"
IMAGES_CSV = ROOT / "data" / "images.csv"
STAGED_DIR = os.environ.get("MAGNET_SEM_STAGED_DIR")
HISTORICAL_SPECIMENS = {"HIST-A", "HIST-B", "HIST-C", "HIST-D", "HIST-E"}
HELD_REASON = "held_pending_jmmm"
GH = "Dynamical-Systems-Research/magnet-benchmarks"
HF = "Dynamical-Systems/magnet-benchmarks-sem"
IMG_TAR = "magnet-benchmarks-sem-v1.1.0-images.tar"
TIFF_TAR = "magnet-benchmarks-sem-v1.1.0-native-tiff.tar"
CSV_HEADER = ["image_id", "sha256", "specimen_id", "stage", "instrument", "detector", "voltage_kV",
              "hfw_um", "magnification_x", "surface_prep", "summary"]


def _csv_rows(path: Path = IMAGES_CSV) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


# (a) The committed manifest ---------------------------------------------------------------------


def test_manifest_conforms_to_schema_and_serialization() -> None:
    manifest = sr.load_manifest(MANIFEST)  # raises ReleaseError on any departure from schema 1
    assert MANIFEST.read_text(encoding="utf-8") == sr.canonical_json(manifest)
    ids = [img["image_id"] for img in manifest["images"]]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    assert manifest["schema_version"] == 1 and manifest["dataset"] == "magnet-benchmarks-sem"
    assert manifest["source_table"] == {"path": "data/images.csv", "rows": 170}
    assert (manifest["hf_repo"], manifest["github_repo"]) == (HF, GH)
    states = [a["availability"] for a in manifest["archives"]]
    states += [img["availability"] for img in manifest["images"]]
    states += [img["native_tiff"]["availability"] for img in manifest["images"] if img["native_tiff"]]
    if manifest["release_status"] != "released":
        assert "released" not in states
    if manifest["license"] is None:
        assert manifest["release_status"] != "released"


def test_manifest_joins_every_images_csv_row() -> None:
    manifest = sr.load_manifest(MANIFEST)
    rows = _csv_rows()
    listed = {img["image_id"]: img for img in manifest["images"]}
    assert len(rows) == len(listed) == len(manifest["images"]) == 170
    assert {r["image_id"]: r["sha256"] for r in rows} == {i: img["sha256"] for i, img in listed.items()}
    assert all((listed[r["image_id"]]["specimen_id"], listed[r["image_id"]]["stage"]) == (r["specimen_id"], r["stage"]) for r in rows)
    sr.check_against_images_csv(manifest, IMAGES_CSV)


def test_manifest_collections_holds_and_archive_placement() -> None:
    manifest = sr.load_manifest(MANIFEST)
    rows = {r["image_id"]: r for r in _csv_rows()}
    images = manifest["images"]
    assert Counter(img["collection"] for img in images) == {"campaign": 155, "historical": 15}
    assert Counter((img["collection"], img["modality"]) for img in images) == {
        ("campaign", "sem"): 154, ("campaign", "optical"): 1, ("historical", "sem"): 15}
    campaign_state = "released" if manifest["release_status"] == "released" else "staged"
    for img in images:
        row = rows[img["image_id"]]
        assert (img["collection"] == "historical") == (row["instrument"] == "historical")
        assert (img["modality"] == "optical") == (row["detector"] == "optical_photo")
        if img["collection"] == "historical":
            assert img["specimen_id"] in HISTORICAL_SPECIMENS
            assert (img["availability"], img["held_reason"]) == ("held", HELD_REASON)
            assert img["distributed"] is None and img["native_tiff"] is None and img["hf"] is None
        else:
            assert (img["availability"], img["held_reason"]) == (campaign_state, None)
            assert img["distributed"] is not None
            assert (img["native_tiff"] is not None) == (img["modality"] == "sem")
    placed = {m.image_id for members in sr.expected_members(manifest).values() for m in members.values()}
    assert placed == {img["image_id"] for img in images if img["collection"] == "campaign"}


def test_manifest_has_no_local_paths_user_names_or_emails() -> None:
    text = MANIFEST.read_text(encoding="utf-8")
    for label, pattern in HYGIENE_PATTERNS:
        assert not re.search(pattern, text), f"manifest matched {label}"
    names = {Path.home().name, os.environ.get("USER", ""), os.environ.get("LOGNAME", "")}
    try:
        names.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    for name in names:
        assert len(name) < 4 or name.lower() not in text.lower(), "manifest contains the local user name"
    for value in _strings(json.loads(text)):
        assert "@" not in value and "\\" not in value and not value.startswith(("/", "~", "file:")), value
        assert "://" not in value or value.startswith("https://"), value
    check_tree(MANIFEST.parent)  # public-release firewall over releases/sem


def test_repo_manifest_fetch_refused_until_released(tmp_path: Path) -> None:
    manifest = sr.load_manifest(MANIFEST)
    if manifest["release_status"] == "released":
        pytest.skip("release is published; downloads are exercised by the staged end-to-end check")
    with pytest.raises(sr.ReleaseError, match="pending|not published"):
        sr.fetch(tmp_path / "dl", manifest, images_csv=IMAGES_CSV)
    assert not (tmp_path / "dl").exists()


# (b) Synthetic archives -------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tar(path: Path, entries: list[tuple]) -> None:
    """Deterministic tar. (name, bytes) adds a file; (name, None, type[, linkname]) adds a header only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tf:
        for entry in entries:
            info = tarfile.TarInfo(entry[0])
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            if entry[1] is not None:
                info.mode, info.size = 0o644, len(entry[1])
                tf.addfile(info, io.BytesIO(entry[1]))
            else:
                info.mode, info.type = 0o755, entry[2]
                info.linkname = entry[3] if len(entry) > 3 else ""
                tf.addfile(info)


def _retarget(manifest: dict, archive: Path) -> dict:
    """Copy of the manifest whose entry for this archive carries its actual size and digest."""
    out = copy.deepcopy(manifest)
    data = archive.read_bytes()
    for arc in out["archives"]:
        if arc["name"] == archive.name:
            arc["bytes"], arc["sha256"] = len(data), _sha(data)
    return out


class Synthetic:
    """Four images: one held historical item, one optical photo, an original SEM and a derivative."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True)
        self.originals = {
            "HIST-image90": b"historical micrograph " * 3,
            "MACRO-001-photo": b"optical photograph " * 5,
            "SEM-001-alpha": b"sem alpha original " * 7,
            "SEM-002-beta": b"sem beta original " * 4,
        }
        self.distributed = {k: v for k, v in self.originals.items() if not k.startswith("HIST-")}
        self.distributed["SEM-002-beta"] = b"sem beta derivative " * 4
        self.tiff_original = {"SEM-001-alpha": b"tiff alpha " * 9, "SEM-002-beta": b"tiff beta with metadata " * 6}
        self.tiff_distributed = {"SEM-001-alpha": self.tiff_original["SEM-001-alpha"], "SEM-002-beta": b"tiff beta sanitized " * 6}
        self.csv = root / "images.csv"
        with self.csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, lineterminator="\r\n")
            writer.writerow(CSV_HEADER)
            for image_id, data in sorted(self.originals.items()):
                hist, optical = image_id.startswith("HIST-"), image_id.startswith("MACRO-")
                writer.writerow([image_id, _sha(data), "HIST-A" if hist else "S-750-01", "as_sintered",
                                 "historical" if hist else "macroscopic_camera" if optical else "Versa_3D",
                                 "optical_photo" if optical else "SE", "", "", "", "", "synthetic"])
        self.staged = root / "staged"
        self.img_tar = self.staged / IMG_TAR
        self.tiff_tar = self.staged / "archives" / TIFF_TAR  # exercises both staged lookup locations
        _tar(self.img_tar, self.image_entries())
        _tar(self.tiff_tar, [(f"native-tiff/{k}.tif", v) for k, v in sorted(self.tiff_distributed.items())])
        self.manifest = self.build_manifest()
        self.manifest_path = self.write(self.manifest)

    def image_entries(self) -> list[tuple]:
        return [("images", None, tarfile.DIRTYPE)] + [(f"images/{k}.png", v) for k, v in sorted(self.distributed.items())]

    def write(self, manifest: dict) -> Path:
        path = self.root / "manifest.json"
        path.write_text(sr.canonical_json(manifest), encoding="utf-8")
        return path

    def build_manifest(self) -> dict:
        def archive(path: Path, kind: str, members: int) -> dict:
            data = path.read_bytes()
            return {"name": path.name, "kind": kind, "bytes": len(data), "sha256": _sha(data), "members": members,
                    "availability": "staged",
                    "urls": {"github": f"https://github.com/{GH}/releases/download/v1.1.0/{path.name}",
                             "huggingface": f"https://huggingface.co/datasets/{HF}/resolve/v1.1.0/archives/{path.name}"}}

        images, row = [], 0
        for image_id, data in sorted(self.originals.items()):
            hist, optical = image_id.startswith("HIST-"), image_id.startswith("MACRO-")
            img = {"image_id": image_id, "collection": "historical" if hist else "campaign",
                   "modality": "optical" if optical else "sem", "specimen_id": "HIST-A" if hist else "S-750-01",
                   "stage": "as_sintered", "availability": "held" if hist else "staged",
                   "held_reason": HELD_REASON if hist else None,
                   "permitted_uses": {use: "pending" for use in sr.USES},
                   "sha256": _sha(data), "bytes": len(data), "format": "png",
                   "distributed": None, "native_tiff": None, "hf": None}
            if not hist:
                dist = self.distributed[image_id]
                img["distributed"] = {"archive": IMG_TAR, "member": f"images/{image_id}.png", "sha256": _sha(dist),
                                      "is_original": dist == data, "hf_path": f"originals/png/{image_id}.png"}
                img["hf"] = {"config": "default", "split": "train", "row": row}
                row += 1
            if image_id in self.tiff_original:
                orig, dist = self.tiff_original[image_id], self.tiff_distributed[image_id]
                img["native_tiff"] = {
                    "availability": "staged", "original_sha256": _sha(orig), "distributed_sha256": _sha(dist),
                    "transformation": "original" if orig == dist else "metadata_sanitized",
                    "removed_metadata": [] if orig == dist else ["ImageDescription"],
                    "pixels_equal_to_original": True, "bytes": len(dist), "archive": TIFF_TAR,
                    "member": f"native-tiff/{image_id}.tif", "hf_path": f"originals/tiff/{image_id}.tif"}
            images.append(img)
        return {"schema_version": 1, "dataset": "magnet-benchmarks-sem", "version": "1.1.0",
                "release_status": "staged", "source_table": {"path": "data/images.csv", "rows": len(images)},
                "license": None, "hf_repo": HF, "github_repo": GH,
                "archives": [archive(self.img_tar, "images", 3), archive(self.tiff_tar, "native-tiff", 2)],
                "images": images}

    def released(self) -> dict:
        """A published variant: everything packaged is released and every use is granted except the Parquet mirror."""
        manifest = copy.deepcopy(self.manifest)
        manifest["release_status"], manifest["license"] = "released", "synthetic-test-license"
        for arc in manifest["archives"]:
            arc["availability"] = "released"
        for img in manifest["images"]:
            if img["availability"] == "staged":
                img["availability"], img["hf"] = "released", None
                img["permitted_uses"] = {use: True for use in sr.USES} | {"dataset_redistribution": False}
                if img["native_tiff"]:
                    img["native_tiff"]["availability"] = "released"
        return manifest


@pytest.fixture
def fx(tmp_path: Path) -> Synthetic:
    return Synthetic(tmp_path / "fixture")


def test_synthetic_manifest_is_valid_and_complete(fx: Synthetic) -> None:
    sr.validate_manifest(fx.manifest)
    sr.validate_manifest(fx.released())
    assert sr.load_manifest(fx.manifest_path) == fx.manifest


def test_accepts_good_archives_and_extracts_only_with_permission(fx: Synthetic, tmp_path: Path) -> None:
    assert sr.verify_archive(fx.img_tar, fx.manifest, fx.csv)["members"] == 3
    assert sr.verify_archive(fx.tiff_tar, fx.manifest, fx.csv)["members"] == 2
    blocked = tmp_path / "blocked"
    with pytest.raises(sr.ReleaseError, match="original_download is \"pending\""):
        sr.extract_archive(fx.img_tar, blocked, fx.manifest, fx.csv)
    assert not blocked.exists()
    out = tmp_path / "out"
    written = sr.extract_archive(fx.img_tar, out, fx.manifest, fx.csv, allow_staged=True)
    assert sorted(p.relative_to(out.resolve()).as_posix() for p in written) == sorted(f"images/{k}.png" for k in fx.distributed)
    assert all((out / "images" / f"{k}.png").read_bytes() == v for k, v in fx.distributed.items())
    assert sr.extract_archive(fx.img_tar, out, fx.manifest, fx.csv, allow_staged=True) == []  # identical files kept
    assert sr.extract_archive(fx.img_tar, tmp_path / "rel", fx.released(), fx.csv) != []  # granted uses need no flag


def _flip_byte(src: Path, dst: Path, needle: bytes) -> None:
    data = bytearray(src.read_bytes())
    at = data.index(needle) + 3
    data[at] ^= 0x01
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(bytes(data))


def test_flipped_byte_fails_archive_digest_before_anything_else(fx: Synthetic, tmp_path: Path) -> None:
    bad = tmp_path / "flip" / IMG_TAR
    _flip_byte(fx.img_tar, bad, fx.distributed["SEM-001-alpha"])
    with pytest.raises(sr.ReleaseError, match=f"{re.escape(IMG_TAR)} SHA-256 [0-9a-f]{{64}} does not match the manifest"):
        sr.verify_archive(bad, fx.manifest, fx.csv)
    with pytest.raises(sr.ReleaseError, match="does not match the manifest"):
        sr.extract_archive(bad, tmp_path / "out", fx.manifest, fx.csv, allow_staged=True)
    assert not (tmp_path / "out").exists()


def test_flipped_byte_with_matching_archive_digest_fails_member_digest(fx: Synthetic, tmp_path: Path) -> None:
    bad = tmp_path / "flip" / IMG_TAR
    _flip_byte(fx.img_tar, bad, fx.distributed["SEM-001-alpha"])
    manifest = _retarget(fx.manifest, bad)
    with pytest.raises(sr.ReleaseError, match=r"'images/SEM-001-alpha\.png': SHA-256 [0-9a-f]{64} does not match"):
        sr.verify_archive(bad, manifest, fx.csv)


BAD_ARCHIVES = {
    "missing_member": (lambda e: e[:1] + e[2:], "missing member"),
    "duplicate_member": (lambda e: e + [e[1]], "duplicate entry"),
    "unexpected_member": (lambda e: e + [("images/SEM-999-stray.png", b"stray")], "unexpected member"),
    "held_member": (lambda e: e + [("images/HIST-image90.png", b"held")], f"HIST-image90 is held ({HELD_REASON})"),
    "dotdot_path": (lambda e: e + [("../evil.png", b"evil")], "'..' component"),
    "nested_dotdot_path": (lambda e: e + [("images/../../evil.png", b"evil")], "'..' component"),
    "absolute_path": (lambda e: e + [("/abs/evil.png", b"evil")], "absolute path"),
    "symlink": (lambda e: e[:1] + [(e[1][0], None, tarfile.SYMTYPE, "../../outside.png")] + e[2:], "symbolic link"),
    "hardlink": (lambda e: e + [("images/alias.png", None, tarfile.LNKTYPE, e[1][0])], "hard link"),
    "device": (lambda e: e + [("images/dev.png", None, tarfile.CHRTYPE)], "device file"),
    "fifo": (lambda e: e + [("images/pipe.png", None, tarfile.FIFOTYPE)], "FIFO"),
}


@pytest.mark.parametrize("case", sorted(BAD_ARCHIVES))
def test_rejects_bad_archive_before_extracting(fx: Synthetic, tmp_path: Path, case: str) -> None:
    mutate, message = BAD_ARCHIVES[case]
    bad = tmp_path / case / IMG_TAR
    _tar(bad, mutate(fx.image_entries()))
    manifest = _retarget(fx.manifest, bad)  # archive digest matches, so the member screen must catch it
    with pytest.raises(sr.ReleaseError, match=re.escape(message)):
        sr.verify_archive(bad, manifest, fx.csv)
    out = tmp_path / "out"
    with pytest.raises(sr.ReleaseError, match=re.escape(message)):
        sr.extract_archive(bad, out, manifest, fx.csv, allow_staged=True)
    assert not out.exists()
    assert not (tmp_path / "evil.png").exists() and not (tmp_path / case / "evil.png").exists()


def test_pending_archive_digest_cannot_be_verified_or_fetched(fx: Synthetic, tmp_path: Path) -> None:
    manifest = copy.deepcopy(fx.manifest)
    for arc in manifest["archives"]:
        arc.update(sha256="", bytes=0, members=0)
    sr.validate_manifest(manifest)
    with pytest.raises(sr.ReleaseError, match="pending"):
        sr.verify_archive(fx.img_tar, manifest, fx.csv)
    with pytest.raises(sr.ReleaseError, match="pending"):
        sr.fetch(tmp_path / "dl", manifest, allow_staged=fx.staged, images_csv=fx.csv)


def test_images_csv_disagreement_is_rejected(fx: Synthetic, tmp_path: Path) -> None:
    rows = _csv_rows(fx.csv)
    for name, edit, message in (("changed.csv", lambda r: r[:1] + [dict(r[1], sha256="0" * 64)] + r[2:], "differs from images.csv"),
                                ("short.csv", lambda r: r[1:], "not in images.csv")):
        path = tmp_path / name
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, CSV_HEADER, lineterminator="\r\n")
            writer.writeheader()
            writer.writerows(edit(rows))
        with pytest.raises(sr.ReleaseError, match=message):
            sr.verify_archive(fx.img_tar, fx.manifest, path)


def _set(path: tuple, value):
    def apply(manifest: dict) -> None:
        target = manifest
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return apply


SEM_ALPHA, SEM_BETA, HIST = 2, 3, 0
BAD_MANIFESTS = {
    "extra_key": (_set(("images", SEM_ALPHA, "operator"), "x"), "outside schema 1"),
    "derivative_claims_original": (_set(("images", SEM_BETA, "distributed", "is_original"), True), "claims is_original"),
    "held_item_in_archive": (_set(("images", HIST, "distributed"), {"archive": IMG_TAR, "member": "images/HIST-image90.png", "sha256": "", "is_original": True, "hf_path": "originals/png/HIST-image90.png"}), "never in an archive"),
    "held_item_in_parquet": (_set(("images", HIST, "hf"), {"config": "default", "split": "train", "row": 2}), "no Parquet row"),
    "held_without_reason": (_set(("images", HIST, "held_reason"), None), "held without a held_reason"),
    "reason_without_hold": (_set(("images", SEM_ALPHA, "held_reason"), HELD_REASON), "but is not held"),
    "use_denied_but_packaged": (_set(("images", SEM_ALPHA, "permitted_uses", "original_download"), False), "permitted_uses.original_download is false"),
    "use_not_boolean": (_set(("images", SEM_ALPHA, "permitted_uses", "web_display"), "yes"), "must be true, false or 'pending'"),
    "use_key_missing": (lambda m: m["images"][SEM_ALPHA]["permitted_uses"].pop("web_display"), "permitted_uses is missing"),
    "released_without_license": (_set(("release_status",), "released"), "license is null"),
    "absolute_member_path": (_set(("images", SEM_ALPHA, "distributed", "member"), "/abs/SEM-001-alpha.png"), "absolute path"),
    "tiff_on_optical_row": (_set(("images", 1, "native_tiff"), {}), "native_tiff must be null"),
    "unsorted_images": (lambda m: m["images"].reverse(), "sorted by image_id"),
}


@pytest.mark.parametrize("case", sorted(BAD_MANIFESTS))
def test_validator_rejects_bad_manifest(fx: Synthetic, case: str) -> None:
    mutate, message = BAD_MANIFESTS[case]
    manifest = copy.deepcopy(fx.manifest)
    assert [img["image_id"] for img in manifest["images"]][SEM_ALPHA] == "SEM-001-alpha"
    mutate(manifest)
    with pytest.raises(sr.ReleaseError, match=re.escape(message)):
        sr.validate_manifest(manifest)


def test_validator_rejects_released_item_with_pending_use(fx: Synthetic) -> None:
    manifest = fx.released()
    manifest["images"][SEM_ALPHA]["permitted_uses"]["original_download"] = "pending"
    with pytest.raises(sr.ReleaseError, match="is released but permitted_uses.original_download is 'pending'"):
        sr.validate_manifest(manifest)


def test_duplicate_json_keys_are_rejected(fx: Synthetic, tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text(fx.manifest_path.read_text(encoding="utf-8").replace('{\n "archives"', '{\n "dataset": "x",\n "archives"', 1), encoding="utf-8")
    with pytest.raises(sr.ReleaseError, match="duplicate JSON key"):
        sr.load_manifest(path)


def test_cli_fetch_verify_extract_with_staged_assets(fx: Synthetic, tmp_path: Path, capsys) -> None:
    common = ["--manifest", str(fx.manifest_path), "--images-csv", str(fx.csv)]
    dl = tmp_path / "dl"
    assert sr.main(["fetch", "--dest", str(dl), *common]) == 1
    assert "not published" in capsys.readouterr().err and not dl.exists()
    assert sr.main(["fetch", "--dest", str(dl), "--tiff", "--allow-staged", str(fx.staged), *common]) == 0
    assert sorted(p.name for p in dl.iterdir()) == sorted([IMG_TAR, TIFF_TAR])
    assert sr.main(["verify", str(dl / TIFF_TAR), *common]) == 0
    assert sr.main(["extract", str(dl / IMG_TAR), "--dest", str(tmp_path / "x"), *common]) == 1
    assert "pending" in capsys.readouterr().err and not (tmp_path / "x").exists()
    assert sr.main(["extract", str(dl / IMG_TAR), "--dest", str(tmp_path / "x"), "--allow-staged", *common]) == 0
    assert len(list((tmp_path / "x" / "images").iterdir())) == 3
    run = subprocess.run([sys.executable, "-m", "magnet_benchmarks.sem_release", "verify", str(dl / IMG_TAR), *common],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and "3 members match" in run.stdout, run.stderr


def test_permission_gate_pending_needs_flag_and_false_never_passes(fx: Synthetic) -> None:
    manifest = copy.deepcopy(fx.manifest)
    assert sr.permission_problems(manifest, IMG_TAR, allow_pending=True) == []
    assert len(sr.permission_problems(manifest, IMG_TAR, allow_pending=False)) == 3
    assert len(sr.permission_problems(manifest, TIFF_TAR, allow_pending=False)) == 2
    manifest["images"][SEM_ALPHA]["permitted_uses"]["original_download"] = False  # also fails validation
    assert sr.permission_problems(manifest, IMG_TAR, allow_pending=True) == [
        "SEM-001-alpha (images/SEM-001-alpha.png) permitted_uses.original_download is false"]
    assert len(sr.permission_problems(fx.released(), IMG_TAR, allow_pending=False)) == 0
    assert len(sr.permission_problems(fx.released(), IMG_TAR, allow_pending=False, source="huggingface")) == 3


def test_staged_archive_holding_a_withheld_tiff_is_refused(fx: Synthetic, tmp_path: Path) -> None:
    manifest = copy.deepcopy(fx.manifest)
    tiff = manifest["images"][SEM_ALPHA]["native_tiff"]
    tiff["availability"], tiff["held_reason"] = "held", "privacy_audit"
    manifest["images"][SEM_ALPHA]["permitted_uses"]["native_tiff_redistribution"] = False
    manifest["archives"][1]["members"] = 1
    sr.validate_manifest(manifest)
    assert sr.permission_problems(manifest, TIFF_TAR, allow_pending=True) == []  # no longer placed in the archive
    with pytest.raises(sr.ReleaseError, match=re.escape("SEM-001-alpha native TIFF is held (privacy_audit)")):
        sr.fetch(tmp_path / "dl", manifest, tiff=True, allow_staged=fx.staged, images_csv=fx.csv)


def test_fetch_downloads_released_archives_and_checks_mirror_permission(fx: Synthetic, tmp_path: Path, monkeypatch) -> None:
    manifest = fx.released()
    requested = []

    def fake_urlopen(url: str):
        requested.append(url)
        name = url.rsplit("/", 1)[1]
        return open(fx.img_tar if name == IMG_TAR else fx.tiff_tar, "rb")

    monkeypatch.setattr(sr, "_urlopen", fake_urlopen)
    fetched = sr.fetch(tmp_path / "dl", manifest, tiff=True, images_csv=fx.csv)
    assert [p.name for p in fetched] == [IMG_TAR, TIFF_TAR]
    assert requested == [arc["urls"]["github"] for arc in manifest["archives"]]
    with pytest.raises(sr.ReleaseError, match="dataset_redistribution is false"):
        sr.fetch(tmp_path / "hf", manifest, source="huggingface", images_csv=fx.csv)
    assert not (tmp_path / "hf").exists()

    monkeypatch.setattr(sr, "_urlopen", lambda url: io.BytesIO(b"x" * manifest["archives"][0]["bytes"]))
    with pytest.raises(sr.ReleaseError, match="arrived as"):
        sr.fetch(tmp_path / "bad", manifest, images_csv=fx.csv)
    assert list((tmp_path / "bad").iterdir()) == []  # no partial file left behind


# (c) Opt-in end-to-end check against the real staged archives -----------------------------------


@pytest.mark.skipif(not STAGED_DIR, reason="MAGNET_SEM_STAGED_DIR is not set; set it to the staged release directory to verify the real SEM archives end to end")
def test_staged_release_end_to_end(tmp_path: Path) -> None:
    staged = Path(STAGED_DIR)
    assert staged.is_dir(), f"MAGNET_SEM_STAGED_DIR {staged} is not a directory"
    manifest = sr.load_manifest(MANIFEST)
    pending = [arc["name"] for arc in manifest["archives"] if arc["sha256"] == ""]
    assert not pending, "releases/sem/manifest.json is still the pending placeholder; copy the staged manifest.json in first"
    if (staged / "manifest.json").exists():
        assert (staged / "manifest.json").read_bytes() == MANIFEST.read_bytes(), "staged and committed manifests differ"
    for arc in sr.selected_archives(manifest, tiff=True):
        report = sr.verify_archive(sr._locate_staged(staged, arc["name"]), manifest, IMAGES_CSV)
        assert report["members"] == arc["members"]
    dl = tmp_path / "dl"
    assert sr.main(["fetch", "--dest", str(dl), "--allow-staged", str(staged)]) == 0
    for arc in sr.selected_archives(manifest, tiff=False):
        written = sr.extract_archive(dl / arc["name"], tmp_path / "x", manifest, IMAGES_CSV, allow_staged=True)
        assert len(written) == arc["members"]
        scratch = dl / arc["name"]  # scratch copy made by fetch, safe to corrupt
        with scratch.open("r+b") as fh:
            fh.seek(scratch.stat().st_size // 2)
            byte = fh.read(1)
            fh.seek(-1, os.SEEK_CUR)
            fh.write(bytes([byte[0] ^ 0x01]))
        with pytest.raises(sr.ReleaseError, match="does not match the manifest"):
            sr.verify_archive(scratch, manifest, IMAGES_CSV)
