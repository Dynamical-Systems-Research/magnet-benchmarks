"""Scan ASCII substrings case-insensitively without embedding restricted labels."""

import hashlib
import json
import os
import re

# The signed Halbach scripts reject the quoted bare Unix home prefix.
# Keep that literal distinct from a path, including paths inside quotes.
_HOME = r"/h" + r"ome/"
HYGIENE_PATTERNS = (
    ("local_path", rf'(?!(?<="){_HOME}")(?:{_HOME}|' + r"/U" + r"sers/|/w" + r"orkspace/|C:\\U" + r"sers\\)"),
    ("gmail_hex_id", r"\b1[6-9a-fA-F][0-9a-fA-F]{14}\b"),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("currency", r"\$\d"),
    ("em_dash", chr(0x2014)),
)

FINGERPRINTS = (
    (3, "9e1a1e7ea08fc8c90b08b88278d17b06499acdd54c629f159c4b050414f39ca3"),
    (8, "11510d47a7f1f437c5a0772bb2340d344eaf244e063a498ae12e0db17527ea1c"),
    (15, "0fe6764eac17c756a4976c07bb93bb616608a31f4d00696c6bb487e4cef19d5c"),
    (7, "c32c2c2d1a219c72cf5ccaed8e6c6ea279a739dd0d8a6b9003ab649498b622d3"),
    (8, "e2de76c4ae5bc073516e637c82e6cf8014fca00ccb2f99bec9ab75d062d6105e"),
    (6, "f6f147f842d59fa1a2dacc35ca1adc850387d6f8eef93d79882b472d66da1e93"),
    (11, "ee992e2dcc69f81b18326cd374458b8f0009004d76b7339e8daf4bf3cbce6030"),
    (9, "e0cb6587eeb5ba8227cf610a487dc40e3c5d67a9d5bd38d7f76054d06a466b54"),
)

NUMERIC_FINGERPRINTS = (
    (6, "0c62d5bf78c0659a02676c40867c1c2ee565bd8141f012246e2ace0e2382fc02"),
    (6, "f599531a06f8ac8679e21310b7a51695cd281a7cec65a0a7b2658c6cd16a4492"),
    (7, "7905cdb0e4960dc0f004313fae16e88baed7fb5a18a092b1e289b13af9b28bf8"),
    (6, "f4f87e237cf348695d2ffdfd33691599cb762801c917017826376a2e85d1cf22"),
    (5, "356492e54690c78efc41917b9d20c6a9f486948b1d685fb5c3eca1996db1f7e6"),
    (4, "10b9ce932e55569b879e76fca1d28779de83a5e6a699293e566885b9de9214d4"),
)


NUMERIC_METADATA = ("geometry_meta", "title", "subtitle", "grades", "conditions", "citations", "frames")


def _check_identifiers(data, min_length):
    data = data.lower()
    targets = {}
    for length, digest in FINGERPRINTS:
        if length == 3 and min_length <= 3:
            for match in re.finditer(rb"(?<![a-z0-9_])[a-z]{3}(?![a-z0-9_])", data):
                if hashlib.sha256(match.group()).hexdigest() == digest:
                    raise ValueError(f"Restricted substring at byte {match.start()}")
        elif length >= min_length:
            targets.setdefault(length, set()).add(digest)
    if not targets:
        return
    for match in re.finditer(rb"[a-z0-9_. ]{%d,}" % min(targets), data):
        run = match.group()
        for length, hashes in targets.items():
            for i in range(len(run) - length + 1):
                if hashlib.sha256(run[i : i + length]).hexdigest() in hashes:
                    raise ValueError(f"Restricted substring at byte {match.start() + i}")


def _check_numbers(data, min_length=1):
    targets = {(length, digest) for length, digest in NUMERIC_FINGERPRINTS if length >= min_length}
    lengths = {length for length, _ in targets}
    for match in re.finditer(rb"[0-9.]+", data):
        size = match.end() - match.start()
        if size in lengths and (size, hashlib.sha256(match.group()).hexdigest()) in targets:
            raise ValueError(f"Restricted numeric token at byte {match.start()}")


def check_public_bytes(data, *, min_length=1):
    _check_identifiers(data, min_length)
    _check_numbers(data, min_length)


def _check_manifest(data):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate manifest key")
        return obj

    def check_decoded_strings(value):
        if isinstance(value, str):
            _check_identifiers(value.encode("utf-8", errors="surrogatepass"), 1)
        elif isinstance(value, dict):
            for key, child in value.items():
                check_decoded_strings(key)
                check_decoded_strings(child)
        elif isinstance(value, list):
            for child in value:
                check_decoded_strings(child)

    _check_identifiers(data, 1)
    # Preserve numeric spellings. A float conversion could round or trim a longer literal.
    manifest = json.loads(data, object_pairs_hook=unique_keys, parse_float=str, parse_int=str)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a manifest object")
    if b"\\" in data:
        check_decoded_strings(manifest)
    for key in NUMERIC_METADATA:
        if key in manifest:
            try:
                _check_numbers(json.dumps(manifest[key], ensure_ascii=False).encode())
            except ValueError as exc:
                raise ValueError(f"{key}: {exc}") from exc


def _is_binary(path, data):
    suffix = path.suffix.lower()
    if suffix == ".bin":
        return True
    # Keep source and document formats under the full scan, even with an encoding error.
    if suffix in {".py", ".json", ".jsonl", ".md", ".ts", ".tsx", ".css", ".html", ".txt", ".csv"}:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def check_tree(directory):
    for path in directory.rglob("*"):
        try:
            check_public_bytes(os.fsencode(path.name))
            if path.is_file():
                data = path.read_bytes()
                if path.name.lower() == "manifest.json":
                    _check_manifest(data)
                else:
                    check_public_bytes(data, min_length=6 if _is_binary(path, data) else 1)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
