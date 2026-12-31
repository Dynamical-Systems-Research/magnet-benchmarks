"""Offline checks for the Visual 5 input chain. No compiled solver required."""
import hashlib
import json
import re
from pathlib import Path

from viewer_pipeline.firewall import HYGIENE_PATTERNS


HERE = Path(__file__).resolve().parent


def test_visual5_signatures():
    inputs = {}
    for line in (HERE / "sources.sha256").read_text().splitlines():
        expected, path = line.split()
        source = HERE.parents[1] / path
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        inputs[source.name] = expected
    # Historical provenance signs the compiled object as well as the source.
    output_hashes = dict(line.split()[::-1] for line in (HERE / "results.sha256").read_text().splitlines())
    inputs["wave2b_constitutive.so"] = output_hashes["scripts/wave2b_constitutive.so"]
    common = ("halbach_fem_core.py", "run_halbach_wave2b.py", "wave2b_constitutive.c",
              "wave2b_constitutive.so", "materials_model.py", "curves.py", "gl80_solver.py")
    # Visual 5 folds four solved radial references into the final case signature.
    # The source-only digest here covers the preceding code_hashes object.
    for entry, signature in (
        ("run_halbach_visual5.py", "b6fac749f1aa397140289ca2ba8d191db49bdb2da54261f1dce5495ed474044b"),
        ("export_wave2c_overrides.py", "5bfe2e6160a76dabe752d7e06e30746d7f30a1434394e4a609f70d7c46469b7b"),
    ):
        hashes = {name: inputs[name] for name in (*common, entry)}
        assert hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == signature


def test_bare_prefix_exception_is_narrow():
    local_path = re.compile(dict(HYGIENE_PATTERNS)["local_path"])
    prefix = "/h" + "ome/"
    assert not local_path.search(f'assert b"{prefix}" not in encoded')
    for candidate in (prefix, prefix + '"', prefix + "a", f'"{prefix}user"', f'"{prefix}" {prefix}b'):
        assert local_path.search(candidate)
