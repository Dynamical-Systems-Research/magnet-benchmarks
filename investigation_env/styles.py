"""Parameterized generator styles (open Styles A/B plus externally loaded sealed Style C).

Styles shift physical domains, noise regimes, confounding strengths, and experimental budgets
so policies cannot overfit to a single material system or parameter scale.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DomainPack = Literal["electromechanical_and_alloy", "thermal_power_and_additive"]
_VALID_DOMAIN_PACKS = ("electromechanical_and_alloy", "thermal_power_and_additive")


@dataclass(frozen=True)
class StyleConfig:
    """Validated generator style configuration parsed once at the style boundary."""

    name: str
    domain_pack: DomainPack
    instrument_noise_scale: float
    glitch_rate: float
    qual_credit_budget: int
    qual_body_budget: int
    qual_reading_sigma: float
    discover_budget: int
    discover_confound_rho: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("StyleConfig.name must be non-empty.")
        if self.domain_pack not in _VALID_DOMAIN_PACKS:
            raise ValueError(f"Unsupported domain_pack: {self.domain_pack!r}")
        if self.instrument_noise_scale <= 0.0:
            raise ValueError("instrument_noise_scale must be positive.")
        if not (0.0 < self.glitch_rate < 0.5):
            raise ValueError("glitch_rate must be in (0, 0.5).")
        if self.qual_credit_budget <= 0 or self.qual_body_budget < 2:
            raise ValueError("Qualification budgets must be positive (qual_body_budget >= 2).")
        if self.qual_reading_sigma <= 0.0:
            raise ValueError("qual_reading_sigma must be positive.")
        if self.discover_budget < 150:
            raise ValueError("discover_budget must allow at least 3 interventions (>= 150 credits).")
        if not (0.0 < self.discover_confound_rho < 1.0):
            raise ValueError("discover_confound_rho must be in (0, 1).")


STYLE_PRESETS: dict[str, StyleConfig] = {
    "A": StyleConfig(
        name="A",
        domain_pack="electromechanical_and_alloy",
        instrument_noise_scale=1.0,
        glitch_rate=0.08,
        qual_credit_budget=380,
        qual_body_budget=10,
        qual_reading_sigma=0.018,
        discover_budget=350,  # 7 interventions at 50 cr each
        discover_confound_rho=0.88,
    ),
    "B": StyleConfig(
        name="B",
        domain_pack="thermal_power_and_additive",
        instrument_noise_scale=1.25,
        glitch_rate=0.11,
        qual_credit_budget=350,
        qual_body_budget=9,
        qual_reading_sigma=0.020,
        discover_budget=300,  # 6 interventions at 50 cr each
        discover_confound_rho=0.92,
    ),
}


def parse_style_config(raw: Mapping[str, Any], *, default_name: str = "C") -> StyleConfig:
    """Parse an external style dict once into a validated StyleConfig."""
    base = STYLE_PRESETS["A"]
    domain_pack = str(raw.get("domain_pack", base.domain_pack))
    if domain_pack not in _VALID_DOMAIN_PACKS:
        raise ValueError(f"Unsupported domain_pack in style config: {domain_pack!r}")
    return StyleConfig(
        name=str(raw.get("name") or default_name),
        domain_pack=domain_pack,  # type: ignore[arg-type]
        instrument_noise_scale=float(raw.get("instrument_noise_scale", base.instrument_noise_scale)),
        glitch_rate=float(raw.get("glitch_rate", base.glitch_rate)),
        qual_credit_budget=int(raw.get("qual_credit_budget", base.qual_credit_budget)),
        qual_body_budget=int(raw.get("qual_body_budget", base.qual_body_budget)),
        qual_reading_sigma=float(raw.get("qual_reading_sigma", base.qual_reading_sigma)),
        discover_budget=int(raw.get("discover_budget", base.discover_budget)),
        discover_confound_rho=float(raw.get("discover_confound_rho", base.discover_confound_rho)),
    )


def get_style_config(style: str) -> StyleConfig:
    """Return validated StyleConfig for Style A, B, or externally loaded sealed Style C."""
    if style in STYLE_PRESETS:
        return STYLE_PRESETS[style]
    if style == "C":
        mod_ref = os.environ.get("INVESTIGATION_ENV_SEALED_STYLE_MODULE", "").strip()
        if not mod_ref:
            raise ValueError(
                "Style 'C' is sealed outside this repository. "
                "Set INVESTIGATION_ENV_SEALED_STYLE_MODULE to a local module path or import name."
            )
        p = Path(mod_ref)
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_inv_sealed_style_c", p)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(mod_ref)
        raw = mod.get_sealed_style_config()
        if not isinstance(raw, Mapping):
            raise ValueError("get_sealed_style_config() must return a mapping.")
        return parse_style_config(raw, default_name="C")
    raise ValueError(f"Unknown generator style: {style!r}")
