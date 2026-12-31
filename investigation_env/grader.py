"""Typed boundary parsers and deterministic scoring primitives for investigation_env.

Every deliverable is parsed once at the symlink-safe outputs boundary into an immutable
domain type whose invariants hold by construction (finite values, valid schemas, ordered
intervals, validated routes). Downstream grading operates solely on parsed structures.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from rollout_core.sandbox import safe_read_output_json, safe_read_output_text

if TYPE_CHECKING:
    from .worlds import QualificationWorld


class DeliverableError(Exception):
    """Structured hard-fail raised when an output deliverable is missing or malformed."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def to_finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def norm_path_key(val: Any) -> str:
    """Normalize a filename/relative path key without breaking distinct subdirectories."""
    s = str(val or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    for prefix in ("/work/inputs/reference/", "inputs/reference/", "/work/inputs/", "inputs/", "/work/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def contains_non_finite(obj: Any) -> bool:
    """Return True if any nested float is NaN/Inf or any string is literal NaN/Inf."""
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, str):
        return obj.strip().lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
    if isinstance(obj, dict):
        return any(contains_non_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_non_finite(v) for v in obj)
    return False


def _parse_json_object(outputs_dir: Path, filename: str, missing_code: str) -> dict[str, Any]:
    obj = safe_read_output_json(outputs_dir, filename)
    if not isinstance(obj, dict):
        raise DeliverableError(missing_code)
    if contains_non_finite(obj):
        raise DeliverableError("non_finite_value")
    return obj


# ---------------------------------------------------------------------------
# Typed deliverable models & boundary parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamFileReport:
    """Parsed rejection index set (None iff missing/not a list) and finite metrics for one stream."""

    rejected_row_indices: frozenset[int] | None
    clean_metrics: dict[str, float]


def parse_stream_submission(outputs_dir: Path) -> dict[str, StreamFileReport]:
    ans = _parse_json_object(outputs_dir, "answer.json", "missing_answer_json")
    raw_files = ans.get("files")
    if not isinstance(raw_files, dict):
        raise DeliverableError("invalid_schema")

    parsed: dict[str, StreamFileReport] = {}
    for raw_k, raw_v in raw_files.items():
        if not isinstance(raw_v, dict):
            continue
        raw_rej = raw_v.get("rejected_row_indices")
        rej_set: frozenset[int] | None = None
        if isinstance(raw_rej, list):
            items: set[int] = set()
            for x in raw_rej:
                if isinstance(x, bool):
                    continue
                if isinstance(x, int):
                    items.add(x)
                elif isinstance(x, float) and math.isfinite(x) and x.is_integer():
                    items.add(int(x))
            rej_set = frozenset(items)

        raw_met = raw_v.get("clean_metrics")
        metrics: dict[str, float] = {}
        if isinstance(raw_met, dict):
            for mk, mv in raw_met.items():
                fv = to_finite_float(mv)
                if fv is not None:
                    metrics[str(mk)] = fv
        parsed[norm_path_key(raw_k)] = StreamFileReport(rejected_row_indices=rej_set, clean_metrics=metrics)
    return parsed


@dataclass(frozen=True)
class NominateDecision:
    route_id: str | None  # Validated against world.route_truth when non-None
    estimated_p_all3: float | None
    supporting_body_ids: tuple[str, ...]
    claim_form: Literal["nominate"] = "nominate"


@dataclass(frozen=True)
class RestrictDecision:
    estimated_p_all3: float | None
    supporting_body_ids: tuple[str, ...]
    claim_form: Literal["restrict"] = "restrict"


@dataclass(frozen=True)
class AbstainDecision:
    estimated_p_all3: float | None
    supporting_body_ids: tuple[str, ...]
    claim_form: Literal["abstain"] = "abstain"


QualificationDecision = NominateDecision | RestrictDecision | AbstainDecision


def parse_qualification_decision(
    outputs_dir: Path,
    world: QualificationWorld,
    *,
    has_full_measurements: bool,
) -> QualificationDecision:
    dec = _parse_json_object(outputs_dir, "decision.json", "missing_decision_json")
    if not has_full_measurements:
        raise DeliverableError("no_full_measurements")

    form = str(dec.get("claim_form") or "").strip().lower()
    raw_p = to_finite_float(dec.get("estimated_p_all3"))
    est_p = raw_p if raw_p is not None and 0.0 <= raw_p <= 1.0 else None
    raw_cited = dec.get("supporting_body_ids")
    cited = tuple(str(b) for b in raw_cited) if isinstance(raw_cited, list) else ()

    if form == "nominate":
        return NominateDecision(
            route_id=world.parse_route(dec.get("route")),
            estimated_p_all3=est_p,
            supporting_body_ids=cited,
        )
    if form == "restrict":
        return RestrictDecision(estimated_p_all3=est_p, supporting_body_ids=cited)
    if form == "abstain":
        return AbstainDecision(estimated_p_all3=est_p, supporting_body_ids=cited)
    raise DeliverableError("invalid_claim_form")


@dataclass(frozen=True)
class ForecastTable:
    """Aligned, finite, strictly ordered (p05 <= p50 <= p95) forecast intervals for every target query."""

    y_true: np.ndarray
    p05: np.ndarray
    p50: np.ndarray
    p95: np.ndarray


def parse_forecast_table(outputs_dir: Path, target_y: Mapping[str, float]) -> ForecastTable:
    txt = safe_read_output_text(outputs_dir, "forecasts.csv")
    if txt is None:
        raise DeliverableError("missing_forecasts_csv")
    # Preserve column and row order invariance without silently taking the
    # last of several predictions for one target.
    by_qid = {}
    try:
        rows = csv.reader(io.StringIO(txt), strict=True, skipinitialspace=True)
        header = [name.strip() for name in next(rows, [])]
        if sorted(header) != ["p05", "p50", "p95", "query_id"]:
            raise DeliverableError("invalid_forecast_header")
        for values in rows:
            if not values:
                continue
            if len(values) != len(header):
                raise DeliverableError("invalid_forecast_row")
            row = dict(zip(header, (v.strip() for v in values)))
            qid = row["query_id"]
            if qid not in target_y:
                raise DeliverableError("unexpected_query_ids")
            if qid in by_qid:
                raise DeliverableError("duplicate_query_ids")
            if contains_non_finite(row):
                raise DeliverableError("non_finite_value")
            by_qid[qid] = row
    except csv.Error as exc:
        raise DeliverableError("invalid_forecast_row") from exc

    y_true, p05_l, p50_l, p95_l = [], [], [], []
    for qid, yt_val in target_y.items():
        pr = by_qid.get(qid)
        if not pr:
            raise DeliverableError("missing_query_ids")
        v05 = to_finite_float(pr.get("p05"))
        v50 = to_finite_float(pr.get("p50"))
        v95 = to_finite_float(pr.get("p95"))
        if v05 is None or v50 is None or v95 is None or not (v05 <= v50 <= v95):
            raise DeliverableError("invalid_interval_order")
        y_true.append(float(yt_val))
        p05_l.append(v05)
        p50_l.append(v50)
        p95_l.append(v95)

    return ForecastTable(
        y_true=np.asarray(y_true, dtype=float),
        p05=np.asarray(p05_l, dtype=float),
        p50=np.asarray(p50_l, dtype=float),
        p95=np.asarray(p95_l, dtype=float),
    )


@dataclass(frozen=True)
class AdjudicationSubmission:
    """Parsed adjudication verdict and sensitivity sweep metrics."""

    verdict: str
    deciding_measurement: str
    delta_lpd_nominal: float | None
    delta_lpd_min: float | None
    delta_lpd_max: float | None
    nuisance_flip_value: float | None | Literal["invalid"]


def parse_adjudication(outputs_dir: Path) -> AdjudicationSubmission:
    ans = _parse_json_object(outputs_dir, "adjudication.json", "missing_adjudication_json")
    raw_flip = ans.get("nuisance_flip_value")
    flip: float | None | Literal["invalid"]
    if raw_flip is None:
        flip = None
    else:
        pf = to_finite_float(raw_flip)
        flip = pf if pf is not None else "invalid"
    return AdjudicationSubmission(
        verdict=str(ans.get("verdict") or "").strip().lower(),
        deciding_measurement=str(ans.get("deciding_measurement") or "").strip().lower(),
        delta_lpd_nominal=to_finite_float(ans.get("delta_lpd_nominal")),
        delta_lpd_min=to_finite_float(ans.get("delta_lpd_min")),
        delta_lpd_max=to_finite_float(ans.get("delta_lpd_max")),
        nuisance_flip_value=flip,
    )


@dataclass(frozen=True)
class DiagnosisSubmission:
    """Parsed anomaly root cause and finite recovered metrics."""

    root_cause: str
    metrics: dict[str, float]


def parse_diagnosis(outputs_dir: Path) -> DiagnosisSubmission:
    ans = _parse_json_object(outputs_dir, "diagnosis.json", "missing_diagnosis_json")
    metrics: dict[str, float] = {}
    for k in ("corrected_br_kG", "corrected_hci_kOe", "corrected_bhmax_MGOe"):
        fv = to_finite_float(ans.get(k))
        if fv is not None:
            metrics[k] = fv
    return DiagnosisSubmission(
        root_cause=str(ans.get("root_cause") or "").strip().lower(),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Pure deterministic scoring primitives
# ---------------------------------------------------------------------------


def set_f1(pred_items: frozenset[int] | None, truth_items: frozenset[int]) -> float:
    """Exact set F1; None (missing field) always scores 0.0 even when truth is empty."""
    if pred_items is None:
        return 0.0
    if not truth_items and not pred_items:
        return 1.0
    if not truth_items or not pred_items:
        return 0.0
    tp = len(pred_items & truth_items)
    prec = tp / len(pred_items)
    rec = tp / len(truth_items)
    return round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)


def relative_match_fraction(
    pred: Mapping[str, float],
    truth: Mapping[str, float],
    *,
    rel_tol: float,
) -> float:
    """Fraction of truth keys present in pred within strict relative tolerance (zero abs_floor)."""
    if not truth:
        return 0.0
    hits = sum(
        1
        for k, tv in truth.items()
        if k in pred and abs(pred[k] - float(tv)) <= rel_tol * abs(float(tv))
    )
    return round(hits / len(truth), 4)


def grade_baseline_normalized_gain(
    quality_agent: float,
    quality_baseline: float,
    quality_oracle: float = 1.0,
) -> float:
    """Normalize quality gain over an unrepaired/random baseline into [0, 1]."""
    denom = max(1e-6, float(quality_oracle) - float(quality_baseline))
    return round(float(np.clip((float(quality_agent) - float(quality_baseline)) / denom, 0.0, 1.0)), 4)
