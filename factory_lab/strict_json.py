"""Decode finite, unambiguous JSON for both lab requests and physical records."""

import json
import math
from typing import Any


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _integer(token: str) -> int:
    _number(token)  # Measurements must also be finite when converted to float.
    return int(token)


def _decode(data: bytes) -> Any:
    # A duplicate state can hide a fault. Keep the body, but let the probe
    # report an endpoint error instead of interpreting the last value.
    try:
        return json.loads(
            data,
            object_pairs_hook=_unique_keys,
            parse_constant=_number,
            parse_float=_number,
            parse_int=_integer,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
