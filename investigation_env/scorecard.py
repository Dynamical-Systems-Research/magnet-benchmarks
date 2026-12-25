"""Scorecard and RL reward-variance aggregator for investigation_env rollout logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rollout_core.scorecard import (
    build_scorecard as _core_build_scorecard,
    load_episodes,
    write_scorecard,
)

from .tasks import ALL_TASK_SLUGS, TASK_PRESETS, TASK_SPECS


def build_scorecard(episodes: list[dict[str, Any]], *, gross_cost_usd: float | None = None) -> dict[str, Any]:
    """Compute per-task, per-family, and overall baseline metrics plus RL variance diagnostics."""
    return _core_build_scorecard(
        episodes,
        task_specs=TASK_SPECS,
        all_task_slugs=ALL_TASK_SLUGS,
        task_presets=TASK_PRESETS,
        gross_cost_usd=gross_cost_usd,
        strict_unknown_tasks=True,
        include_variance_diagnostics=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate investigation_env episodes.jsonl into scorecard JSON and CSV.")
    p.add_argument("episodes_jsonl")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-csv", required=True)
    args = p.parse_args()
    eps, gross = load_episodes(Path(args.episodes_jsonl))
    sc = build_scorecard(eps, gross_cost_usd=gross)
    write_scorecard(sc, Path(args.out_json), Path(args.out_csv))
    print(json.dumps(sc["headline"], indent=2))


if __name__ == "__main__":
    main()
