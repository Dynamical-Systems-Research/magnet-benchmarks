"""Multi-turn scientific investigation evaluation and RL environment."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ALL_TASK_SLUGS",
    "InvestigationEnv",
    "TASK_PRESETS",
    "TASK_SPECS",
    "build_instance",
    "build_scorecard",
    "grade_instance",
    "load_episodes",
    "write_scorecard",
]


def __getattr__(name: str) -> Any:
    if name == "InvestigationEnv":
        from .env_runner import InvestigationEnv
        return InvestigationEnv
    if name in ("build_scorecard", "load_episodes", "write_scorecard"):
        from . import scorecard
        return getattr(scorecard, name)
    if name in ("ALL_TASK_SLUGS", "TASK_PRESETS", "TASK_SPECS", "build_instance", "grade_instance"):
        from . import tasks
        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
