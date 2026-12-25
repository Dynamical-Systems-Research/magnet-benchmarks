"""Generate token-budget retained-score plot directly from investigation_env episodes.jsonl logs.

Mirrors sem_env/results/plot_baselines.py on warm archival paper (#FAFAF8) with
clustered bootstrap 90% CIs over (task, style, seed) instances across core jobs
and direct right-margin endpoint labels (zero legend overlap).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from investigation_env.tasks import TASK_PRESETS
from rollout_core.scorecard import load_episodes

PAPER = "#FAFAF8"
RULE = "#E5E5E3"
INK = "#1A1A1A"
MUTED = "#4A4A4A"
AXIS = "#C9C9C5"
PALETTE = [
    ("#3D5A80", "#D8E2EC"),  # slate
    ("#B87333", "#F2E2D2"),  # copper
    ("#1A1A1A", "#DFDFDC"),  # charcoal
    ("#52796F", "#DCE7E4"),  # sage
]


def _bootstrap_budget_curve(
    eps: list[dict[str, Any]],
    grid: np.ndarray,
    *,
    n_boot: int = 1500,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute equal-task-weighted retained core score R(b) and 90% CI via stratified clustered bootstrap."""
    by_task_inst: dict[str, dict[tuple[str, int], list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for e in eps:
        by_task_inst[str(e["task"])][(str(e.get("style", "A")), int(e["seed"]))].append(
            (float(e.get("score", 0.0)), float(e.get("completion_tokens", 0.0)))
        )
    tasks = sorted(by_task_inst.keys())
    if not tasks:
        z = np.zeros(len(grid), dtype=np.float64)
        return z, z, z

    rng = np.random.default_rng(seed)
    task_pts = []
    task_boots = []
    for t in tasks:
        inst_map = by_task_inst[t]
        keys = sorted(inst_map.keys())
        mat = np.zeros((len(keys), len(grid)), dtype=np.float64)
        for idx, k in enumerate(keys):
            pairs = inst_map[k]
            sc = np.array([p[0] for p in pairs], dtype=np.float64)[:, None]
            tk = np.array([p[1] for p in pairs], dtype=np.float64)[:, None]
            mat[idx] = np.mean(sc * (tk <= grid[None, :]), axis=0)
        task_pts.append(np.mean(mat, axis=0))
        draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
        task_boots.append(np.mean(mat[draws], axis=1))

    pt = np.mean(np.stack(task_pts, axis=0), axis=0)
    boot = np.mean(np.stack(task_boots, axis=0), axis=0)
    return pt, np.percentile(boot, 5.0, axis=0), np.percentile(boot, 95.0, axis=0)


def _spread_labels(ys: list[float], min_gap: float = 0.075) -> list[float]:
    """Separate right-margin label y-positions minimally so annotations never collide."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [ys[i] for i in order]
    for k in range(1, len(placed)):
        if placed[k] - placed[k - 1] < min_gap:
            placed[k] = placed[k - 1] + min_gap
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = min(0.98, max(0.04, placed[k]))
    return out


def plot_retained_scores(
    series: list[tuple[str, Path]],
    out_png: Path,
    *,
    max_tokens: int = 160000,
) -> None:
    core_set = set(TASK_PRESETS["core"])
    grid = np.linspace(0, max_tokens, 321)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=180)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    plotted: list[tuple[str, float, str]] = []
    for idx, (label, path) in enumerate(series):
        eps, _ = load_episodes(path)
        core_eps = [e for e in eps if e["task"] in core_set]
        if not core_eps:
            continue
        pt, lo, hi = _bootstrap_budget_curve(core_eps, grid)
        color, fill = PALETTE[idx % len(PALETTE)]
        ax.fill_between(grid / 1000.0, lo, hi, color=fill, alpha=0.55, linewidth=0)
        ax.plot(grid / 1000.0, pt, color=color, linewidth=2.1)
        plotted.append((label, float(pt[-1]), color))

    label_ys = _spread_labels([y for _, y, _ in plotted])
    x_end = max_tokens / 1000.0
    for (label, y_true, color), y_txt in zip(plotted, label_ys):
        ax.plot([x_end + 1.0, x_end + 4.0], [y_true, y_txt], color=color, linewidth=0.9, alpha=0.7, clip_on=False)
        ax.text(
            x_end + 5.5,
            y_txt,
            f"{label}  {y_true:.2f}",
            color=color,
            fontsize=9.0,
            fontweight="bold",
            va="center",
            ha="left",
            clip_on=False,
        )

    ax.set_xlim(0, x_end)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Output tokens (k)", color=INK, fontsize=10)
    ax.set_ylabel("Core score", color=INK, fontsize=10)
    ax.text(0.0, 1.10, "Score vs token budget", transform=ax.transAxes, color=INK, fontsize=12, fontweight="bold")
    ax.text(0.0, 1.04, "Paired core jobs, 90% CI", transform=ax.transAxes, color=MUTED, fontsize=8.8)
    ax.grid(True, axis="y", color=RULE, linewidth=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.09, right=0.71, top=0.84, bottom=0.14)
    fig.savefig(out_png, facecolor=PAPER)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot retained Core Jobs score vs output-token budget.")
    p.add_argument("--series", nargs="+", required=True, help="Pairs of Label=path/to/synth_episodes.jsonl")
    p.add_argument("--out", required=True, help="Output PNG path.")
    p.add_argument("--max-tokens", type=int, default=160000)
    args = p.parse_args()
    parsed = []
    for item in args.series:
        lbl, path_s = item.split("=", 1)
        parsed.append((lbl, Path(path_s)))
    plot_retained_scores(parsed, Path(args.out), max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
