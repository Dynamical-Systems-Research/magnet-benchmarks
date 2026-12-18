"""Generate the two-panel zero-shot baseline figure directly from episodes.jsonl logs.

Design principles follow editorial scientific figure craft:
- Intentional typography (IBM Plex Sans + IBM Plex Mono for literal task slugs/numbers)
- Tailwind v4 OKLCH-calibrated high-contrast palette with paired 400-fill / 600-outline shades
- Perceptual grouping via whitespace bands rather than heavy dividers
- Clear visual hierarchy (subtle raw episode dots beneath crisp model-mean markers)
- Standalone visual narrative with selectable-text vector export (SVG/PDF) + 300 dpi PNG
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from sem_env.scorecard import load_episodes
from sem_env.tasks import ALL_TASK_SLUGS, TASK_SPECS

# Tailwind v4 OKLCH-calibrated wide-contrast palette: 600 stroke/outline, 400 fill, 200 CI band
MODEL_PALETTE = [
    {"c600": "#2563EB", "c400": "#60A5FA", "c200": "#BFDBFE", "marker": "o"},  # blue
    {"c600": "#D97706", "c400": "#FBBF24", "c200": "#FDE68A", "marker": "s"},  # amber
    {"c600": "#0D9488", "c400": "#2DD4BF", "c200": "#99F6E4", "marker": "^"},  # teal
    {"c600": "#E11D48", "c400": "#FB7185", "c200": "#FECDD3", "marker": "D"},  # rose
    {"c600": "#7C3AED", "c400": "#A78BFA", "c200": "#DDD6FE", "marker": "v"},  # violet
]

SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_300 = "#CBD5E1"
SLATE_100 = "#F1F5F9"
SLATE_50 = "#F8FAFC"


def _short_task(slug: str) -> str:
    return slug.split("/", 1)[1] if "/" in slug else slug


def _short_model(name: str) -> str:
    return name.split("-", 1)[0]


def _fmt_tokens(val: float) -> str:
    if val >= 1000:
        k = val / 1000.0
        return f"{k:.0f}k" if k >= 10 else f"{k:.1f}k"
    return f"{val:.0f}"


def _bootstrap_budget_curve(
    eps: list[dict[str, Any]],
    grid: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute R(b) and 90% CI via clustered bootstrap over (task, seed) pairs."""
    by_inst: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for e in eps:
        by_inst[(str(e["task"]), int(e["seed"]))].append(
            (float(e.get("score", 0.0)), float(e.get("completion_tokens", 0.0)))
        )
    keys = sorted(by_inst.keys())
    n_inst = len(keys)
    inst_mat = np.zeros((n_inst, len(grid)), dtype=np.float64)
    for idx, k in enumerate(keys):
        pairs = by_inst[k]
        sc = np.array([p[0] for p in pairs], dtype=np.float64)[:, None]
        tk = np.array([p[1] for p in pairs], dtype=np.float64)[:, None]
        inst_mat[idx] = np.mean(sc * (tk <= grid[None, :]), axis=0)

    point = np.mean(inst_mat, axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_inst, size=(n_boot, n_inst))
    boot_means = np.mean(inst_mat[draws], axis=1)
    lo = np.percentile(boot_means, 5.0, axis=0)
    hi = np.percentile(boot_means, 95.0, axis=0)
    return point, lo, hi


def _spread_labels(ys: list[float], min_gap: float = 0.056, lo: float = 0.04, hi: float = 0.96) -> list[float]:
    order = np.argsort(ys)
    placed = [0.0] * len(ys)
    cur = lo - min_gap
    for idx in order:
        y = max(float(ys[idx]), cur + min_gap)
        placed[idx] = y
        cur = y
    overflow = max(placed) - hi if placed else 0.0
    if overflow > 0:
        placed = [max(lo, y - overflow) for y in placed]
    return placed


def render_figure(
    model_entries: list[tuple[str, Path]],
    out_png: Path,
    out_svg: Path | None = None,
    out_pdf: Path | None = None,
) -> dict[str, Any]:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Lato", "IBM Plex Sans", "DejaVu Sans"],
        "font.monospace": ["JetBrains Mono", "IBM Plex Mono", "DejaVu Sans Mono"],
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": SLATE_300,
        "xtick.color": SLATE_500,
        "ytick.color": SLATE_700,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    core_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier in ("job", "skill")]
    job_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "job"]
    skill_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "skill"]
    gate_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "prerequisite"]

    loaded: list[dict[str, Any]] = []
    infra_errors_total = 0

    for idx, (label, path) in enumerate(model_entries):
        raw_eps, _gross = load_episodes(path)
        valid = [e for e in raw_eps if not e.get("error")]
        infra_errors_total += len(raw_eps) - len(valid)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in valid:
            by_task[str(e["task"])].append(e)
        core_eps = [e for e in valid if TASK_SPECS[str(e["task"])].capability_tier in ("job", "skill")]
        gate_means = {
            s: float(np.mean([float(e["score"]) for e in by_task[s]]))
            for s in gate_slugs
            if by_task.get(s)
        }
        gate_pass = sum(1 for v in gate_means.values() if v >= 0.95)
        trunc_rate = float(np.mean([bool(e.get("truncated", False)) for e in core_eps])) if core_eps else 0.0
        loaded.append({
            "label": label,
            "short": _short_model(label),
            "pal": MODEL_PALETTE[idx % len(MODEL_PALETTE)],
            "valid": valid,
            "by_task": by_task,
            "core_eps": core_eps,
            "gate_pass": gate_pass,
            "gate_total": len(gate_means),
            "trunc_rate": trunc_rate,
        })

    common_core = [s for s in core_slugs if all(m["by_task"].get(s) for m in loaded)]
    common_set = set(common_core)
    for m in loaded:
        m["core_common_eps"] = [e for e in m["core_eps"] if str(e["task"]) in common_set]

    all_toks = [
        float(e.get("completion_tokens", 0.0))
        for m in loaded
        for e in m["core_common_eps"]
        if float(e.get("completion_tokens", 0.0)) > 0
    ]
    lo_tok = max(1000.0, min(all_toks) * 0.85) if all_toks else 1000.0
    hi_tok = max(all_toks) * 1.12 if all_toks else 150000.0
    grid = np.geomspace(lo_tok, hi_tok, 260)

    fig = plt.figure(figsize=(14.4, 8.2), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.10], wspace=0.44, left=0.055, right=0.975, top=0.835, bottom=0.125)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---------------- PANEL A: Reward Retained Under Per-Episode Token Budget ----------------
    ax_a.axhline(0.80, color=SLATE_300, ls="--", lw=1.0, zorder=1)
    ax_a.text(lo_tok * 1.08, 0.815, "task pass threshold (0.80)", fontsize=7.6, color=SLATE_500, va="bottom")

    right_y_vals: list[float] = []
    right_meta: list[tuple[str, float, str]] = []
    stats_out: dict[str, Any] = {"common_core_tasks": len(common_core), "infra_errors_excluded": infra_errors_total, "models": {}}

    for m in loaded:
        eps = m["core_common_eps"]
        pal = m["pal"]
        point, lo, hi = _bootstrap_budget_curve(eps, grid)
        final_r = float(point[-1])
        knee_idx = min(int(np.searchsorted(point, 0.90 * final_r)), len(grid) - 1)
        knee_tok = float(grid[knee_idx])
        knee_r = float(point[knee_idx])

        ax_a.fill_between(grid, lo, hi, color=pal["c200"], alpha=0.35, linewidth=0, zorder=2)
        leg_lbl = f"{m['label']}  |  90% @ {_fmt_tokens(knee_tok)}, trunc {100.0 * m['trunc_rate']:.0f}%"
        ax_a.step(grid, point, where="post", color=pal["c600"], lw=2.2, label=leg_lbl, zorder=4)
        ax_a.scatter(
            [knee_tok],
            [knee_r],
            facecolor=pal["c400"],
            edgecolor=pal["c600"],
            marker=pal["marker"],
            s=62,
            linewidth=1.4,
            zorder=6,
        )
        right_y_vals.append(final_r)
        right_meta.append((m["short"], final_r, pal["c600"]))

        job_means = [float(np.mean([e["score"] for e in m["by_task"][s]])) for s in job_slugs if m["by_task"].get(s)]
        skill_means = [float(np.mean([e["score"] for e in m["by_task"][s]])) for s in skill_slugs if m["by_task"].get(s)]
        stats_out["models"][m["label"]] = {
            "core_mean": round(final_r, 4),
            "job_mean": round(float(np.mean(job_means)), 4) if job_means else None,
            "skill_mean": round(float(np.mean(skill_means)), 4) if skill_means else None,
            "gate_passed": f"{m['gate_pass']}/{m['gate_total']}",
            "knee_90_tokens": round(knee_tok, 0),
            "trunc_rate": round(m["trunc_rate"], 4),
        }

    placed_ys = _spread_labels(right_y_vals, min_gap=0.048, lo=0.04, hi=0.94)
    for (short_name, val, col), py in zip(right_meta, placed_ys):
        ax_a.plot([hi_tok, hi_tok * 1.05], [val, py], color=col, lw=0.8, alpha=0.55)
        ax_a.text(
            hi_tok * 1.07,
            py,
            f"{short_name} {val:.2f}",
            color=col,
            fontsize=8.3,
            fontweight="bold",
            va="center",
            ha="left",
        )

    ax_a.set_xscale("log")
    ax_a.set_xlim(lo_tok, hi_tok * 2.15)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: _fmt_tokens(x)))
    ax_a.yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax_a.grid(axis="y", color=SLATE_100, lw=0.8, zorder=0)
    ax_a.grid(axis="x", which="major", color=SLATE_100, lw=0.6, zorder=0)
    ax_a.set_xlabel("Per-episode generated-token budget (log scale)", fontsize=9.0, color=SLATE_700, labelpad=7)
    ax_a.set_ylabel(f"Mean score retained ({len(common_core)} core tasks)", fontsize=9.0, color=SLATE_700, labelpad=6)
    ax_a.set_title("A  Score retained under a per-episode token budget", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=12)
    leg = ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_100,
        framealpha=0.95,
        fontsize=7.8,
        handlelength=1.8,
        borderpad=0.6,
        labelspacing=0.45,
    )
    for txt in leg.get_texts():
        txt.set_color(SLATE_700)

    # ---------------- PANEL B: Per-Task Capability Profile (Whitespace-Grouped) ----------------
    def _sort_group(slugs: list[str]) -> list[str]:
        def key(s: str) -> float:
            vals = [float(np.mean([e["score"] for e in m["by_task"][s]])) for m in loaded if m["by_task"].get(s)]
            return float(np.mean(vals)) if vals else -1.0
        return sorted(slugs, key=key, reverse=True)

    sorted_job = _sort_group(job_slugs)
    sorted_skill = _sort_group(skill_slugs)

    # Generous whitespace gaps for perceptual grouping (Sophie Wang layout principle)
    row_specs: list[tuple[str, str, float]] = []
    group_headers: list[tuple[str, float]] = []

    y_cur = 0.0
    group_headers.append(("LONG-HORIZON MAPPING AND REPAIR (8)", y_cur - 0.85))
    for s in sorted_job:
        row_specs.append((s, _short_task(s), y_cur))
        y_cur += 1.0

    y_cur += 1.45
    group_headers.append(("TARGETED MICROSCOPY SKILLS (12)", y_cur - 0.85))
    for s in sorted_skill:
        row_specs.append((s, _short_task(s), y_cur))
        y_cur += 1.0

    y_cur += 1.45
    group_headers.append(("CALIBRATION CHECKS (8)", y_cur - 0.85))
    gate_y = y_cur
    row_specs.append(("__GATE__", "checks >= 0.95", gate_y))

    ax_b.axvline(0.80, color=SLATE_300, ls="--", lw=1.0, zorder=1)
    ax_b.text(0.815, -1.25, "pass 0.80", fontsize=7.5, color=SLATE_500, va="center")

    for hdr, hy in group_headers:
        ax_b.text(-0.02, hy, hdr, fontsize=7.2, fontweight="bold", color=SLATE_500, va="center", ha="left")

    n_mod = len(loaded)
    offsets = np.linspace(-0.22, 0.22, n_mod) if n_mod > 1 else [0.0]

    for r_idx, (slug, _lbl, y) in enumerate(row_specs):
        # Delicate alternating row shading instead of harsh gridlines
        if r_idx % 2 == 0:
            ax_b.axhspan(y - 0.48, y + 0.48, color=SLATE_50, zorder=0)
        if slug == "__GATE__":
            gate_offs = np.linspace(-0.42, 0.42, n_mod) if n_mod > 1 else [0.0]
            for mi, m in enumerate(loaded):
                pal = m["pal"]
                frac = m["gate_pass"] / max(1, m["gate_total"])
                yy = y + float(gate_offs[mi])
                ax_b.scatter(
                    [frac],
                    [yy],
                    facecolor=pal["c400"],
                    edgecolor=pal["c600"],
                    marker=pal["marker"],
                    s=46,
                    linewidth=1.2,
                    zorder=5,
                )
                ax_b.text(
                    min(1.035, frac + 0.03),
                    yy,
                    f"{m['gate_pass']}/{m['gate_total']}",
                    fontsize=7.2,
                    fontfamily="monospace",
                    color=pal["c600"],
                    va="center",
                )
            continue

        for mi, m in enumerate(loaded):
            eps = m["by_task"].get(slug)
            if not eps:
                continue
            pal = m["pal"]
            sc_vals = [float(e["score"]) for e in eps]
            yy = y + float(offsets[mi])
            # Subordinate raw episodes (400 shade, low alpha) beneath emphasized model mean (400 fill + 600 outline)
            ax_b.scatter(sc_vals, [yy] * len(sc_vals), color=pal["c400"], alpha=0.34, s=15, lw=0, zorder=3)
            ax_b.scatter(
                [float(np.mean(sc_vals))],
                [yy],
                facecolor=pal["c400"],
                edgecolor=pal["c600"],
                marker=pal["marker"],
                s=46,
                linewidth=1.2,
                zorder=5,
            )

    ax_b.set_yticks([r[2] for r in row_specs])
    ax_b.set_yticklabels([r[1] for r in row_specs], fontsize=7.6, fontfamily="monospace", color=SLATE_700)
    ax_b.set_ylim(gate_y + 0.85, -1.6)
    ax_b.set_xlim(-0.04, 1.15)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.tick_params(axis="y", length=0, pad=6)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlabel("Score (light dots = 4 episodes per task; outlined markers = model mean)", fontsize=8.8, color=SLATE_700, labelpad=7)
    ax_b.set_title("B  Per-task scores across core tasks and calibration checks", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=12)

    # Standalone narrative title + quantitative subtitle (plain public-facing language)
    core_vals = [stats_out["models"][m["label"]]["core_mean"] for m in loaded]
    full_gate = sum(1 for m in loaded if m["gate_pass"] == m["gate_total"])
    fig.text(
        0.055,
        0.955,
        "Zero-Shot SEM Characterization Baselines",
        fontsize=13.5,
        fontweight="bold",
        color=SLATE_900,
    )
    fig.text(
        0.055,
        0.916,
        f"{full_gate} of {len(loaded)} models pass all 8 calibration checks, while mean scores across the 20 core tasks plateau at "
        f"{min(core_vals):.2f} to {max(core_vals):.2f} before RL training",
        fontsize=9.3,
        color=SLATE_500,
    )
    fig.text(
        0.055,
        0.025,
        f"Zero-shot synthetic benchmark with no training (4 episodes per task; {infra_errors_total} infrastructure errors). Outlined markers in Panel A mark 90% of final score.\n"
        "Panel A counts over-budget episodes as 0 (conservative lower bound) with 90% clustered bootstrap confidence bands (2,000 resamples). Real-micrograph transfer is reported separately.",
        fontsize=7.4,
        color=SLATE_500,
        linespacing=1.4,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, facecolor="white")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    return stats_out


def main() -> None:
    p = argparse.ArgumentParser(description="Plot zero-shot sem_env baseline figure from episodes.jsonl logs.")
    p.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model entry formatted as 'DisplayName=/path/to/synth_episodes.jsonl'. Repeatable.",
    )
    p.add_argument("--out-png", required=True)
    p.add_argument("--out-svg", default=None)
    p.add_argument("--out-pdf", default=None)
    args = p.parse_args()

    entries: list[tuple[str, Path]] = []
    for item in args.model:
        name, path_s = item.split("=", 1)
        entries.append((name.strip(), Path(path_s.strip())))

    stats = render_figure(
        entries,
        Path(args.out_png),
        Path(args.out_svg) if args.out_svg else None,
        Path(args.out_pdf) if args.out_pdf else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
