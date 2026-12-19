"""Generate the two-panel zero-shot baseline figure directly from episodes.jsonl logs.

Layout follows restrained editorial figure craft:
- Panel A: Seven-model summary split into two harness blocks (native CLI vs 4-tool loop),
  showing Job (8) mean with 90% clustered bootstrap CI and Core (20) tick
- Panel B: Single-hue 20 x 7 per-task heatmap ordered hardest-first within Job and Skill,
  plus a single text row for the 8 calibration checks
- Intentional typography (Lato + JetBrains Mono), selectable-text SVG/PDF, 300 dpi PNG
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from sem_env.scorecard import load_episodes
from sem_env.tasks import ALL_TASK_SLUGS, TASK_SPECS

SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_300 = "#CBD5E1"
SLATE_200 = "#E2E8F0"
SLATE_100 = "#F1F5F9"
SLATE_50 = "#F8FAFC"
BLUE_700 = "#1D4ED8"
BLUE_600 = "#2563EB"
BLUE_400 = "#60A5FA"
BLUE_200 = "#BFDBFE"
BLUE_100 = "#DBEAFE"


def _short_task(slug: str) -> str:
    return slug.split("/", 1)[1] if "/" in slug else slug


def _bootstrap_tier_ci(
    eps: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return (mean, lo_90, hi_90) via clustered bootstrap over (task, seed) instances."""
    by_inst: dict[tuple[str, int], list[float]] = defaultdict(list)
    for e in eps:
        by_inst[(str(e["task"]), int(e["seed"]))].append(float(e.get("score", 0.0)))
    if not by_inst:
        return 0.0, 0.0, 0.0
    inst_means = np.array([float(np.mean(v)) for v in by_inst.values()], dtype=np.float64)
    point = float(np.mean(inst_means))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(inst_means), size=(n_boot, len(inst_means)))
    boot = np.mean(inst_means[draws], axis=1)
    return point, float(np.percentile(boot, 5.0)), float(np.percentile(boot, 95.0))


def _load_model_entry(label: str, path: Path, harness: str) -> tuple[dict[str, Any], int]:
    job_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "job"]
    skill_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "skill"]
    gate_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "prerequisite"]

    raw_eps, _gross = load_episodes(path)
    valid = [e for e in raw_eps if not e.get("error")]
    infra_errs = len(raw_eps) - len(valid)

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in valid:
        by_task[str(e["task"])].append(e)

    job_eps = [e for e in valid if TASK_SPECS[str(e["task"])].capability_tier == "job"]
    core_eps = [e for e in valid if TASK_SPECS[str(e["task"])].capability_tier in ("job", "skill")]
    job_means = [float(np.mean([float(e["score"]) for e in by_task[s]])) for s in job_slugs if by_task.get(s)]
    skill_means = [float(np.mean([float(e["score"]) for e in by_task[s]])) for s in skill_slugs if by_task.get(s)]
    core_means = job_means + skill_means
    gate_means = {s: float(np.mean([float(e["score"]) for e in by_task[s]])) for s in gate_slugs if by_task.get(s)}
    gate_pass = sum(1 for v in gate_means.values() if v >= 0.95)

    _, job_lo, job_hi = _bootstrap_tier_ci(job_eps)
    job_mean = float(np.mean(job_means)) if job_means else 0.0
    skill_mean = float(np.mean(skill_means)) if skill_means else 0.0
    core_mean = float(np.mean(core_means)) if core_means else 0.0
    core_n_per_task = int(round(len(core_eps) / max(1, len(core_means)))) if core_means else 0

    return (
        {
            "label": label,
            "harness": harness,
            "by_task": by_task,
            "job_mean": job_mean,
            "job_lo": job_lo,
            "job_hi": job_hi,
            "skill_mean": skill_mean,
            "core_mean": core_mean,
            "gate_pass": gate_pass,
            "gate_total": len(gate_means),
            "core_n_per_task": core_n_per_task,
        },
        infra_errs,
    )


def render_figure(
    model_entries: list[tuple[str, Path, str]],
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

    job_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "job"]
    skill_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "skill"]

    loaded: list[dict[str, Any]] = []
    infra_errors_total = 0
    for label, path, harness in model_entries:
        rec, errs = _load_model_entry(label, path, harness)
        loaded.append(rec)
        infra_errors_total += errs

    native_models = sorted([m for m in loaded if m["harness"] == "native_cli"], key=lambda x: x["job_mean"], reverse=True)
    loop_models = sorted([m for m in loaded if m["harness"] != "native_cli"], key=lambda x: x["job_mean"], reverse=True)
    ordered = native_models + loop_models

    fig = plt.figure(figsize=(15.0, 9.0), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.32], wspace=0.40, left=0.115, right=0.975, top=0.785, bottom=0.105)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---------------- PANEL A: Two-Block Summary (Job Mean + 90% CI, Core Tick) ----------------
    row_ys: list[tuple[dict[str, Any], float]] = []
    block_headers: list[tuple[str, float]] = []
    y_cur = 0.0
    if native_models:
        n_nat = native_models[0]["core_n_per_task"]
        block_headers.append((f"NATIVE CLI  ({n_nat} EPISODES / CORE TASK)", y_cur - 0.72))
        for m in native_models:
            row_ys.append((m, y_cur))
            y_cur += 1.0
    if native_models and loop_models:
        y_cur += 0.95
    if loop_models:
        n_lp = loop_models[0]["core_n_per_task"]
        block_headers.append((f"SANDBOXED 4-TOOL LOOP  ({n_lp} EPISODES / CORE TASK)", y_cur - 0.72))
        for m in loop_models:
            row_ys.append((m, y_cur))
            y_cur += 1.0

    ax_a.axvline(0.80, color=SLATE_300, ls="--", lw=1.0, zorder=1)
    ax_a.text(0.812, -1.08, "pass 0.80", fontsize=7.6, color=SLATE_500, va="center")

    for hdr, hy in block_headers:
        ax_a.text(0.0, hy, hdr, fontsize=7.2, fontweight="bold", color=SLATE_500, va="center", ha="left")

    for idx, (m, y) in enumerate(row_ys):
        if idx % 2 == 0:
            ax_a.axhspan(y - 0.44, y + 0.44, color=SLATE_50, zorder=0)
        is_native = m["harness"] == "native_cli"
        # 90% clustered bootstrap interval for Job (8)
        ax_a.plot([m["job_lo"], m["job_hi"]], [y, y], color=BLUE_400 if is_native else BLUE_600, lw=2.0, alpha=0.85, zorder=3)
        # Subtle tick for Core (20)
        ax_a.plot([m["core_mean"], m["core_mean"]], [y - 0.21, y + 0.21], color=SLATE_700, lw=1.7, zorder=4)
        # Large Job (8) marker: hollow for native CLI, filled for 4-tool loop
        ax_a.scatter(
            [m["job_mean"]],
            [y],
            facecolor="white" if is_native else BLUE_600,
            edgecolor=BLUE_700,
            marker="o",
            s=76,
            linewidth=1.8,
            zorder=5,
        )
        # Clean right-hand numeric column (Job | Core)
        ax_a.text(
            1.05,
            y,
            f"{m['job_mean']:.2f}   {m['core_mean']:.2f}",
            fontsize=8.2,
            fontfamily="monospace",
            color=SLATE_900 if is_native else SLATE_700,
            va="center",
            ha="left",
        )

    ax_a.text(1.05, -1.08, "Job", fontsize=7.6, fontweight="bold", color=SLATE_500, va="center", ha="left")
    ax_a.text(1.225, -1.08, "Core", fontsize=7.6, fontweight="bold", color=SLATE_500, va="center", ha="left")

    ax_a.set_yticks([y for _, y in row_ys])
    ax_a.set_yticklabels([m["label"] for m, _ in row_ys], fontsize=8.8, color=SLATE_900)
    ax_a.set_ylim(y_cur + 0.15, -1.45)
    ax_a.set_xlim(-0.02, 1.38)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.grid(axis="x", color=SLATE_100, lw=0.7, zorder=0)
    ax_a.tick_params(axis="y", length=0, pad=7)
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlabel("Mean score (circle = Job 8 with 90% CI; tick = Core 20)", fontsize=8.6, color=SLATE_700, labelpad=8)

    # Minimal legend in the open lower-right area of Panel A
    h_nat = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=BLUE_700, markeredgewidth=1.8, markersize=7, label="Job (8), native CLI")
    h_lp = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE_600, markeredgecolor=BLUE_700, markeredgewidth=1.5, markersize=7, label="Job (8), 4-tool loop")
    h_core = plt.Line2D([0], [0], marker="|", color="none", markeredgecolor=SLATE_700, markeredgewidth=1.8, markersize=9, label="Core (20) mean")
    leg = ax_a.legend(
        handles=[h_nat, h_lp, h_core],
        loc="lower right",
        bbox_to_anchor=(0.74, 0.015),
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_200,
        fontsize=7.6,
        borderpad=0.5,
        handletextpad=0.4,
    )
    for t in leg.get_texts():
        t.set_color(SLATE_700)

    # ---------------- PANEL B: 20 x 7 Single-Hue Heatmap + Gate 8 Row ----------------
    def _sort_hardest_first(slugs: list[str]) -> list[str]:
        def key(s: str) -> float:
            vals = [float(np.mean([float(e["score"]) for e in m["by_task"][s]])) for m in ordered if m["by_task"].get(s)]
            return float(np.mean(vals)) if vals else 0.0
        return sorted(slugs, key=key)

    sorted_job = _sort_hardest_first(job_slugs)
    sorted_skill = _sort_hardest_first(skill_slugs)

    # Column x-positions with a clean gap between native CLI and 4-tool loop blocks
    col_xs: list[float] = []
    x_cur = 0.0
    for idx, m in enumerate(ordered):
        if native_models and loop_models and idx == len(native_models):
            x_cur += 0.45
        col_xs.append(x_cur)
        x_cur += 1.0

    # Row y-positions with whitespace bands between Job, Skill, and Gate 8
    hm_rows: list[tuple[str, str, float]] = []
    hm_headers: list[tuple[str, float]] = []
    ry = 0.0
    hm_headers.append(("LONG-HORIZON JOBS (8)", ry - 0.80))
    for s in sorted_job:
        hm_rows.append((s, _short_task(s), ry))
        ry += 1.0
    ry += 1.15
    hm_headers.append(("TARGETED MICROSCOPY SKILLS (12)", ry - 0.80))
    for s in sorted_skill:
        hm_rows.append((s, _short_task(s), ry))
        ry += 1.0
    ry += 1.05
    hm_headers.append(("CALIBRATION CHECKS (8)", ry - 0.72))
    gate_ry = ry
    hm_rows.append(("__GATE__", "checks >= 0.95", gate_ry))

    cmap = mcolors.LinearSegmentedColormap.from_list("sem_blue", [SLATE_50, BLUE_100, BLUE_400, BLUE_700])
    cell_w, cell_h = 0.90, 0.84

    for slug, _lbl, y in hm_rows:
        if slug == "__GATE__":
            for m, cx in zip(ordered, col_xs):
                txt = f"{m['gate_pass']}/{m['gate_total']}"
                ax_b.text(
                    cx,
                    y,
                    txt,
                    fontsize=8.2,
                    fontweight="bold",
                    color=SLATE_900 if m["gate_pass"] == m["gate_total"] else "#B91C1C",
                    va="center",
                    ha="center",
                )
            continue
        for m, cx in zip(ordered, col_xs):
            eps = m["by_task"].get(slug)
            if not eps:
                continue
            val = float(np.mean([float(e["score"]) for e in eps]))
            rect = plt.Rectangle(
                (cx - cell_w / 2.0, y - cell_h / 2.0),
                cell_w,
                cell_h,
                facecolor=cmap(np.clip(val, 0.0, 1.0)),
                edgecolor="white",
                linewidth=0.8,
                zorder=2,
            )
            ax_b.add_patch(rect)
            ax_b.text(
                cx,
                y,
                f"{val:.2f}",
                fontsize=7.3,
                fontfamily="monospace",
                color="white" if val >= 0.62 else SLATE_900,
                va="center",
                ha="center",
                zorder=3,
            )

    for hdr, hy in hm_headers:
        ax_b.text(-0.52, hy, hdr, fontsize=7.1, fontweight="bold", color=SLATE_500, va="center", ha="left")

    # Block brackets cleanly above Panel B top column labels using x-data / y-axes transform
    xtrans = ax_b.get_xaxis_transform()
    if native_models:
        nx0, nx1 = col_xs[0] - 0.42, col_xs[len(native_models) - 1] + 0.42
        ax_b.plot([nx0, nx1], [1.072, 1.072], transform=xtrans, color=SLATE_300, lw=1.1, clip_on=False)
        ax_b.text(0.5 * (nx0 + nx1), 1.084, f"Native CLI (n={native_models[0]['core_n_per_task']})", transform=xtrans, fontsize=7.5, fontweight="bold", color=SLATE_500, ha="center", va="bottom", clip_on=False)
    if loop_models:
        lx0, lx1 = col_xs[len(native_models)] - 0.42, col_xs[-1] + 0.42
        ax_b.plot([lx0, lx1], [1.072, 1.072], transform=xtrans, color=SLATE_300, lw=1.1, clip_on=False)
        ax_b.text(0.5 * (lx0 + lx1), 1.084, f"4-tool loop (n={loop_models[0]['core_n_per_task']})", transform=xtrans, fontsize=7.5, fontweight="bold", color=SLATE_500, ha="center", va="bottom", clip_on=False)

    short_col_labels = [
        m["label"]
        .replace("Gemini 4 Neon", "Gemini 4\nNeon")
        .replace("GPT 6.2 Sol", "GPT 6.2\nSol")
        .replace("Claude Sonnet 5.5", "Claude\nSonnet 5.5")
        .replace("DeepSeek-V4.1-Flash", "DeepSeek\nV4.1-Flash")
        .replace("Mistral-5-Flash", "Mistral\n5-Flash")
        .replace("Qwen4-35B-A3B", "Qwen4\n35B-A3B")
        .replace("Inkling-2-Mini", "Inkling\n2-Mini")
        for m in ordered
    ]
    ax_b.set_xticks(col_xs)
    ax_b.set_xticklabels(short_col_labels, fontsize=7.4, color=SLATE_700)
    ax_b.xaxis.tick_top()
    ax_b.tick_params(axis="x", length=0, pad=5)

    ax_b.set_yticks([r[2] for r in hm_rows])
    ax_b.set_yticklabels([r[1] for r in hm_rows], fontsize=7.5, fontfamily="monospace", color=SLATE_700)
    ax_b.tick_params(axis="y", length=0, pad=6)
    ax_b.set_xlim(-0.55, col_xs[-1] + 0.55)
    ax_b.set_ylim(gate_ry + 0.72, -1.35)
    for sp in ("top", "right", "bottom", "left"):
        ax_b.spines[sp].set_visible(False)

    # Align both panel headers on the exact same horizontal baseline
    fig.text(ax_a.get_position().x0, 0.872, "A  Summary by harness block", fontsize=10.5, fontweight="bold", color=SLATE_900, ha="left", va="bottom")
    fig.text(ax_b.get_position().x0, 0.872, "B  Per-task mean score (hardest first within tier)", fontsize=10.5, fontweight="bold", color=SLATE_900, ha="left", va="bottom")

    # Narrative title + subtitle + honest caption
    full_gate = sum(1 for m in ordered if m["gate_pass"] == m["gate_total"])
    top_job = max(m["job_mean"] for m in ordered)
    loop_jobs = [m["job_mean"] for m in loop_models]
    fig.text(
        0.04,
        0.955,
        "Zero-Shot SEM Characterization Baselines",
        fontsize=13.8,
        fontweight="bold",
        color=SLATE_900,
    )
    if loop_jobs and native_models:
        sub = (
            f"{full_gate} of {len(ordered)} models clear all 8 calibration checks; long-horizon job scores span "
            f"{min(loop_jobs):.2f} to {max(loop_jobs):.2f} in the 4-tool loop and up to {top_job:.2f} in native CLIs"
        )
    else:
        sub = f"{full_gate} of {len(ordered)} models clear all 8 calibration checks; long-horizon job scores reach {top_job:.2f}"
    fig.text(0.04, 0.916, sub, fontsize=9.3, color=SLATE_500)

    fig.text(
        0.04,
        0.024,
        f"Zero-shot scores on 28 synthetic SEM tasks with no training ({infra_errors_total} infrastructure errors). Hollow markers are native CLI runs (2 episodes per core task, 1 per calibration check);\n"
        "filled markers are sandboxed 4-tool loop runs (4 episodes per task). Because harnesses differ, compare models within each block. Real-micrograph transfer is reported separately.",
        fontsize=7.5,
        color=SLATE_500,
        linespacing=1.42,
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

    return {
        "infra_errors_excluded": infra_errors_total,
        "models": {
            m["label"]: {
                "harness": m["harness"],
                "job_mean": round(m["job_mean"], 4),
                "job_ci90": [round(m["job_lo"], 4), round(m["job_hi"], 4)],
                "skill_mean": round(m["skill_mean"], 4),
                "core_mean": round(m["core_mean"], 4),
                "gate_passed": f"{m['gate_pass']}/{m['gate_total']}",
            }
            for m in ordered
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plot zero-shot sem_env baseline figure from episodes.jsonl logs.")
    p.add_argument(
        "--native",
        action="append",
        default=[],
        help="Native CLI model formatted as 'DisplayName=/path/to/synth_episodes.jsonl'. Repeatable.",
    )
    p.add_argument(
        "--model",
        action="append",
        default=[],
        help="Sandboxed 4-tool loop model formatted as 'DisplayName=/path/to/synth_episodes.jsonl'. Repeatable.",
    )
    p.add_argument("--out-png", required=True)
    p.add_argument("--out-svg", default=None)
    p.add_argument("--out-pdf", default=None)
    args = p.parse_args()

    entries: list[tuple[str, Path, str]] = []
    for item in args.native:
        name, path_s = item.split("=", 1)
        entries.append((name.strip(), Path(path_s.strip()), "native_cli"))
    for item in args.model:
        name, path_s = item.split("=", 1)
        entries.append((name.strip(), Path(path_s.strip()), "4tool_loop"))
    if not entries:
        raise SystemExit("Supply at least one --native or --model entry.")

    stats = render_figure(
        entries,
        Path(args.out_png),
        Path(args.out_svg) if args.out_svg else None,
        Path(args.out_pdf) if args.out_pdf else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
