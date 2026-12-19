"""Generate the zero-shot reward curve figure directly from episodes.jsonl logs.

Shows mean score retained under a per-episode output-token budget across the 20 core
tasks, split cleanly into Native CLI and Sandboxed four-tool loop panels on warm
archival paper (#FAFAF8) using a restrained slate, charcoal, and copper palette.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

from sem_env.scorecard import load_episodes
from sem_env.tasks import ALL_TASK_SLUGS, TASK_SPECS

PAPER = "#FAFAF8"
RULE = "#E5E5E3"
INK = "#1A1A1A"
MUTED = "#4A4A4A"
SLATE = "#3D5A80"
SLATE_MID = "#6F8BAE"
COPPER = "#B87333"
AXIS = "#C9C9C5"

STONE = "#76746E"

CURVE_PALETTE = [
    (SLATE, "#D8E2EC"),
    (INK, "#DFDFDC"),
    (SLATE_MID, "#E2E9F0"),
    (STONE, "#E7E6E2"),
    (COPPER, "#F2E2D2"),
]


def _register_local_fonts() -> None:
    font_dir = Path.home() / ".fonts"
    for fname in ("SourceSans3-Regular.ttf", "SourceSans3-Semibold.ttf", "JetBrainsMono-Regular.ttf"):
        fpath = font_dir / fname
        if fpath.exists():
            try:
                fm.fontManager.addfont(str(fpath))
            except Exception:
                pass


def _fmt_tokens(val: float) -> str:
    if val >= 1000:
        k = val / 1000.0
        return f"{k:.0f}k" if k >= 10 else f"{k:.1f}k"
    return f"{val:.0f}"


def _short_label(name: str) -> str:
    return (
        name.replace("Muse-Glimmer-1.5", "Muse 1.5")
        .replace("DeepSeek-V4.1-Flash", "DeepSeek V4.1")
        .replace("Mistral-5-Flash", "Mistral 5")
        .replace("Qwen4-35B-A3B", "Qwen4 35B")
        .replace("Inkling-2-Mini", "Inkling 2")
        .replace("Claude Sonnet 5.5", "Sonnet 5.5")
    )


def _bootstrap_budget_curve(
    eps: list[dict[str, Any]],
    grid: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute R(b) and 90% CI via clustered bootstrap over (task, seed) instances."""
    by_inst: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for e in eps:
        by_inst[(str(e["task"]), int(e["seed"]))].append(
            (float(e.get("score", 0.0)), float(e.get("completion_tokens", 0.0)))
        )
    keys = sorted(by_inst.keys())
    if not keys:
        z = np.zeros(len(grid), dtype=np.float64)
        return z, z, z
    inst_mat = np.zeros((len(keys), len(grid)), dtype=np.float64)
    for idx, k in enumerate(keys):
        pairs = by_inst[k]
        sc = np.array([p[0] for p in pairs], dtype=np.float64)[:, None]
        tk = np.array([p[1] for p in pairs], dtype=np.float64)[:, None]
        inst_mat[idx] = np.mean(sc * (tk <= grid[None, :]), axis=0)
    point = np.mean(inst_mat, axis=0)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = np.mean(inst_mat[draws], axis=1)
    return point, np.percentile(boot, 5.0, axis=0), np.percentile(boot, 95.0, axis=0)


def _spread_labels(ys: list[float], min_gap: float = 0.105, lo: float = 0.06, hi: float = 0.95) -> list[float]:
    n = len(ys)
    if n == 0:
        return []
    # Clamp label ceiling below the 0.80 pass bar when every curve in the panel finishes under 0.78
    eff_hi = min(hi, 0.755) if max(ys) < 0.78 else hi
    order = list(np.argsort(ys))
    vals = [float(ys[i]) for i in order]
    # Center-preserving relaxation so tight clusters fan symmetrically around their true y-values
    for _ in range(40):
        moved = False
        for k in range(n - 1):
            gap = vals[k + 1] - vals[k]
            if gap < min_gap:
                shift = 0.5 * (min_gap - gap)
                vals[k] -= shift
                vals[k + 1] += shift
                moved = True
        if vals[0] < lo:
            delta = lo - vals[0]
            vals = [v + delta for v in vals]
            moved = True
        if vals[-1] > eff_hi:
            delta = vals[-1] - eff_hi
            vals = [v - delta for v in vals]
            moved = True
        if not moved:
            break
    # Final hard monotonic forward/backward clamp
    vals[0] = max(lo, vals[0])
    for k in range(1, n):
        vals[k] = max(vals[k], vals[k - 1] + min_gap)
    if vals[-1] > eff_hi:
        vals[-1] = eff_hi
        for k in range(n - 2, -1, -1):
            vals[k] = min(vals[k], vals[k + 1] - min_gap)
    placed = [0.0] * n
    for idx, v in zip(order, vals):
        placed[idx] = v
    return placed


def _load_model_entry(label: str, path: Path, harness: str) -> tuple[dict[str, Any], int]:
    job_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "job"]
    skill_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "skill"]
    cal_slugs = [s for s in ALL_TASK_SLUGS if TASK_SPECS[s].capability_tier == "prerequisite"]

    raw_eps, _gross = load_episodes(path)
    valid = [e for e in raw_eps if not e.get("error")]
    infra_errs = len(raw_eps) - len(valid)

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in valid:
        by_task[str(e["task"])].append(e)

    core_eps = [e for e in valid if TASK_SPECS[str(e["task"])].capability_tier in ("job", "skill")]
    job_means = [float(np.mean([float(e["score"]) for e in by_task[s]])) for s in job_slugs if by_task.get(s)]
    skill_means = [float(np.mean([float(e["score"]) for e in by_task[s]])) for s in skill_slugs if by_task.get(s)]
    core_means = job_means + skill_means
    cal_means = {s: float(np.mean([float(e["score"]) for e in by_task[s]])) for s in cal_slugs if by_task.get(s)}
    cal_pass = sum(1 for v in cal_means.values() if v >= 0.95)

    return (
        {
            "label": label,
            "harness": harness,
            "core_eps": core_eps,
            "job_mean": float(np.mean(job_means)) if job_means else 0.0,
            "skill_mean": float(np.mean(skill_means)) if skill_means else 0.0,
            "core_mean": float(np.mean(core_means)) if core_means else 0.0,
            "cal_pass": cal_pass,
            "cal_total": len(cal_means),
            "core_n_per_task": int(round(len(core_eps) / max(1, len(core_means)))) if core_means else 0,
            "trunc_rate": float(np.mean([bool(e.get("truncated", False)) for e in core_eps])) if core_eps else 0.0,
        },
        infra_errs,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_figure(
    model_entries: list[tuple[str, Path, str]],
    out_png: Path,
    out_svg: Path | None = None,
    out_pdf: Path | None = None,
    out_webp: Path | None = None,
) -> dict[str, Any]:
    _register_local_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Source Sans 3", "Lato", "IBM Plex Sans", "DejaVu Sans"],
        "font.monospace": ["JetBrains Mono", "IBM Plex Mono", "DejaVu Sans Mono"],
        "font.style": "normal",
        "mathtext.default": "regular",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    loaded: list[dict[str, Any]] = []
    infra_errors_total = 0
    for label, path, harness in model_entries:
        rec, errs = _load_model_entry(label, path, harness)
        loaded.append(rec)
        infra_errors_total += errs

    native = sorted([m for m in loaded if m["harness"] == "native_cli"], key=lambda x: x["core_mean"], reverse=True)
    loop = sorted([m for m in loaded if m["harness"] != "native_cli"], key=lambda x: x["core_mean"], reverse=True)
    groups: list[tuple[str, list[dict[str, Any]], bool]] = []
    if native:
        n_nat = native[0]["core_n_per_task"]
        groups.append((f"Native CLI ({n_nat} episodes per task)", native, True))
    if loop:
        n_lp = loop[0]["core_n_per_task"]
        groups.append((f"Sandboxed four-tool loop ({n_lp} episodes per task)", loop, False))

    all_toks = [
        float(e.get("completion_tokens", 0.0))
        for m in loaded
        for e in m["core_eps"]
        if float(e.get("completion_tokens", 0.0)) > 0
    ]
    lo_tok = 2000.0
    hi_tok = max(all_toks) * 1.10 if all_toks else 160000.0
    grid = np.geomspace(lo_tok, hi_tok, 260)

    two_panel = len(groups) == 2
    fig = plt.figure(figsize=(11.5, 5.25), dpi=300, facecolor=PAPER)
    fig.text(0.036, 0.956, "Zero-shot score retained under a token budget", fontsize=14.0, fontweight=600, color=INK, ha="left", va="top")

    if two_panel:
        rects = [[0.062, 0.145, 0.335, 0.635], [0.542, 0.145, 0.335, 0.635]]
        hdr_xs = [0.036, 0.516]
        prefixes = ["A  ", "B  "]
    else:
        rects = [[0.072, 0.145, 0.720, 0.635]]
        hdr_xs = [0.036]
        prefixes = [""]

    stats_models: dict[str, Any] = {}

    for idx_g, (title, group, is_native) in enumerate(groups):
        ax = fig.add_axes(rects[idx_g])
        fig.text(
            hdr_xs[idx_g],
            0.818,
            f"{prefixes[idx_g]}{title}",
            fontsize=10.5,
            fontweight=600,
            color=SLATE if is_native else INK,
            ha="left",
            va="bottom",
        )

        ax.axhline(0.80, color=COPPER, ls=(0, (4, 3)), lw=1.0, zorder=1)
        if idx_g == 0:
            ax.text(lo_tok * 1.12, 0.818, "0.80 pass bar", fontsize=8.0, fontweight=600, color=COPPER, va="bottom", ha="left")

        right_ys: list[float] = []
        right_meta: list[tuple[str, float, float, str]] = []

        for m_idx, m in enumerate(group):
            col, fill = CURVE_PALETTE[m_idx % len(CURVE_PALETTE)]
            pt, lo, hi = _bootstrap_budget_curve(m["core_eps"], grid)
            final_r = float(pt[-1])
            knee_idx = min(int(np.searchsorted(pt, 0.90 * final_r)), len(grid) - 1)
            knee_tok = float(grid[knee_idx])
            knee_r = float(pt[knee_idx])

            ax.fill_between(grid, lo, hi, color=fill, alpha=0.45, lw=0, zorder=2)
            ax.step(grid, pt, where="post", color=col, lw=2.0, zorder=4)
            ax.scatter(
                [knee_tok],
                [knee_r],
                facecolor=PAPER if is_native else col,
                edgecolor=col,
                marker="o",
                s=44,
                lw=1.5,
                zorder=6,
            )
            right_ys.append(final_r)
            right_meta.append((m["label"], final_r, m["job_mean"], col))

            stats_models[m["label"]] = {
                "harness": m["harness"],
                "core_mean": round(final_r, 4),
                "job_mean": round(m["job_mean"], 4),
                "skill_mean": round(m["skill_mean"], 4),
                "calibration_passed": f"{m['cal_pass']}/{m['cal_total']}",
                "knee_90_tokens": round(knee_tok, 0),
                "trunc_rate": round(m["trunc_rate"], 4),
            }

        placed = _spread_labels(right_ys, min_gap=0.108, lo=0.06, hi=0.95)
        for (lbl, core_v, job_v, col), py in zip(right_meta, placed):
            ax.plot([hi_tok, hi_tok * 1.09], [core_v, py], color=col, lw=0.8, alpha=0.55, clip_on=False)
            short = _short_label(lbl)
            ax.text(
                hi_tok * 1.15,
                py + 0.015,
                f"{short}  {core_v:.2f}",
                fontsize=8.2,
                fontweight=600,
                color=col,
                va="center",
                ha="left",
                clip_on=False,
            )
            ax.text(
                hi_tok * 1.15,
                py - 0.025,
                f"jobs {job_v:.2f}",
                fontsize=7.3,
                fontfamily="monospace",
                color=MUTED,
                va="center",
                ha="left",
                clip_on=False,
            )

        ax.set_xscale("log")
        ax.set_xlim(lo_tok, hi_tok)
        ax.set_ylim(-0.02, 1.03)
        ax.set_xticks([2000, 5000, 10000, 20000, 50000, 100000])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: _fmt_tokens(x)))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", color=RULE, lw=0.65, zorder=0)
        ax.grid(axis="x", color=RULE, lw=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.3, labelcolor=MUTED, color=AXIS, length=3, width=0.7)
        ax.tick_params(axis="y", labelsize=8.3, labelcolor=MUTED, length=0, pad=6)
        ax.set_xlabel(
            "Reported output-token budget per episode (log scale)" if is_native else "Generated-token budget per episode (log scale)",
            fontsize=8.5,
            color=MUTED,
            labelpad=7,
        )
        if idx_g == 0:
            ax.set_ylabel("Mean score retained", fontsize=8.9, color=MUTED, labelpad=8)
        else:
            ax.set_yticklabels([])

    # Quiet unframed key row cleanly beneath the title across both panels
    fig.legend(
        [
            Line2D([], [], ls="none", marker="o", ms=5.2, mfc=PAPER, mec=SLATE, mew=1.4),
            Line2D([], [], ls="none", marker="o", ms=5.2, mfc=SLATE, mec=SLATE, mew=1.0),
        ],
        ["90% of final score (native CLI)", "90% of final score (four-tool loop); bands show 90% bootstrap CI"],
        loc="center left",
        bbox_to_anchor=(0.032, 0.884),
        ncol=2,
        frameon=False,
        fontsize=7.8,
        labelcolor=[MUTED, MUTED],
        handletextpad=0.35,
        columnspacing=1.5,
        handlelength=1.0,
        borderaxespad=0.0,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor=PAPER)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg, facecolor=PAPER)
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, facecolor=PAPER)
    plt.close(fig)

    out_files: dict[str, Any] = {
        "png": {"file": out_png.name, "bytes": out_png.stat().st_size, "sha256": _sha256_file(out_png)},
    }
    if out_webp is not None:
        from PIL import Image

        out_webp.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(out_png) as im:
            w_px, h_px = im.size
            im.save(out_webp, format="WEBP", lossless=True, quality=100)
        out_files["png"]["width"] = w_px
        out_files["png"]["height"] = h_px
        out_files["webp"] = {
            "file": out_webp.name,
            "width": w_px,
            "height": h_px,
            "bytes": out_webp.stat().st_size,
            "sha256": _sha256_file(out_webp),
        }

    return {
        "infra_errors_excluded": infra_errors_total,
        "files": out_files,
        "models": stats_models,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plot zero-shot sem_env reward curves from episodes.jsonl logs.")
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
        help="Sandboxed four-tool loop model formatted as 'DisplayName=/path/to/synth_episodes.jsonl'. Repeatable.",
    )
    p.add_argument("--out-png", required=True)
    p.add_argument("--out-svg", default=None)
    p.add_argument("--out-pdf", default=None)
    p.add_argument("--out-webp", default=None)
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
        Path(args.out_webp) if args.out_webp else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
