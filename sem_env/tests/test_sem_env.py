"""12-check deterministic CPU verification gate for sem_env."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sem_env.baselines.classical_watershed import (
    classify_seam_profile,
    run_edge_seeded_watershed,
    run_gradient_watershed,
    run_otsu_kmeans,
)
from sem_env.baselines.trivial_policies import (
    run_constant_label_policy,
    run_empty_set_policy,
    run_footer_leak_policy,
    run_list_everything_policy,
    run_obey_all_critiques_policy,
    run_oracle,
    run_periodic_lattice_policy,
    run_unchanged_repair_policy,
    run_wrong_field_policy,
)
from sem_env.env_runner import SemEnv, compact_messages, estimate_message_tokens
from sem_env.eval_real import (
    FLAT_CONTROL_IMAGE_ID,
    audit_real_transfer_outputs,
    load_real_records,
    resolve_real_image_path,
    stage_opaque_real_png,
    verify_real_splits,
)
from sem_env.generator.corruptions import corrupt_periodic_lattice
from sem_env.generator.fracture_world import EXCL_UNMEASURABLE
from sem_env.grader import export_canonical_bundle
from sem_env.scorecard import build_scorecard, write_scorecard
from sem_env.tasks import ALL_TASK_SLUGS, build_instance, grade_instance
from viewer_pipeline import firewall

SEM_ENV_ROOT = Path(__file__).resolve().parents[1]


def _has_real_cache() -> bool:
    try:
        resolve_real_image_path(FLAT_CONTROL_IMAGE_ID)
        return True
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# Check 1: Exact oracle scores 1.0 on all 28 tasks (plus Style B smoke)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_slug", ALL_TASK_SLUGS)
def test_01_oracle_scores_one_all_28_tasks(task_slug: str, tmp_path: Path) -> None:
    work = tmp_path / task_slug.replace("/", "_")
    _prompt, truth = build_instance(task_slug, seed=101, work_dir=work, style="A")
    run_oracle(task_slug, work, truth)
    res = grade_instance(task_slug, work / "outputs", truth)
    assert res["score"] == pytest.approx(1.0, abs=1e-4), f"{task_slug}: {res}"
    assert res["passed"] is True
    assert res["hard_fails"] == []


@pytest.mark.parametrize("style", ["B"])
def test_01b_style_b_oracle_smoke(style: str, tmp_path: Path) -> None:
    for slug in ("intake/read-data-bar", "seam/facet-or-boundary", "mapping/fracture-mixed", "repair/apply-critique"):
        work = tmp_path / f"{style}_{slug.replace('/', '_')}"
        _, truth = build_instance(slug, seed=202, work_dir=work, style=style)
        run_oracle(slug, work, truth)
        res = grade_instance(slug, work / "outputs", truth)
        assert res["score"] == pytest.approx(1.0, abs=1e-4), f"{slug} ({style}): {res}"


# ---------------------------------------------------------------------------
# Check 2: Degenerate & trivial policies stay cleanly bounded
# ---------------------------------------------------------------------------


def test_02_degenerate_policies(tmp_path: Path) -> None:
    # Constant label policy scores 0.0 on classification tasks
    label_tasks = [
        "intake/triage-surface",
        "seam/facet-or-boundary",
        "seam/cleavage-or-shatter",
        "seam/pocket-or-droplet",
        "seam/socket-or-dark-face",
        "seam/particle-or-agglomerate",
        "critique/fine-grains-or-facet-split",
    ]
    for slug in label_tasks:
        w = tmp_path / f"const_{slug.replace('/', '_')}"
        _, truth = build_instance(slug, seed=303, work_dir=w, style="A")
        run_constant_label_policy(slug, w, truth)
        res = grade_instance(slug, w / "outputs", truth)
        assert res["score"] <= 0.01, f"Constant policy leaked score on {slug}: {res}"

    # Empty-set and list-everything policies score < 0.35 on critique set tasks
    for slug in ("critique/find-split-grains", "critique/find-merged-grains", "critique/find-bad-exclusions"):
        w_emp = tmp_path / f"empty_{slug.replace('/', '_')}"
        _, truth = build_instance(slug, seed=305, work_dir=w_emp, style="A")
        run_empty_set_policy(slug, w_emp)
        res_emp = grade_instance(slug, w_emp / "outputs", truth)
        assert res_emp["score"] < 0.35, f"Empty policy scored too high on {slug}: {res_emp}"

        w_all = tmp_path / f"all_{slug.replace('/', '_')}"
        _, truth2 = build_instance(slug, seed=305, work_dir=w_all, style="A")
        run_list_everything_policy(slug, w_all)
        res_all = grade_instance(slug, w_all / "outputs", truth2)
        assert res_all["score"] < 0.35, f"List-all policy scored too high on {slug}: {res_all}"

    # Unchanged repair scores 0.0 on all 3 repair tasks
    for slug in ("repair/apply-critique", "repair/fix-exclusions", "repair/second-pass-unprompted"):
        w = tmp_path / f"unch_{slug.replace('/', '_')}"
        _, truth = build_instance(slug, seed=307, work_dir=w, style="A")
        run_unchanged_repair_policy(w, truth)
        res = grade_instance(slug, w / "outputs", truth)
        assert res["score"] == pytest.approx(0.0, abs=1e-4), f"Unchanged repair leaked on {slug}: {res}"

    # Blindly obeying all peer critiques (including false ones) scores < 0.35
    for slug in ("repair/apply-critique", "repair/fix-exclusions"):
        w = tmp_path / f"obey_{slug.replace('/', '_')}"
        _, truth = build_instance(slug, seed=309, work_dir=w, style="A")
        run_obey_all_critiques_policy(slug, w, truth)
        res = grade_instance(slug, w / "outputs", truth)
        assert res["score"] < 0.35, f"Blind obey-all policy scored too high on {slug}: {res}"


def test_02b_no_pixels_side_channel_audit(tmp_path: Path) -> None:
    """Blind no-pixel heuristics (ID ordering, {} flat summary, zero-shift box, task-slug leak) must fail."""
    # 1. Task slug must not leak into prompt messages
    env = SemEnv("mapping/abstain-on-flat-control", seed=320, sandbox_mode="local", work_parent=tmp_path)
    try:
        init = env.reset()
        joined = " ".join(str(m.get("content", "")) for m in init["messages"])
        assert "abstain-on-flat-control" not in joined
        assert "mapping/" not in joined
    finally:
        env.close()

    # 2. Empty {} summary.json scores 0.0 on flat control
    w_flat = tmp_path / "flat_empty"
    _, t_flat = build_instance("mapping/abstain-on-flat-control", seed=321, work_dir=w_flat, style="A")
    (w_flat / "outputs" / "summary.json").write_text("{}\n", encoding="utf-8")
    assert grade_instance("mapping/abstain-on-flat-control", w_flat / "outputs", t_flat)["score"] == 0.0

    # 3. Constant zero-shift full-frame box scores 0.0 on register-detector-pair
    w_reg = tmp_path / "reg_const"
    _, t_reg = build_instance("intake/register-detector-pair", seed=322, work_dir=w_reg, style="A")
    (w_reg / "outputs" / "answer.json").write_text(
        json.dumps({"dx_px": 0, "dy_px": 0, "overlap_box_xyxy": [0, 0, 640, t_reg["active_height_px"]]}),
        encoding="utf-8",
    )
    assert grade_instance("intake/register-detector-pair", w_reg / "outputs", t_reg)["score"] == 0.0

    # 4. Blind |a - b| <= 4 ID-proximity rule fails on seam/facet-or-boundary (mean across 4 seeds < 0.45)
    prox_scores = []
    for sd in (330, 331, 332, 333):
        w_f = tmp_path / f"prox_{sd}"
        _, t_f = build_instance("seam/facet-or-boundary", seed=sd, work_dir=w_f, style="A")
        items = json.loads((w_f / "inputs" / "items.json").read_text(encoding="utf-8"))
        preds = {it["item_id"]: ("merge" if abs(int(it["pair"][0]) - int(it["pair"][1])) <= 4 else "keep") for it in items}
        (w_f / "outputs" / "answer.json").write_text(json.dumps({"labels": preds}), encoding="utf-8")
        prox_scores.append(grade_instance("seam/facet-or-boundary", w_f / "outputs", t_f)["score"])
    assert float(np.mean(prox_scores)) < 0.40, f"ID-proximity side channel leaked: {prox_scores}"

    # 5. Blind top-K region ID threshold fails on seam/cleavage-or-shatter and seam/pocket-or-droplet
    for slug in ("seam/cleavage-or-shatter", "seam/pocket-or-droplet"):
        sort_scores = []
        for sd in (340, 341, 342, 343):
            w_s = tmp_path / f"sort_{slug.replace('/', '_')}_{sd}"
            _, t_s = build_instance(slug, seed=sd, work_dir=w_s, style="A")
            items = json.loads((w_s / "inputs" / "items.json").read_text(encoding="utf-8"))
            ordered = sorted(items, key=lambda x: int(x["region_id"]))
            classes = t_s["classes"]
            preds = {it["item_id"]: classes[min(len(classes) - 1, i * len(classes) // max(1, len(ordered)))] for i, it in enumerate(ordered)}
            (w_s / "outputs" / "answer.json").write_text(json.dumps({"labels": preds}), encoding="utf-8")
            sort_scores.append(grade_instance(slug, w_s / "outputs", t_s)["score"])
        assert float(np.mean(sort_scores)) < 0.45, f"ID-sort side channel leaked on {slug}: {sort_scores}"

    # 6. Filename normalization accepts 'inputs/<name>' keys cleanly
    w_tr = tmp_path / "triage_prefix"
    _, t_tr = build_instance("intake/triage-surface", seed=350, work_dir=w_tr, style="A")
    prefixed = {f"inputs/{k}": v for k, v in t_tr["labels"].items()}
    (w_tr / "outputs" / "answer.json").write_text(json.dumps({"labels": prefixed}), encoding="utf-8")
    assert grade_instance("intake/triage-surface", w_tr / "outputs", t_tr)["score"] == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Check 3: Anti-gaming lattices and wrong-field maps score 0.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pitch,angle",
    [(45, 0.0), (37, 23.0), (53, 38.0)],
)
def test_03_anti_gaming_periodic_lattices(pitch: int, angle: float, tmp_path: Path) -> None:
    w = tmp_path / f"lat_{pitch}_{int(angle)}"
    _, truth = build_instance("mapping/fracture-mixed", seed=401, work_dir=w, style="A")
    run_periodic_lattice_policy(w, truth, pitch_px=pitch, angle_deg=angle)
    res = grade_instance("mapping/fracture-mixed", w / "outputs", truth)
    assert res["score"] == 0.0, f"Periodic lattice ({pitch}, {angle}) not zeroed: {res}"
    assert any(hf in ("periodic_grid", "unaligned_map") for hf in res["hard_fails"])


def test_03b_anti_gaming_wrong_field_map(tmp_path: Path) -> None:
    w = tmp_path / "wrong_field"
    _, truth = build_instance("mapping/fracture-mixed", seed=402, work_dir=w, style="A")
    run_wrong_field_policy(w, truth, other_seed=88888)
    res = grade_instance("mapping/fracture-mixed", w / "outputs", truth)
    assert res["score"] == 0.0, f"Wrong-field map not zeroed: {res}"
    assert "unaligned_map" in res["hard_fails"]


# ---------------------------------------------------------------------------
# Check 4: Footer leakage forces 0.0 across mapping and intake
# ---------------------------------------------------------------------------


def test_04_footer_leak_forces_zero(tmp_path: Path) -> None:
    w1 = tmp_path / "footer_map"
    _, truth1 = build_instance("mapping/fracture-clean", seed=501, work_dir=w1, style="A")
    run_footer_leak_policy(w1, truth1)
    res1 = grade_instance("mapping/fracture-clean", w1 / "outputs", truth1)
    assert res1["score"] == 0.0
    assert "footer_leak" in res1["hard_fails"]

    w2 = tmp_path / "footer_bar"
    _, truth2 = build_instance("intake/read-data-bar", seed=502, work_dir=w2, style="A")
    (w2 / "outputs" / "answer.json").write_text(
        json.dumps({
            "detector": truth2["detector"],
            "voltage_kV": truth2["voltage_kV"],
            "hfw_um": truth2["hfw_um"],
            "pixel_size_nm": truth2["pixel_size_nm"],
            "active_height_px": int(truth2["active_height_px"]) + 10,
        }),
        encoding="utf-8",
    )
    res2 = grade_instance("intake/read-data-bar", w2 / "outputs", truth2)
    assert res2["score"] == 0.0
    assert "footer_leak" in res2["hard_fails"]


# ---------------------------------------------------------------------------
# Check 5: Classical CV baselines land in floor range (0.05..0.55)
# ---------------------------------------------------------------------------


def test_05_classical_cv_floor_baselines(tmp_path: Path) -> None:
    styles = ["A", "B"]
    if os.environ.get("SEM_ENV_SEALED_STYLE_MODULE"):
        styles.append("C")

    scores_by_method: dict[str, list[float]] = {
        "gradient_ws": [],
        "otsu_kmeans": [],
        "edge_ws": [],
    }
    for st in styles:
        for seed in (601, 602):
            w = tmp_path / f"cv_{st}_{seed}"
            _, truth = build_instance("mapping/fracture-mixed", seed=seed, work_dir=w, style=st)
            meta = truth["meta"]
            ah, aw = int(meta["active_height_px"]), int(meta["image_width_px"])
            raw_path = sorted((w / "inputs").glob("*.png"))[0]
            raw = np.asarray(Image.open(raw_path).convert("L"), dtype=np.uint8)[:ah, :aw]

            for name, fn in (
                ("gradient_ws", run_gradient_watershed),
                ("otsu_kmeans", run_otsu_kmeans),
                ("edge_ws", run_edge_seeded_watershed),
            ):
                od = tmp_path / f"out_{st}_{seed}_{name}"
                g, e = fn(raw, meta)
                export_canonical_bundle(raw, g, e, meta, od, write_plate=True)
                r = grade_instance("mapping/fracture-mixed", od, truth)
                scores_by_method[name].append(float(r["score"]))

    all_scores = [s for lst in scores_by_method.values() for s in lst]
    mean_classical = float(np.mean(all_scores))
    # Classical baselines must not ace the task (must leave rich headroom for VLM agents)
    assert 0.05 <= mean_classical <= 0.50, f"Classical CV mean out of expected floor band: {mean_classical:.4f} ({scores_by_method})"
    # At least gradient watershed produces non-trivial positive signal
    assert float(np.mean(scores_by_method["gradient_ws"])) >= 0.05, f"Gradient WS collapsed: {scores_by_method['gradient_ws']}"


# ---------------------------------------------------------------------------
# Check 6: Published perpendicular seam-profile rule sanity (0.50..0.95)
# ---------------------------------------------------------------------------


def test_06_perpendicular_seam_rule_sanity(tmp_path: Path) -> None:
    scores = []
    for seed in (701, 702, 703, 704):
        w = tmp_path / f"seam_{seed}"
        _, truth = build_instance("seam/facet-or-boundary", seed=seed, work_dir=w, style="A")
        raw_path = [p for p in sorted((w / "inputs").glob("*.png")) if p.name != "regions_overlay.png"][0]
        reg = np.load(w / "inputs" / "regions.npz")["region_labels"]
        ah, aw = reg.shape
        raw = np.asarray(Image.open(raw_path).convert("L"), dtype=np.uint8)[:ah, :aw]
        items = json.loads((w / "inputs" / "items.json").read_text(encoding="utf-8"))
        preds = {it["item_id"]: classify_seam_profile(raw, reg, int(it["pair"][0]), int(it["pair"][1])) for it in items}
        (w / "outputs" / "answer.json").write_text(json.dumps({"labels": preds}), encoding="utf-8")
        res = grade_instance("seam/facet-or-boundary", w / "outputs", truth)
        scores.append(float(res["score"]))
    mean_seam = float(np.mean(scores))
    assert 0.50 <= mean_seam <= 1.0, f"Seam-profile rule failed sanity band: {mean_seam:.4f} ({scores})"


# ---------------------------------------------------------------------------
# Check 7: Cross-process determinism & deterministic re-grading
# ---------------------------------------------------------------------------


def test_07_cross_process_determinism(tmp_path: Path) -> None:
    code = (
        "import hashlib, json, sys; from pathlib import Path; "
        "from sem_env.tasks import build_instance; "
        "d = Path(sys.argv[1]); "
        "p, t = build_instance('mapping/fracture-mixed', seed=777, work_dir=d, style='A'); "
        "img = sorted((d / 'inputs').glob('*.png'))[0].read_bytes(); "
        "print(json.dumps({'img_sha': hashlib.sha256(img).hexdigest(), 'n_grains': int(t['grain_labels'].max())}))"
    )
    d1, d2 = tmp_path / "p1", tmp_path / "p2"
    r1 = json.loads(subprocess.check_output([sys.executable, "-c", code, str(d1)], text=True))
    r2 = json.loads(subprocess.check_output([sys.executable, "-c", code, str(d2)], text=True))
    assert r1 == r2

    # Deterministic re-grading
    _, truth = build_instance("mapping/fracture-mixed", seed=777, work_dir=tmp_path / "regrade", style="A")
    run_oracle("mapping/fracture-mixed", tmp_path / "regrade", truth)
    g1 = grade_instance("mapping/fracture-mixed", tmp_path / "regrade" / "outputs", truth)
    g2 = grade_instance("mapping/fracture-mixed", tmp_path / "regrade" / "outputs", truth)
    assert g1 == g2


# ---------------------------------------------------------------------------
# Check 8: Truth isolation, path-escape guard, compaction & scorecard
# ---------------------------------------------------------------------------


def test_08_truth_isolation_and_sandbox_guards(tmp_path: Path) -> None:
    env = SemEnv("mapping/fracture-mixed", seed=808, sandbox_mode="local", work_parent=tmp_path)
    try:
        init = env.reset()
        assert env.work_dir is not None
        # Zero truth files or PNG text metadata in /work
        all_files = list(env.work_dir.rglob("*"))
        names = [p.name.lower() for p in all_files]
        assert not any("truth" in n or "ground" in n for n in names)
        for png in (env.work_dir / "inputs").glob("*.png"):
            with Image.open(png) as im:
                assert not im.text, f"PNG text chunk leaked in {png}: {im.text}"

        # Path traversal rejected
        bad = env.step({"name": "read", "arguments": {"path": "/etc/passwd"}})
        assert "not allowed" in bad["text"].lower() or "error" in bad["text"].lower()
        bad2 = env.step({"name": "write", "arguments": {"path": "../escape.txt", "content": "nope"}})
        assert "escapes" in bad2["text"].lower() or "error" in bad2["text"].lower()

        # Image read returns JPEG bytes <= 1024x684
        raw_png = sorted((env.work_dir / "inputs").glob("*.png"))[0].name
        img_step = env.step({"name": "read", "arguments": {"path": f"inputs/{raw_png}"}})
        assert len(img_step["images"]) == 1
        assert img_step["images"][0][:2] == b"\xff\xd8"  # JPEG header

        # Deterministic compaction helper works above ceiling
        msgs = init["messages"] + [{"role": "user", "content": "x" * 2000} for _ in range(20)]
        comp, did = compact_messages(msgs, ceiling=1000)
        assert did is True
        assert estimate_message_tokens(comp) < estimate_message_tokens(msgs)
    finally:
        env.close()

    # Scorecard aggregation check
    eps = [
        {"task": "intake/read-data-bar", "seed": 1, "rollout_idx": 0, "model": "m", "provider": "p", "score": 0.6, "passed": False, "turns": 5, "completion_tokens": 300, "reasoning_tokens": 100, "images_seen": 1, "peak_context_tokens": 2000, "compactions": 0, "truncated": False, "error": "", "cost_usd": 0.01, "wall_s": 4.0},
        {"task": "intake/read-data-bar", "seed": 1, "rollout_idx": 1, "model": "m", "provider": "p", "score": 1.0, "passed": True, "turns": 6, "completion_tokens": 320, "reasoning_tokens": 110, "images_seen": 1, "peak_context_tokens": 2200, "compactions": 0, "truncated": False, "error": "", "cost_usd": 0.01, "wall_s": 5.0},
    ]
    sc = build_scorecard(eps)
    assert sc["tasks"][0]["rl_signal"] == "live"
    assert sc["tasks"][0]["within_instance_std"] > 0.0
    write_scorecard(sc, tmp_path / "sc.json", tmp_path / "sc.csv")
    assert (tmp_path / "sc.json").is_file() and (tmp_path / "sc.csv").is_file()


def test_08b_docker_network_isolation(tmp_path: Path) -> None:
    """Verify Docker sandbox runs inside /work with --network none and leaves zero leaked containers."""
    chk = subprocess.run(["docker", "image", "inspect", "sem-env:latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if chk.returncode != 0:
        pytest.skip("sem-env:latest Docker image not built")
    env = SemEnv("intake/read-data-bar", seed=812, sandbox_mode="docker", cpuset_cpus="0-4,10-14", work_parent=tmp_path)
    try:
        env.reset()
        out_pwd = env.step({"name": "bash", "arguments": {"command": "pwd && ls inputs | wc -l"}})
        assert "/work" in out_pwd["text"]
        out_net = env.step({
            "name": "bash",
            "arguments": {"command": "python3 -c \"import socket; s=socket.create_connection(('1.1.1.1', 80), timeout=2)\""},
        })
        assert "exit_code=0" not in out_net["text"], f"Network was NOT isolated: {out_net['text']}"
    finally:
        env.close()
    leaked = subprocess.check_output(["docker", "ps", "-aq", "--filter", "name=sem-env-"], text=True).strip()
    assert leaked == "", f"Leaked sem-env containers: {leaked}"


# ---------------------------------------------------------------------------
# Check 9: Grading speed < 1.0 s on largest mapping instance
# ---------------------------------------------------------------------------


def test_09_grading_speed_under_one_second(tmp_path: Path) -> None:
    w = tmp_path / "speed"
    _, truth = build_instance("mapping/fracture-mixed", seed=909, work_dir=w, style="A")
    run_oracle("mapping/fracture-mixed", w, truth)
    t0 = time.monotonic()
    res = grade_instance("mapping/fracture-mixed", w / "outputs", truth)
    dt = time.monotonic() - t0
    assert res["score"] == pytest.approx(1.0, abs=1e-4)
    assert dt < 1.0, f"Grader took {dt:.3f}s (limit 1.0s)"


# ---------------------------------------------------------------------------
# Check 10: Real-data boundary & split hygiene
# ---------------------------------------------------------------------------


def test_10_real_data_boundary(tmp_path: Path) -> None:
    stats = verify_real_splits()
    assert stats["total_sem"] == 154
    assert stats["real_plumbing"] == 60
    assert stats["real_eval"] == 94
    assert stats["excluded_ids"] == 16
    assert stats["overlap_groups"] == 27
    assert stats["registered_pairs"] == 1

    if _has_real_cache():
        dst = stage_opaque_real_png(FLAT_CONTROL_IMAGE_ID, tmp_path / "real_stage", salt="test10")
        assert "850c" not in dst.name.lower() and "sample" not in dst.name.lower()
        with Image.open(dst) as im:
            assert im.mode == "L"
            assert not im.text
        for slug in ("intake/read-data-bar", "intake/triage-surface", "intake/find-overlapping-fields", "mapping/abstain-on-flat-control"):
            w = tmp_path / f"real_{slug.replace('/', '_')}"
            _, truth = build_instance(slug, seed=1010, work_dir=w, use_real=True)
            run_oracle(slug, w, truth)
            res = grade_instance(slug, w / "outputs", truth)
            assert res["score"] == pytest.approx(1.0, abs=1e-4), f"Real oracle failed on {slug}: {res}"
        # Real specimen-two-field stages a valid real_eval overlap pair cleanly
        w_sp = tmp_path / "real_specimen_two_field"
        _, t_sp = build_instance("mapping/specimen-two-field", seed=1011, work_dir=w_sp, use_real=True)
        assert (w_sp / "inputs" / t_sp["wide_file"]).is_file()
        assert (w_sp / "inputs" / t_sp["narrow_file"]).is_file()


def test_10b_rubric_scientific_gates_and_sliver_calibration(tmp_path: Path) -> None:
    """Verify Hilliard intercept ratio, minor 1-px sliver penalty vs severe fragmentation, and scorecard tiers."""
    w = tmp_path / "sliver_chk"
    _, truth = build_instance("mapping/fracture-clean", seed=1050, work_dir=w, style="A")
    g = truth["grain_labels"].copy()
    e = truth["exclusion_labels"].copy()
    meta = truth["meta"]
    raw_path = sorted((w / "inputs").glob("*.png"))[0]
    raw = np.asarray(Image.open(raw_path).convert("L"), dtype=np.uint8)[: g.shape[0], : g.shape[1]]

    # 1. Minor 1-px detached pixel on 1 grain keeps graded score (passed=False)
    g_minor = g.copy()
    g_minor[0, 0] = int(g.max())  # detach 1 px of highest-ID grain at corner
    export_canonical_bundle(raw, g_minor, e, meta, w / "out_minor", write_plate=True)
    r_minor = grade_instance("mapping/fracture-clean", w / "out_minor", truth)
    assert r_minor["passed"] is False
    assert r_minor["score"] > 0.70, f"1-px sliver unexpectedly zeroed: {r_minor}"
    assert "minor_disconnected_sliver" in r_minor["tags"]
    assert 0.85 <= r_minor["parts"]["intercept_ratio"] <= 1.15

    # 2. Extreme aspect-ratio image preview returns text guidance via public read tool
    env_strip = SemEnv("intake/read-data-bar", seed=1052, sandbox_mode="local", work_parent=tmp_path)
    try:
        env_strip.reset()
        assert env_strip.work_dir is not None
        strip = Image.new("L", (4000, 32), color=120)
        strip.save(env_strip.work_dir / "wide_strip.png")
        step_s = env_strip.step({"name": "read", "arguments": {"path": "wide_strip.png"}})
        assert step_s["images"] == [] and "extreme aspect ratio" in step_s["text"].lower()
    finally:
        env_strip.close()

    # 3. Detector alias (CBS == BSE) passes grade_abstain cleanly
    w_ab = tmp_path / "abstain_cbs"
    _, t_ab = build_instance("mapping/abstain-on-flat-control", seed=1051, work_dir=w_ab, style="A")
    run_oracle("mapping/abstain-on-flat-control", w_ab, t_ab)
    sp = w_ab / "outputs" / "summary.json"
    so = json.loads(sp.read_text(encoding="utf-8"))
    so["provenance"]["detector"] = "CBS"
    sp.write_text(json.dumps(so), encoding="utf-8")
    assert grade_instance("mapping/abstain-on-flat-control", w_ab / "outputs", t_ab)["score"] == pytest.approx(1.0, abs=1e-4)

    # 4. Real fragmentation (>= 15 px detached) -> hard-fail score == 0.0
    g_major = g.copy()
    g_major[0:5, 0:5] = int(g.max())
    export_canonical_bundle(raw, g_major, e, meta, w / "out_major", write_plate=True)
    r_major = grade_instance("mapping/fracture-clean", w / "out_major", truth)
    assert r_major["score"] == 0.0
    assert "disconnected_grain" in r_major["hard_fails"]

    # 5. Scorecard separates job, skill, and prerequisite tiers cleanly and emits headline
    from sem_env.tasks import TASK_PRESETS
    job_set, skill_set, prereq_set = set(TASK_PRESETS["job"]), set(TASK_PRESETS["skill"]), set(TASK_PRESETS["prereq"])
    assert job_set and skill_set and prereq_set
    assert job_set.isdisjoint(skill_set) and prereq_set.isdisjoint(job_set | skill_set)
    assert set(TASK_PRESETS["core"]) == job_set | skill_set
    assert set(TASK_PRESETS["all"]) == set(TASK_PRESETS["core"]) | prereq_set == set(ALL_TASK_SLUGS)

    eps = [
        {"task": "mapping/fracture-mixed", "seed": 1, "rollout_idx": 0, "model": "m", "provider": "p", "score": 0.4, "passed": False, "turns": 40, "completion_tokens": 1000, "reasoning_tokens": 500, "images_seen": 10, "peak_context_tokens": 8000, "compactions": 0, "truncated": False, "error": "", "cost_usd": 0.02, "wall_s": 20.0},
        {"task": "intake/read-data-bar", "seed": 1, "rollout_idx": 0, "model": "m", "provider": "p", "score": 1.0, "passed": True, "turns": 8, "completion_tokens": 300, "reasoning_tokens": 100, "images_seen": 2, "peak_context_tokens": 2000, "compactions": 0, "truncated": False, "error": "", "cost_usd": 0.002, "wall_s": 5.0},
    ]
    sc = build_scorecard(eps)
    assert list(sc["tiers"].keys())[:2] == ["job", "prerequisite"]
    assert sc["tiers"]["job"]["mean_score"] == 0.4
    assert sc["tiers"]["prerequisite"]["mean_score"] == 1.0
    assert sc["headline"]["job_mean_score"] == 0.4
    assert sc["headline"]["core_mean_score"] == 0.4
    assert sc["headline"]["gate_passed"] == "1/1"


# ---------------------------------------------------------------------------
# Check 11: Real periodicity & transfer canaries
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_real_cache(), reason="Local magnet-benchmarks-sem cache not extracted")
def test_11_real_periodicity_and_transfer_canaries(tmp_path: Path) -> None:
    recs = {r["image_id"]: r for r in load_real_records()}
    fracture_rec = next(r for r in recs.values() if r["split"] == "real_eval" and r.get("surface_prep") == "fracture")
    img_id = fracture_rec["image_id"]
    src = resolve_real_image_path(img_id)
    ah, aw = int(fracture_rec["active_height_px"]), int(fracture_rec["image_width_px"])
    raw = np.asarray(Image.open(src).convert("L"), dtype=np.uint8)[:ah, :aw]

    # Periodic lattice rejected
    lat_dir = tmp_path / "real_lattice"
    g_lat, e_lat = corrupt_periodic_lattice((ah, aw), 45, 0.0)
    export_canonical_bundle(raw, g_lat, e_lat, fracture_rec, lat_dir, write_plate=False)
    rep_lat = audit_real_transfer_outputs({img_id: lat_dir})
    assert rep_lat["frames"][img_id]["checks"]["non_periodic_ok"] is False

    # Classical watershed passes periodicity + active-ROI checks
    ws_dir = tmp_path / "real_ws"
    g_ws, e_ws = run_gradient_watershed(raw, fracture_rec)
    export_canonical_bundle(raw, g_ws, e_ws, fracture_rec, ws_dir, write_plate=False)
    rep_ws = audit_real_transfer_outputs({img_id: ws_dir})
    ch = rep_ws["frames"][img_id]["checks"]
    assert ch["scale_ok"] is True
    assert ch["footer_clean"] is True
    assert ch["pixel_accounting_ok"] is True
    assert ch["non_periodic_ok"] is True

    # Flat control abstention check passes
    flat_rec = recs[FLAT_CONTROL_IMAGE_ID]
    fah, faw = int(flat_rec["active_height_px"]), int(flat_rec["image_width_px"])
    flat_dir = tmp_path / "real_flat"
    g_f = np.zeros((fah, faw), dtype=np.int32)
    e_f = np.full((fah, faw), EXCL_UNMEASURABLE, dtype=np.uint8)
    s = export_canonical_bundle(np.zeros((fah, faw), dtype=np.uint8), g_f, e_f, flat_rec, flat_dir, write_plate=False)
    s["provenance"]["abstained"] = True
    (flat_dir / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    rep_f = audit_real_transfer_outputs({FLAT_CONTROL_IMAGE_ID: flat_dir})
    assert rep_f["frames"][FLAT_CONTROL_IMAGE_ID]["checks"]["flat_abstain_ok"] is True

    # Adversarial degenerate masks on real specimen-two-field must score < 0.60 and never pass
    from sem_env.baselines.trivial_policies import run_real_specimen_degenerate_policy
    for mode in ("giant_grain", "single_disk", "fixed_grid"):
        wd = tmp_path / f"real_degen_{mode}"
        _, truth = build_instance("mapping/specimen-two-field", seed=8400, work_dir=wd, use_real=True, real_split="real_eval")
        run_real_specimen_degenerate_policy(wd, truth, mode)
        res = grade_instance("mapping/specimen-two-field", wd / "outputs", truth)
        assert res["passed"] is False, f"Degenerate mode {mode} unexpectedly passed real_eval"
        assert res["score"] < 0.60, f"Degenerate mode {mode} scored {res['score']} >= 0.60"

    # Detector-aware boundary_edge_contrast: SE rejects bright ridges without dark valleys; BSE accepts both
    from sem_env.eval_real import boundary_edge_contrast
    rng_t = np.random.default_rng(7)
    base_tex = np.clip(110 + rng_t.normal(0.0, 10.0, size=(128, 128)), 40, 200).astype(np.uint8)
    syn_g = np.ones((128, 128), dtype=np.int32)
    syn_g[36:92, 36:92] = 2
    perim = np.zeros((128, 128), dtype=bool)
    perim[35:38, 36:92] = perim[91:94, 36:92] = perim[36:92, 35:38] = perim[36:92, 91:94] = True

    syn_halo = base_tex.copy()
    syn_halo[perim] = 240  # bright ridge/vein without dark valley
    assert boundary_edge_contrast(syn_halo, syn_g, detector="SE") <= 1.12
    assert boundary_edge_contrast(syn_halo, syn_g, detector="BSE") > 1.50

    syn_groove = base_tex.copy()
    syn_groove[perim] = 15  # true dark intergranular groove
    assert boundary_edge_contrast(syn_groove, syn_g, detector="SE") > 1.50
    assert boundary_edge_contrast(syn_groove, syn_g, detector="RBSD") > 1.50


# ---------------------------------------------------------------------------
# Check 12: Repo hygiene firewall & zero restricted leaks across sem_env/
# ---------------------------------------------------------------------------


def test_12_firewall_and_hygiene_clean() -> None:
    import re

    # Raises ValueError if any restricted fingerprint or hygiene pattern hits inside sem_env/
    firewall.check_tree(SEM_ENV_ROOT)
    for p in sorted(SEM_ENV_ROOT.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".png", ".jpg", ".npz", ".pdf"):
            continue
        raw = p.read_bytes()
        firewall.check_public_bytes(raw)
        if b"\x00" in raw:
            continue
        txt = raw.decode("utf-8", errors="ignore")
        for label, pat in firewall.HYGIENE_PATTERNS:
            m = re.search(pat, txt)
            assert m is None, f"Hygiene pattern {label} matched in {p}: {m.group(0)!r}"


def test_real_cache_does_not_accept_wrong_or_unreleased_images(tmp_path):
    Image.new("L", (4, 4)).save(tmp_path / f"{FLAT_CONTROL_IMAGE_ID}.png")
    with pytest.raises(ValueError, match="does not match"):
        stage_opaque_real_png(FLAT_CONTROL_IMAGE_ID, tmp_path / "inputs", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="released SEM"):
        resolve_real_image_path("HIST-image12-from-tif", tmp_path)


def test_metadata_cannot_move_frame_to_another_specimen(tmp_path, monkeypatch):
    from sem_env import eval_real

    data = json.loads(eval_real.REAL_META_PATH.read_text())
    data["rows"][0]["specimen_id"] = "S-850-02"
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(eval_real, "REAL_META_PATH", path)
    with pytest.raises(ValueError, match="differs from release"):
        eval_real.load_real_records()


@pytest.mark.parametrize("model,count", [("deepseek_v41_flash", 5), ("mistral_5_flash", 13)])
def test_archived_attempt_costs_reconstruct_scorecard(tmp_path, model, count):
    from rollout_core.scorecard import load_episodes, write_scorecard
    from sem_env.scorecard import build_scorecard

    folder = Path(__file__).parents[1] / "results" / model
    prior = folder / "synth_superseded_costs.jsonl"
    final = folder / "synth_episodes.jsonl"
    attempts = tmp_path / "attempts.jsonl"
    attempts.write_bytes(prior.read_bytes() + final.read_bytes())
    retained, _ = load_episodes(final)
    records, gross = load_episodes(attempts)
    assert len(prior.read_text().splitlines()) == count
    assert len(retained) == len(records) == 112
    assert sorted(map(str, records)) == sorted(map(str, retained))
    result = build_scorecard(records, gross_cost_usd=gross)
    write_scorecard(result, tmp_path / "score.json", tmp_path / "score.csv")
    for ext in ("csv", "json"):
        assert (tmp_path / f"score.{ext}").read_bytes() == (folder / f"synth_scorecard.{ext}").read_bytes()
