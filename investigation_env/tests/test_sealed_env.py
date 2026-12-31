"""Synthetic, offline evaluation of one printer forecast through InvestigationEnv."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from investigation_env import ALL_TASK_SLUGS, TASK_PRESETS, TASK_SPECS, InvestigationEnv
from investigation_env.sealed import assert_sealed_output_safe, stage_sealed_campaign

ROOT_VAR = "INVESTIGATION_ENV_SEALED_REAL_DIR"
QUERY = "bed-report-045"
ANSWER = 41.75
PROMPT = (
    "Forecast the simulated printer-reported bed temperature in degrees Celsius at 45 s. "
    "Times are seconds since the probe. Observations are available through 20 s inclusive. "
    'Use the ID in inputs/query.csv. Write outputs/predictions.json as '
    '{"predictions":{"<query_id>": <finite number>}} with exactly that one prediction. '
    "Absolute error up to 0.25 °C passes. Relative tolerance is zero."
)


def _target(stream: str) -> str:
    rows = csv.DictReader(stream.splitlines())
    [target] = [r["bed_c"] for r in rows if Decimal(r["time_s"]) == 1700000045]
    return target


def _campaign(root: Path, *, campaign_id: str = "qidi", future: float = ANSWER) -> Path:
    """Generate outside Git. The target is the unique 45 s row, not the last row."""
    path = assert_sealed_output_safe(root / "recordings")
    path.mkdir(parents=True)
    probe = "time_s,printer_id\n1700000000.000,PRIVATE-DEVICE\n"
    stream = (
        "time_s,bed_c\n1700000013.647,26.5\n"
        f"1700000045.000,{future}\n"
        "1700000020.000,28.25\n"
        "1700000020.00000001,77.875\n"
        "1700000050.000,81.125\n"
    )
    files = {
        "probe_raw.csv": probe,
        "temperature_raw.csv": stream,
        "request.csv": f"time_s,query_id\n1700000020.000,{QUERY}\n",
        "held.csv": f"query_id,y_true\n{QUERY},{_target(stream)}\n",
    }
    for name, data in files.items():
        (path / name).write_text(data, encoding="utf-8")
    specs = []
    for src, dest, prefix, field, kind in [
        ("probe_raw.csv", "probe.csv", "P", "printer_id", "id"),
        ("temperature_raw.csv", "bed.csv", "B", "bed_c", "float"),
        ("request.csv", "query.csv", "Q", "query_id", "id"),
    ]:
        specs.append({
            "src_name": src, "staged_name": dest, "id_prefix": prefix,
            "columns": [{"name": "time_s", "kind": "relative_time_s"}, {"name": field, "kind": kind}],
        })
    manifest = {
        "campaign_id": campaign_id, "grader_kind": "scalar_prediction", "prompt": PROMPT,
        "files": specs, "truth_file": "held.csv", "id_salt": "synthetic-only-salt",
        "split_sha256": {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in files},
        "time_origin_s": 1700000000, "observation_cutoff_s": 20,
        "tolerances": {"atol": 0.25, "rtol": 0, "min_match_frac": 1},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path / "campaigns"
    monkeypatch.setenv(ROOT_VAR, str(root))
    return _campaign(root)


def _rows(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def _call(env, name, **args):
    return env.step({"name": name, "arguments": args})["text"]


def _query_id(env):
    text = _call(env, "read", path="inputs/query.csv")
    ids = re.findall(r"Q-[0-9a-f]{8}\b", text)
    assert len(ids) == 1
    return ids[0]


def _submit(env, content):
    assert _call(env, "write", path="outputs/predictions.json", content=content).startswith("Wrote")
    assert env.has_required_outputs()


def test_elapsed_and_cutoff_from_source(campaign, tmp_path):
    work = tmp_path / "work"
    stage_sealed_campaign(campaign, work)
    probe = Decimal(_rows(campaign / "probe_raw.csv")[0]["time_s"])
    raw = _rows(campaign / "temperature_raw.csv")
    delta = Decimal(raw[0]["time_s"]) - probe
    assert delta == Decimal("13.647")
    inputs = work / "inputs"
    bed = _rows(inputs / "bed.csv")
    start = Decimal(_rows(inputs / "probe.csv")[0]["time_s"])
    assert start == 0 and Decimal(bed[0]["time_s"]) - start == delta
    assert [(Decimal(r["time_s"]), r["bed_c"]) for r in bed] == [(delta, "26.5"), (20, "28.25")]
    assert all(Decimal(r["time_s"]) <= 20 for f in inputs.glob("*.csv") for r in _rows(f))
    target = [r["bed_c"] for r in raw if Decimal(r["time_s"]) - probe == 45]
    assert target == [_rows(campaign / "held.csv")[0]["y_true"]] == [str(ANSWER)]


def test_no_implicit_target_interpolation(campaign):
    stream = (campaign / "temperature_raw.csv").read_text()
    with pytest.raises(ValueError):
        _target(stream.replace("1700000045.000", "1700000044.647"))
    with pytest.raises(ValueError):
        _target(stream + "1700000045,50\n")


def test_availability_after_cutoff_excludes_earlier_sample(campaign, tmp_path):
    src = campaign / "temperature_raw.csv"
    src.write_text(
        "time_s,available_s,bed_c\n"
        "1700000013.647,1700000020.000,26.5\n"
        "1700000019.999,1700000020.001,27.5\n"
        "1700000045.000,1700000045.000,41.75\n"
    )
    path = campaign / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][1]["columns"].append({"name": "available_s", "kind": "relative_time_s"})
    manifest["split_sha256"][src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    work = tmp_path / "work"
    stage_sealed_campaign(campaign, work)
    [row] = _rows(work / "inputs/bed.csv")
    assert Decimal(row["time_s"]) == Decimal("13.647") and Decimal(row["available_s"]) == 20


@pytest.mark.parametrize(("guess", "passed"), [
    (ANSWER, True), (ANSWER + 0.25, True), (ANSWER - 0.25, True),
    (ANSWER + 0.2501, False), (ANSWER - 0.2501, False), (28.25, False), (None, False),
])
def test_private_forecast(campaign, guess, passed):
    with InvestigationEnv(task="sealed/qidi", seed=0, sandbox_mode="local") as env:
        init = env.reset()
        assert PROMPT in init["messages"][-1]["content"]
        assert env.missing_required_outputs() == ["predictions.json"]
        qid = _query_id(env)
        if guess is not None:
            _submit(env, json.dumps({"predictions": {qid: guess}}))
        result = env.grade()
        assert result["score"] == float(passed) and result["passed"] is passed
        if guess is None:
            assert result["hard_fails"] == ["missing_predictions_json"]


def test_explicit_selection_only(tmp_path, monkeypatch):
    monkeypatch.delenv(ROOT_VAR, raising=False)
    with pytest.raises(ValueError, match="unavailable"):
        InvestigationEnv("sealed/qidi", 0)
    root = tmp_path / "campaigns"
    monkeypatch.setenv(ROOT_VAR, str(root))
    with pytest.raises(FileNotFoundError):
        InvestigationEnv("sealed/qidi", 0)
    _campaign(root, campaign_id="other_press")
    with pytest.raises(ValueError, match="Unknown sealed campaign"):
        InvestigationEnv("sealed/qidi", 0)
    with InvestigationEnv("sealed/other_press", 0, sandbox_mode="local") as env:
        env.reset()
        assert env.spec.capability_tier == "sealed_eval"
        assert _query_id(env)
    for group in [ALL_TASK_SLUGS, TASK_SPECS, *TASK_PRESETS.values()]:
        assert not any(slug.startswith("sealed/") for slug in group)
    # Even an unusable private mount cannot affect a public task.
    monkeypatch.setenv(ROOT_VAR, str(tmp_path / "absent"))
    with InvestigationEnv("intake/filter-streams", 0, sandbox_mode="local") as env:
        assert "bash" in {t["function"]["name"] for t in env.reset()["tools"]}


@pytest.mark.parametrize("source", ["probe_raw.csv", "temperature_raw.csv", "request.csv", "held.csv"])
def test_tamper_before_reset(campaign, source):
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        with (campaign / source).open("ab") as f:
            f.write(b"\n")
        with pytest.raises(ValueError, match="SHA-256 mismatch") as err:
            env.reset()
        assert source not in str(err.value)
        assert not list(env.work_dir.iterdir())


def test_private_paths_and_pinned_manifest(campaign, tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    (repo / ".git").touch()
    with pytest.raises(ValueError, match="git repository"):
        InvestigationEnv("sealed/qidi", 0, work_parent=repo / "work")
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        with pytest.raises(ValueError, match="git repository"):
            env.snapshot_outputs(repo / "snapshot")
        path = campaign / "manifest.json"
        path.write_text(path.read_text().replace("qidi", "another"))
        with pytest.raises(ValueError, match="manifest changed"):
            env.reset()


def test_legacy_timing_and_unsafe_cutoffs(campaign, tmp_path):
    path = campaign / "manifest.json"
    manifest = json.loads(path.read_text())
    origin = manifest.pop("time_origin_s")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="time_origin_s"):
        stage_sealed_campaign(campaign, tmp_path / "no_origin")
    manifest.pop("observation_cutoff_s")
    path.write_text(json.dumps(manifest))
    work = tmp_path / "legacy"
    stage_sealed_campaign(campaign, work)
    bed = _rows(work / "inputs/bed.csv")
    assert len(bed) == 5 and float(bed[0]["time_s"]) == 0
    manifest.update(time_origin_s=origin, observation_cutoff_s=20)
    manifest["files"][1]["columns"][0]["kind"] = "float"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="relative_time_s"):
        stage_sealed_campaign(campaign, tmp_path / "untimed")


def _observe(env):
    init = env.reset()
    files = {
        str(p.relative_to(env.work_dir)): (
            p.stat().st_mode, p.stat().st_mtime_ns, p.read_bytes().decode() if p.is_file() else None
        )
        for p in env.work_dir.rglob("*")
    }
    assert set(files) == {"GUIDE.md", "inputs", "inputs/probe.csv", "inputs/bed.csv", "inputs/query.csv", "outputs"}
    feedback = [_call(env, "read", path=p) for p in sorted(files)]
    feedback.append(_call(env, "read", path="../answer.csv"))
    feedback.append(_call(env, "read", path="inputs/unknown.csv"))
    assert "escapes" in feedback[-2] and "not found" in feedback[-1]
    feedback.append(_call(env, "edit", path="/work/inputs/bed.csv", old_text="26.5", new_text="99.5"))
    feedback.append(_call(env, "write", path="./inputs/bed.csv", content="changed"))
    assert all("read-only" in s for s in feedback[-2:])
    assert "26.5" in _call(env, "read", path="inputs/bed.csv")
    return init, files, feedback


def test_changed_future_has_identical_observations(tmp_path, monkeypatch, capsys, caplog):
    observations, outcomes = [], []
    for idx, future in enumerate((ANSWER, 53.625)):
        root = tmp_path / str(idx)
        path = _campaign(root, future=future)
        monkeypatch.setenv(ROOT_VAR, str(root))
        if idx:
            # Change future length, formatting and values, including an invalid future reading.
            stream = path / "temperature_raw.csv"
            with stream.open("a") as f:
                f.write("1700000020.001,PRIVATE-CANARY\n1700000033.647,90.0000\n1700000100,99\n")
            mp = path / "manifest.json"
            manifest = json.loads(mp.read_text())
            manifest["split_sha256"][stream.name] = hashlib.sha256(stream.read_bytes()).hexdigest()
            mp.write_text(json.dumps(manifest))
        with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
            visible = _observe(env)
            assert "bash" not in {t["function"]["name"] for t in visible[0]["tools"]}
            assert "unavailable" in _call(env, "bash", command=f'echo "${ROOT_VAR}"')
            observations.append(visible)
            qid = _query_id(env)
            _submit(env, json.dumps({"predictions": {qid: ANSWER}}))
            grade = env.grade()
            outcomes.append(grade["passed"])
            logs = str(capsys.readouterr()) + caplog.text
            surfaces = json.dumps([visible, grade, logs])
            private = json.loads((path / "manifest.json").read_text())
            for token in (QUERY, "PRIVATE-", "17000000", "77.875", "81.125", str(future), str(root),
                          "qidi", "held.csv", "target_y", private["id_salt"], *private["split_sha256"].values()):
                assert token not in surfaces
    assert observations[0] == observations[1]
    assert outcomes == [True, False]


def test_symlink_cannot_submit_host_file(campaign, tmp_path):
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        outside = tmp_path / "outside.json"
        outside.write_text(json.dumps({"predictions": {_query_id(env): ANSWER}}))
        (env.work_dir / "outputs/predictions.json").symlink_to(outside)
        assert not env.has_required_outputs()
        assert env.grade()["hard_fails"] == ["missing_predictions_json"]


@pytest.mark.parametrize("body", [
    '{}', '{"predictions":{}}', '{"predictions":{"wrong":41.75}}',
    '{"predictions":{"ID":41.75,"extra":0}}', '{"predictions":{"ID":41.75},"more":1}',
    '{"predictions":{"ID":0,"ID":41.75}}', '{"predictions":{"ID":41.75}} trailing',
    *['{"predictions":{"ID":' + value + '}}' for value in
      ('"41.75"', "true", "null", "NaN", "Infinity", "1e999", "1" * 400)],
])
def test_invalid_predictions_fail(campaign, body):
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        _submit(env, body.replace("ID", _query_id(env)))
        result = env.grade()
        assert result["score"] == 0 and not result["passed"] and result["hard_fails"]


def test_freeze_before_scoring_and_no_grade_feedback(campaign):
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        qid = _query_id(env)
        feedback = []
        for value in ("41.75", "11.25", "bad!!"):
            feedback.append(_call(env, "write", path="outputs/predictions.json",
                                  content='{"predictions":{"' + qid + '":' + value + '}}'))
        assert len(set(feedback)) == 1
        _submit(env, json.dumps({"predictions": {qid: ANSWER}}))
        env.stop_container()
        assert env.step({"name": "write", "arguments": {"path": "outputs/predictions.json", "content": "{}"}})["done"]
        assert env.grade()["passed"]
        with pytest.raises(RuntimeError, match="already graded"):
            env.grade()
        env.reset()
        assert _query_id(env) == qid
        assert not env.grade()["passed"]


def test_no_rounding_into_tolerance(campaign):
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        _submit(env, '{"predictions":{"' + _query_id(env) + '":42.0000000000000001}}')
        assert env.grade()["score"] == 0


def test_default_sandbox(campaign):
    if not shutil.which("docker") or subprocess.run(
        ["docker", "image", "inspect", "sem-env:latest"], capture_output=True
    ).returncode:
        pytest.skip("Requires a locally installed sem-env:latest image")
    with InvestigationEnv(task="sealed/qidi", seed=0) as env:
        _observe(env)
        check = _call(env, "bash", command=(
            'test -z "$INVESTIGATION_ENV_SEALED_REAL_DIR" && '
            'test ! -e /work/manifest.json && test ! -e /work/held.csv && '
            'test ! -e /work/investigation_env && ! grep -rF PRIVATE- /work && '
            'test ! -w /work/inputs/bed.csv'
        ))
        assert check == "exit_code=0"
        _submit(env, json.dumps({"predictions": {_query_id(env): ANSWER}}))
        # Stop the background writer before opening the submission.
        assert _call(env, "bash", command=(
            '(sleep 30 && echo "{}" > outputs/predictions.json) </dev/null >/dev/null 2>&1 &'
        )) == "exit_code=0"
        assert env.grade()["passed"]
        assert env._container_name is None
        assert _call(env, "bash", command="pwd") == "Episode closed."


def _replace_truth(campaign, data):
    path = campaign / "held.csv"
    path.write_text(data, encoding="utf-8")
    mp = campaign / "manifest.json"
    manifest = json.loads(mp.read_bytes())
    manifest["split_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    mp.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("header", ["query_id,y_true,y_true", "query_id,y_true"])
def test_ambiguous_truth_rejected_before_staging(campaign, tmp_path, header):
    _replace_truth(campaign, f"{header}\n{QUERY},5,41.75\n")
    with pytest.raises(ValueError, match="truth"):
        stage_sealed_campaign(campaign, tmp_path / "workspace")
    assert not (tmp_path / "workspace").exists()


@pytest.mark.parametrize("value", ["41.7499999999999999", "41.74999999999999999999999999999999999"])
def test_no_rounding_of_truth_into_tolerance(campaign, value):
    _replace_truth(campaign, f"query_id,y_true\n{QUERY},{value}\n")
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        _submit(env, json.dumps({"predictions": {_query_id(env): 42}}))
        assert env.grade()["score"] == 0


def test_scalar_tolerance_must_not_silently_round_up(campaign):
    mp = campaign / "manifest.json"
    mp.write_text(mp.read_text().replace('"atol": 0.25', '"atol": 0.2499999999999999999'))
    with pytest.raises(ValueError, match="tolerance"):
        InvestigationEnv("sealed/qidi", 0)


@pytest.mark.parametrize("precision,cutoff", [(12, "19.999999"), (28, "19.99999999999999999999")])
def test_cutoff_does_not_round_up(campaign, tmp_path, precision, cutoff):
    path = campaign / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["observation_cutoff_s"] = cutoff
    path.write_text(json.dumps(manifest))
    work = tmp_path / "decision"
    with localcontext() as ctx:
        ctx.prec = precision
        # A question issued at 20 s is not yet available. It cannot be scored.
        with pytest.raises(ValueError, match="query IDs"):
            stage_sealed_campaign(campaign, work)
        assert not work.exists()
        # Issue just the question earlier and check the data cutoff separately.
        request = campaign / "request.csv"
        request.write_text(request.read_text().replace("1700000020.000", "1700000019.000"))
        manifest["split_sha256"][request.name] = hashlib.sha256(request.read_bytes()).hexdigest()
        path.write_text(json.dumps(manifest))
        stage_sealed_campaign(campaign, work)
    assert [row["bed_c"] for row in _rows(work / "inputs/bed.csv")] == ["26.5"]


def test_observed_value_round_trips(campaign, tmp_path):
    raw = campaign / "temperature_raw.csv"
    raw.write_text(raw.read_text().replace("26.5", "26.512345"))
    path = campaign / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["split_sha256"][raw.name] = hashlib.sha256(raw.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    work = tmp_path / "work"
    stage_sealed_campaign(campaign, work)
    assert _rows(work / "inputs/bed.csv")[0]["bed_c"] == "26.512345"


def test_sealed_snapshot_preserves_previous_run(campaign, tmp_path):
    dest = tmp_path / "saved"
    dest.mkdir()
    (dest / "evidence").write_bytes(b"prior")
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        _submit(env, "{}")
        with pytest.raises(ValueError, match="empty"):
            env.snapshot_outputs(dest)
        assert (dest / "evidence").read_bytes() == b"prior"
        env.snapshot_outputs(tmp_path / "fresh")
        assert (tmp_path / "fresh/predictions.json").read_text() == "{}"


def test_rehashed_wrong_query_fails_before_exposure(campaign, tmp_path):
    _replace_truth(campaign, f"query_id,y_true\nother-machine,{ANSWER}\n")
    with pytest.raises(ValueError, match="query IDs"):
        stage_sealed_campaign(campaign, tmp_path / "trial")
    assert not (tmp_path / "trial").exists()


@pytest.mark.parametrize("guess,passed", [(41.6, True), (37.0, False)])
def test_independent_release(campaign, tmp_path, guess, passed):
    """A trusted scripted participant. Only the evidence holder sees the campaign."""
    from investigation_env.sealed import grade_sealed_campaign

    frozen = tmp_path / "frozen"
    with InvestigationEnv("sealed/qidi", 0, sandbox_mode="local") as env:
        env.reset()
        _submit(env, json.dumps({"predictions": {_query_id(env): guess}}))
        _call(env, "write", path="outputs/analysis.md",
              content="Sensor delay or slow heating. Compare a separate probe at the same time.")
        env.snapshot_outputs(frozen)
        assert env.step({"name": "read", "arguments": {"path": "inputs/query.csv"}})["done"]

    def receipt():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (campaign / "manifest.json", frozen / "predictions.json", frozen / "analysis.md")}

    # Simulate the independent holder retaining the commitment before release.
    committed = receipt()
    (tmp_path / "receipt.json").write_text(json.dumps(committed))
    _, truth = stage_sealed_campaign(campaign, tmp_path / "verification")
    assert list(truth["target_y"].values()) == [float(_target((campaign / "temperature_raw.csv").read_text()))]
    assert receipt() == committed
    result = grade_sealed_campaign(frozen, truth)
    # Only the holder adds the signed residual after release.
    forecast, = json.loads((frozen / "predictions.json").read_bytes())["predictions"].values()
    observation, = truth["target_y"].values()
    result["forecast_minus_observed_C"] = forecast - observation
    (tmp_path / "score.json").write_text(json.dumps(result))
    assert result["forecast_minus_observed_C"] == pytest.approx(-.15 if passed else -4.75)
    assert result["passed"] is passed
    assert receipt() == committed
    copy = tmp_path / "edited"
    shutil.copytree(frozen, copy)
    (copy / "predictions.json").write_text("{}")
    assert hashlib.sha256((copy / "predictions.json").read_bytes()).hexdigest() != committed["predictions.json"]
