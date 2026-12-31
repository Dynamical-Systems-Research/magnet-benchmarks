"""The lot study inside the real investigator container, and its replay."""

import json
import subprocess

import pytest

pytest.importorskip("factory_lab.factory_zero")
pytest.importorskip("cv2")
from investigation_env import TASK_SPECS
from investigation_env.factory import lots_run, runner
from investigation_env.factory.__main__ import replay


def test_lots_stay_out_of_the_other_runner():
    assert "lots" not in runner.FAMILIES and "lots" not in TASK_SPECS
    assert "lots" not in runner.FactoryInvestigation.TASK_SPECS
    with pytest.raises(ValueError):
        runner.FactoryInvestigation("lots", 1, "unused")


@pytest.fixture(scope="module")
def image():
    try:
        return runner.image_id()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Requires the sem-env container")


def test_container_run_and_replay(image, tmp_path):
    src = tmp_path / "private-condition"
    env = lots_run.LotInvestigation(31, src, image=image)
    try:
        first = env.reset()
        assert "private-condition" not in str(first)
        probe = env.step({"name": "bash", "arguments": {"command": """python3 - <<'CODE'
import importlib.util as u, json, os
from inputs.desk import lab
assert not u.find_spec('investigation_env')
assert sorted(os.listdir('inputs')) == ['C.png','E.png','brief.md','coarse.png','desk.py','fine.png','lab_call.py','study.json']
assert lab('measure', instrument_id='B01', target_id='C', config={'archimedes_mode': True})['status'] == 'ok'
assert lab('measure', instrument_id='H01_CORNELL_MPMS3', target_id='C')['status'] == 'unsupported'
print('verified')
CODE"""}})
        assert "verified" in probe["text"] and "exit_code=0" in probe["text"], probe
        env.family.baseline(env.call, env.prompt, env.work_dir / "inputs")
        result = env.grade()
        assert result["complete"] and result["parts"]["evidence_ok"]
    finally:
        env.close(remove_work_dir=False)
    code = json.loads((src / "instance.json").read_text())["code_sha256"]
    # A changed image generator or magnet helper would change the evidence.
    assert {"lots.py", "lots_run.py", "magnetic.py", "fracture_world.py", "factory_lab/factory_zero/instruments.py"} <= code.keys()
    with lots_run.LotInvestigation(31, tmp_path / "again", image=image) as again:
        again.reset()
        assert replay(src, again)["parts"] == json.loads((src / "grade.json").read_text())["parts"]


def test_summary_reports_every_lot_including_unfinished(tmp_path):
    for seed, parts in enumerate((dict(regret_usd=0, excess_usd=10, decision_ok=True, forecast_ok=True, evidence_ok=True),
                                  dict(regret_usd=90, excess_usd=130, decision_ok=False, forecast_ok=True, evidence_ok=True),
                                  dict(decision_ok=False, forecast_ok=False, evidence_ok=False))):
        root = tmp_path / str(seed)
        root.mkdir()
        (root / "instance.json").write_text(json.dumps(dict(task="lots", seed=seed, code_sha256={"lots.py": "a"})))
        (root / "grade.json").write_text(json.dumps(dict(complete=seed < 2, passed=seed == 0, parts=parts)))
    s = lots_run.summarize(sorted(tmp_path.iterdir()))
    assert (s["lots"], s["complete"], s["passed"]) == (3, 2, 1)
    assert s["excess_usd"] == dict(lots=2, mean=70, se=60)
    (tmp_path / "3").mkdir()
    (tmp_path / "3/instance.json").write_text(json.dumps(dict(task="lots", seed=0, code_sha256={"lots.py": "a"})))
    with pytest.raises(ValueError, match="repeated"):
        lots_run.summarize(sorted(tmp_path.iterdir()))
    (tmp_path / "3/instance.json").write_text(json.dumps(dict(task="lots", seed=3, code_sha256={"lots.py": "b"})))
    with pytest.raises(ValueError, match="code"):
        lots_run.summarize(sorted(tmp_path.iterdir()))


def test_draw_keeps_every_contested_lot_in_order(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(lots_run.lots, "build", lambda seed, inputs: (seen.append(seed), None, dict(seed=seed)))
    monkeypatch.setattr(lots_run.lots, "stake", lambda hidden: 100. * (hidden["seed"] % 3))
    assert lots_run.draw(3, start=10, stake=200) == dict(seeds=[11, 14, 17], screened=8, stake_usd=200)
    assert seen == list(range(10, 18))


def test_compare_plays_every_control_on_every_lot():
    out = lots_run.compare([31, 32], ("fitted", "hold"), jobs=2)
    assert out["seeds"] == 2 and set(out["controls"]) == {"fitted", "hold"}
    for row in out["controls"].values():
        assert row["lots"] == row["complete"] == 2 and row["excess_usd"]["lots"] == 2
    # Whatever the evidence, hiding from every shipment buys no trims.
    assert out["controls"]["hold"]["assays"]["mean"] == 0
