"""End-to-end checks in the container."""

import json
import subprocess

import pytest

pytest.importorskip("factory_lab.factory_zero")
from investigation_env import InvestigationEnv, TASK_SPECS
from investigation_env.factory.__main__ import replay
from investigation_env.factory.runner import FactoryInvestigation, image_id


def test_opt_in():
    assert not FactoryInvestigation.TASK_SPECS.keys() & TASK_SPECS.keys()
    assert InvestigationEnv.DEFAULT_DOCKER_IMAGE == "sem-env:latest"


@pytest.fixture(scope="module")
def image():
    try:
        return image_id()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Requires the sem-env container")


def test_real_container_and_replay(image, tmp_path):
    src = tmp_path / "secret-condition-101"
    env = FactoryInvestigation("electrical", 101, src, image=image)
    try:
        initial = env.reset()
        assert "secret-condition" not in str(initial)
        sources = json.loads((src / "instance.json").read_text())["code_sha256"]
        assert len(sources["factory_lab/factory_zero/world.py"]) == 64
        probe = env.step(
            {
                "name": "bash",
                "arguments": {
                    "command": """python3 - <<'CODE'
import importlib.util as u
from inputs.desk import lab
assert 'secret-condition' not in open('/proc/self/mountinfo').read()
assert not u.find_spec('investigation_env') and not u.find_spec('factory_lab')
assert not any(line.split()[0] != 'lo' for line in open('/proc/net/route').readlines()[1:] if line.strip())
assert lab('inspect_factory', scope='specimens')['status'] == 'ok'
for folder in ('inputs','lab/artifacts','lab/responses'):
    try:
        open(folder+'/write','w')
    except OSError:
        continue
    raise AssertionError(folder)
print('verified')
CODE"""
                },
            }
        )
        assert "verified" in probe["text"] and "exit_code=0" in probe["text"], probe
        assert (
            "read only"
            in env.step({"name": "write", "arguments": {"path": "inputs/fake", "content": "x"}})["text"]
        )
        env.family.baseline(env.call, env.prompt, env.work_dir / "inputs")
        result = env.grade()
        assert result["passed"] and result["complete"]
        assert env.step({"name": "bash", "arguments": {"command": "exit 1"}})["done"]
        assert env.grade() == result
    finally:
        env.close(remove_work_dir=False)
    with FactoryInvestigation("electrical", 101, tmp_path / "replay", image=image) as again:
        again.reset()
        assert replay(src, again)["passed"]
        identity = src / "instance.json"
        original = identity.read_bytes()
        identity.write_text(json.dumps(dict(json.loads(original), code_sha256={})))
        with pytest.raises(ValueError, match="source hashes"):
            replay(src, again)
        identity.write_bytes(original)
    score = src / "grade.json"
    original = score.read_bytes()
    score.write_text(json.dumps(dict(json.loads(original), score=0.25)))
    with FactoryInvestigation("electrical", 101, tmp_path / "tamper", image=image) as again:
        again.reset()
        with pytest.raises(ValueError, match="score"):
            replay(src, again)
    score.write_bytes(original)
    (receipt,) = (src / "audit").glob("prediction_*.json")
    edited = json.loads(receipt.read_text())
    edited["payload"]["turns"] = 77
    receipt.write_text(json.dumps(edited))
    with FactoryInvestigation("electrical", 101, tmp_path / "changed", image=image) as again:
        again.reset()
        with pytest.raises(ValueError, match="prediction digest"):
            replay(src, again)


@pytest.mark.parametrize("task", list(FactoryInvestigation.TASK_SPECS))
def test_incomplete_commitment(image, tmp_path, task):
    with FactoryInvestigation(task, 102, tmp_path / "empty", image=image) as env:
        env.reset()
        env.call("conclude", decision="hold")
        grade = env.grade()
        assert not grade["passed"] and not grade["complete"]


def test_donor_is_bound_to_instance(tmp_path):
    from types import SimpleNamespace
    from investigation_env.factory.runner import digest

    donor = {"target": "plate", "history": [], "checkpoint": "as received"}
    stamp = {"handoff_sha256": digest(donor)}
    (tmp_path / "instance.json").write_text(json.dumps(stamp))
    altered = dict(donor, checkpoint="replacement")
    with pytest.raises(ValueError, match="donor checkpoint"):
        replay(tmp_path, SimpleNamespace(inherited=altered))


def test_host_request_cannot_be_consumed_mid_write(monkeypatch, tmp_path):
    import threading
    from types import SimpleNamespace
    from investigation_env.factory import runner

    lock = threading.Lock()
    received = {}
    raw = b'{"action":"inspect_factory","scope":"specimens"}'

    def paused_write(root, path, data):
        assert lock.locked()
        assert path == "lab/requests/b000.json" and data == raw

    def process():
        assert not lock.locked()
        received["b000"] = {"status": "ok"}

    monkeypatch.setattr(runner, "safe_write_beneath", paused_write)
    desk = SimpleNamespace(_lock=lock, process_pending=process, responses_cache=received)
    host = SimpleNamespace(_stopped=False, work_dir=tmp_path, desk=desk)
    assert FactoryInvestigation.submit_raw(host, "b000", raw)["status"] == "ok"


def test_handoff_replay_preserves_world_and_rng(tmp_path):
    from investigation_env.factory.__main__ import _stable_handoff

    def read(utc, rng):
        path = tmp_path / "handoff.json"
        path.write_text(json.dumps({"checkpoint": json.dumps({"utc": utc, "rng": rng})}))
        return _stable_handoff(path)

    assert read("first", 4) == read("replay", 4)
    assert read("first", 4) != read("replay", 3)
