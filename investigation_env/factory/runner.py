"""Connect the investigation sandbox to the Factory Zero desk."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import factory_lab
from factory_lab.factory_zero.desk import FactoryZeroDesk, LAB_CALL_HELPER
from rollout_core.sandbox import safe_write_beneath

from ..env_runner import InvestigationEnv
from ..tasks import TaskSpec

FAMILIES = ("electrical", "thermal", "magnetic", "inheritance", "disposition")
GUIDE = """Investigate inside /work with offline scientific Python.
Use the virtual laboratory however you choose. Use from inputs.desk import lab in Python.
lab(action, **kwargs) returns a dict. Every request, including discovery, counts toward 48 plus conclude.
lab("inspect_factory", scope="equipment", asset_filter="G02") or scope materials, schemas, specimens, lineage, fixtures, state_estimate. Large outputs are best filtered with Python.
lab("create_specimen", specimen_id=..., kind=..., material_id=..., geometry={...})
lab("run_operation", operation=..., params={...})
lab("measure", instrument_id=..., target_id=..., config={...})
lab("simulate_what_if", plan=[{"action":..., ...}]) runs a hypothetical; it cannot measure the real build.
lab("manage_order", command=..., params={...})
lab("freeze_prediction", prediction={"decision":..., ...}) before independent verification. Last freeze counts.
lab("conclude", decision=...) closes the investigation. Use the same decision as the frozen forecast.
Read lab/ledger.json for remaining resources and lab/responses for prior results. Only actual successful observations
can support claims. Predict before concluding. Put a short explanation, competing causes and key uncertainty in the forecast.
"""
HELPER = """from inputs.lab_call import call
import uuid

def lab(action, **kwargs):
    return call(uuid.uuid4().hex[:12], dict(action=action, **kwargs))
"""


def image_id(name=None):
    """A replay needs the same container, so runs record its ID rather than its tag."""
    name = name or os.environ.get("SEM_ENV_IMAGE", "sem-env:latest")
    return subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", name], text=True).strip()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid_receipt(record):
    return digest({k: v for k, v in record.items() if k != "sha256"}) == record.get("sha256")


class FactoryInvestigation(InvestigationEnv):
    TASK_SPECS = {n: TaskSpec(n, "factory", "long", "job", 60, n) for n in FAMILIES}
    SYSTEM_PROMPT = GUIDE

    def __init__(
        self,
        task,
        seed,
        root,
        *,
        arm="full",
        inherited=None,
        image=None,
        cpus=None,
    ):
        if task not in FAMILIES:
            raise ValueError(task)
        self.family = importlib.import_module(f".{task}", __package__)
        arms = {
            "electrical": ("full", "hot", "fixture", "shift", "booked", "open"),
            "thermal": ("full", "rails", "carrier", "reversed"),
            "disposition": ("full",),
            "magnetic": ("full", "shuffled", "qualification", "metrology", "exchange"),
        }
        allowed = (self.family.BUILDERS + self.family.SUCCESSORS) if task == "inheritance" else arms[task]
        if arm not in allowed:
            raise ValueError(f"Unknown {task} arm {arm}. Choose from {allowed}")
        self.root = Path(root).absolute()
        self.arm, self.inherited = arm, inherited
        self.worker = None
        self.halt = threading.Event()
        self.desk = None
        self.result = None
        # Docker exposes the mount source via /proc/self/mountinfo. A task-named
        # output directory would disclose the host seed and handoff condition.
        super().__init__(
            task,
            seed,
            docker_image=image or image_id(),
            cpuset_cpus=cpus,
            memory_limit="4g",
        )

    def _readonly_mounts(self, work):
        for subdir in ("responses", "artifacts"):
            yield work / "lab" / subdir, f"/work/lab/{subdir}"

    def _build_instance(self, work_dir):
        self.root.joinpath("audit").mkdir(parents=True, mode=0o700)
        inputs = work_dir / "inputs"
        inputs.mkdir()
        (work_dir / "outputs").mkdir()
        world, brief, hidden = self.family.build(self.seed, inputs, arm=self.arm, inherited=self.inherited)
        (inputs / "lab_call.py").write_text(LAB_CALL_HELPER)
        (inputs / "desk.py").write_text(HELPER)
        (inputs / "brief.md").write_text(brief)
        (work_dir / "GUIDE.md").write_text(GUIDE)
        self.desk = FactoryZeroDesk(work_dir, world, audit_dir=self.root / "audit", max_requests=48)
        self.start = self.desk._public_ledger()
        self.halt.clear()
        return brief, hidden

    def reset(self):
        data = super().reset()
        self._stopped = False
        running = subprocess.check_output(
            ["docker", "inspect", "--format", "{{.Image}}", self._container_name],
            text=True,
        ).strip()
        if running != self.docker_image:
            raise RuntimeError("Unexpected investigator image")
        sources = [__file__, self.family.__file__]
        if self.task in ("magnetic", "disposition", "lots"):
            from sem_env import grader
            from sem_env.generator import fracture_world
            from . import magnetic

            sources.extend([magnetic.__file__, fracture_world.__file__, grader.__file__])
        if self.task == "lots":
            from . import lots_run

            sources.append(lots_run.__file__)
        code = {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sources}
        # Even a change to an equipment description can alter a recorded reply.
        lab = Path(factory_lab.__file__).parent
        for f in sorted([*lab.glob("*.py"), *lab.glob("factory_zero/*.py")]):
            code[f"factory_lab/{f.relative_to(lab)}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        save(
            self.root / "instance.json",
            dict(
                code_sha256=code,
                task=self.task,
                seed=self.seed,
                arm=self.arm,
                image=running,
                handoff_sha256=digest(self.inherited) if self.inherited else None,
                start=self.start,
                prompt=data["messages"],
            ),
        )
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()
        return data

    def _serve(self):
        while not self.halt.wait(0.025):
            self.desk.process_pending(debounce_partial_s=0.12)

    def stop_container(self):
        self.halt.set()
        if self.worker:
            self.worker.join()
            self.worker = None
        super().stop_container()

    def close(self, *, remove_work_dir=True):
        super().close(remove_work_dir=remove_work_dir)
        if self.work_dir is not None and not remove_work_dir:
            shutil.move(self.work_dir, self.root / self.work_dir.name)
            self.work_dir = None

    def _check_write_path(self, raw_path):
        if self._parse_work_rel(raw_path).split("/")[0] in ("inputs", "lab"):
            raise ValueError("Use the lab helper for requests. Observations are read only.")

    def step(self, tool_call):
        if self._stopped or self.turns >= self.turn_cap or self.desk.closed:
            return {"text": "Investigation closed", "images": [], "done": True}
        out = super().step(tool_call)
        out["done"] |= self.desk.closed
        return out

    def submit_raw(self, name, raw):
        """Publish one whole host request before the desk can consume it."""
        if self._stopped:
            raise RuntimeError("Investigation closed")
        # The live helper renames a staged file. Host writes use safe dir-fd
        # traversal and share the scanner's lock until the file is closed.
        with self.desk._lock:
            safe_write_beneath(self.work_dir, f"lab/requests/{name}.json", raw)
        self.desk.process_pending()
        return self.desk.responses_cache[name]

    def call(self, action, **kwargs):
        """Scripted controls submit through the same desk and immutable audit."""
        name = f"b{len(self.desk.responses_cache):03d}"
        return self.submit_raw(name, json.dumps(dict(action=action, **kwargs), allow_nan=False))

    def grade(self):
        if self.result is not None:
            return self.result
        self.stop_container()
        path = self.root / "audit/requests_audit.jsonl"
        trace = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        w = self.desk.world
        p = w.predictions[-1] if w.predictions else {}
        d = w.decisions[-1] if w.decisions else {}
        complete = bool(
            p
            and d
            and self.desk.closed
            and valid_receipt(p)
            and valid_receipt(d)
            and p["payload"].get("decision") == d["payload"]["decision"]
        )
        metrics = self.family.grade(w, self._truth, trace)
        passed = bool(complete and all(metrics[k] for k in ("decision_ok", "forecast_ok", "evidence_ok")))
        if self.task == "inheritance" and self.arm in self.family.BUILDERS and complete:
            save(self.root / "handoff.json", self.family.handoff(w, self._truth, trace))
        self.result = dict(
            score=float(passed),
            passed=passed,
            complete=complete,
            parts=metrics,
            ledger=self.desk._public_ledger(),
            turns=self.turns,
            images=self.images_seen,
            rejected=sum(row["response"].get("status") != "ok" for row in trace),
            prediction_sha256=p.get("sha256"),
            decision_sha256=d.get("sha256"),
        )
        save(self.root / "grade.json", self.result)
        return self.result
