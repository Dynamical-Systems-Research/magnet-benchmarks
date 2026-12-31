"""Run a control on the lot study, replay a run, summarize several, compare controls or draw lots."""

import argparse
import copy
import json
import math
import statistics
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from factory_lab.factory_zero.desk import FactoryZeroDesk

from ..env_runner import InvestigationEnv
from ..tasks import TaskSpec
from . import lots
from .__main__ import _same, replay
from .runner import FactoryInvestigation, image_id, save


class LotInvestigation(FactoryInvestigation):
    TASK_SPECS = {"lots": TaskSpec("lots", "factory", "long", "job", 60, "lots")}

    def __init__(self, seed, root, *, image=None, cpus=None):
        # The parent constructor accepts only its own families.
        self.family = lots
        self.root = Path(root).absolute()
        self.arm, self.inherited = "full", None
        self.worker = self.desk = self.result = None
        self.halt = threading.Event()
        InvestigationEnv.__init__(self, "lots", seed, docker_image=image or image_id(),
                                  cpuset_cpus=cpus, memory_limit="4g")


def _table(grades):
    out = dict(lots=len(grades), complete=sum(g["complete"] for g in grades), passed=sum(g["passed"] for g in grades))
    # Keep the lot as the unit even when both blanks were measured.
    for key in ("excess_usd", "regret_usd", "assay_regret_usd", "diagnostics_usd", "doubt",
                "expected_loss_usd", "loss_usd", "assays", "brier", "finished_brier",
                "max_rel_intercept_error", "false_accept", "coherent", "decision_ok", "forecast_ok"):
        values = [g["parts"][key] for g in grades if g["complete"] and g["parts"].get(key) is not None]
        out[key] = dict(lots=len(values), mean=statistics.fmean(values) if values else None,
                        se=statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None)
    out["mae"] = {}
    for field in lots.magnetic._KEYS:
        values = [statistics.fmean(map(abs, g["parts"]["errors"][field])) for g in grades
                  if g["complete"] and field in g["parts"].get("errors", {})]
        out["mae"][field] = dict(lots=len(values), mean=statistics.fmean(values) if values else None)
    return out


def summarize(roots):
    """One line per lot. Unfinished runs count as lots and never as passes."""
    runs, cohort = {}, None
    for root in map(Path, roots):
        run = json.loads((root / "instance.json").read_text())
        if run["task"] != "lots" or run["seed"] in runs:
            raise ValueError(f"{root} is not a lot run or has a repeated seed")
        manifest = root / "manifest.json"
        policy = json.loads(manifest.read_text()).get("policy") if manifest.exists() else None
        key = run["code_sha256"], run.get("image"), policy
        if cohort is not None and cohort != key:
            raise ValueError(f"{root} ran different code, image or policy")
        cohort = key
        grade = root / "grade.json"
        runs[run["seed"]] = json.loads(grade.read_text()) if grade.exists() else dict(complete=False, passed=False, parts={})
    return _table(list(runs.values()))


def _controls(job):
    """One lot, built once, then each control on its own copy of the lab."""
    seed, policies = job
    grades = {}
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "inputs"
        inputs.mkdir()
        world, brief, hidden = lots.build(seed, inputs)
        for policy in policies:
            own, trace, folder = copy.deepcopy(world), [], Path(tmp) / policy
            folder.mkdir()
            desk = FactoryZeroDesk(folder, own)

            def call(action, **fields):
                request = dict(action=action, **fields)
                reply = desk._handle_request(f"r{len(trace)}", request)
                trace.append(dict(request=request, response=reply))
                return reply

            lots.baseline(call, brief, inputs, policy=policy)
            parts = lots.grade(own, hidden, trace)
            grades[policy] = dict(complete=True, parts=parts, passed=all(
                parts[k] for k in ("decision_ok", "forecast_ok", "evidence_ok")))
    return grades


def compare(seeds, policies=lots.POLICIES, *, jobs=4):
    """Scripted controls on the same lots, on the host and without a container."""
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(_controls, [(seed, policies) for seed in seeds]))
    return dict(seeds=len(rows), controls={p: _table([r[p] for r in rows]) for p in policies})


def draw(count, *, start, stake=250.):
    """Take consecutive seeds, keeping lots where judging variation matters.

    Report `screened` with any result. Keep the start of a live draw private.
    """
    seeds, seed = [], start
    while len(seeds) < count:
        with tempfile.TemporaryDirectory() as tmp:
            hidden = lots.build(seed, Path(tmp))[2]
        if lots.stake(hidden) >= stake:
            seeds.append(seed)
        seed += 1
    return dict(seeds=seeds, screened=seed - start, stake_usd=stake)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--seed", type=int)
    what.add_argument("--replay", type=Path)
    what.add_argument("--summarize", type=Path, nargs="+")
    what.add_argument("--draw", type=int, metavar="COUNT", help="Choose seeds for a comparison, from --start")
    what.add_argument("--compare", type=int, metavar="COUNT", help="Every control on consecutive seeds from --start")
    parser.add_argument("--start", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--policy", choices=lots.POLICIES, default="fitted")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    if args.draw or args.compare:
        if args.start is None:
            parser.error("--start is required")
        out = (draw(args.draw, start=args.start) if args.draw else
               compare(range(args.start, args.start + args.compare), jobs=args.jobs))
        print(json.dumps(out, indent=2))
        return
    if not args.out:
        parser.error("--out is required")
    seed = args.seed
    if args.replay:
        source = json.loads((args.replay / "instance.json").read_text())
        _same(source["task"], "lots", "task")
        _same(source["image"], image_id(), "installed image ID")
        seed = source["seed"]
    args.out.mkdir(parents=True, mode=0o700)
    env = LotInvestigation(seed, args.out)
    try:
        env.reset()
        if args.replay:
            grade = replay(args.replay, env)
        else:
            save(args.out / "manifest.json", {"policy": args.policy})
            lots.baseline(env.call, env.prompt, env.work_dir / "inputs", policy=args.policy)
            grade = env.grade()
        print(json.dumps({"replayed": bool(args.replay), "passed": grade["passed"], "out": str(args.out)}))
    finally:
        env.close(remove_work_dir=False)


if __name__ == "__main__":
    main()
