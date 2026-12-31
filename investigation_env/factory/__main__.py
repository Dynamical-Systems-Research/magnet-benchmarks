"""Run a blind control, or independently replay a local investigation's desk traffic."""

import argparse
import hashlib
import json
from pathlib import Path

from rollout_core.sandbox import safe_read_beneath

from .runner import FAMILIES, FactoryInvestigation, digest, image_id, save, valid_receipt


def _stable(x):
    if isinstance(x, dict):
        return {
            k: _stable(v)
            for k, v in x.items()
            if k not in ("utc", "frozen_utc", "concluded_utc")
            and not (k == "sha256" and ("prediction_id" in x or "decision_id" in x))
        }
    if isinstance(x, list):
        return [_stable(v) for v in x]
    return x


def _stable_handoff(path):
    # The serialized world also contains newly issued UTC receipts.
    data = json.loads(path.read_text())
    data["checkpoint"] = json.loads(data["checkpoint"])
    return _stable(data)


def _same(a, b, context):
    if a != b:
        raise ValueError(f"Replay differs at {context}")


def replay(source, env, *, regrade=False):
    """Re-run API actions, never shell commands from the investigation."""
    instance = json.loads((source / "instance.json").read_text())
    if "handoff_sha256" in instance:
        _same(digest(env.inherited) if env.inherited else None, instance["handoff_sha256"], "donor checkpoint")
    fresh = json.loads((env.root / "instance.json").read_text())
    for key in ("task", "arm", "seed", "image", "prompt", "start", "handoff_sha256"):
        _same(fresh.get(key), instance.get(key), key)
    if not regrade:
        _same(fresh["code_sha256"], instance["code_sha256"], "source hashes")
    (old,) = source.glob("inv_work_*")
    audit = source / "audit"
    _same(safe_read_beneath(old, "GUIDE.md"), (env.work_dir / "GUIDE.md").read_bytes(), "guide")
    for path in (env.work_dir / "inputs").iterdir():
        if path.is_file():
            _same(safe_read_beneath(old, f"inputs/{path.name}"), path.read_bytes(), path.name)
    ledger = json.loads((source / "grade.json").read_text())
    prediction = decision = None
    log = audit / "requests_audit.jsonl"
    for line in log.read_text().splitlines() if log.exists() else []:
        row = json.loads(line)
        name, q, expected = row["request_id"], row["request"], row["response"]
        req = f"lab/requests/{name}.json"
        raw = safe_read_beneath(old, req)
        _same(hashlib.sha256(raw).hexdigest(), row["request_sha256"], req)
        _same(json.loads(raw), q, req)
        _same(json.loads(safe_read_beneath(old, f"lab/responses/{name}.json")), expected, name)
        if q.get("action") == "freeze_prediction" and expected.get("status") == "ok":
            receipt = json.loads(safe_read_beneath(audit, f"prediction_{expected['prediction_id']}.json"))
            _same(valid_receipt(receipt), True, "prediction digest")
            _same(receipt["sha256"], expected["sha256"], name)
            _same(receipt["payload"], q["prediction"], name)
            prediction = receipt["sha256"]
        if q.get("action") == "conclude" and expected.get("status") == "ok":
            receipt = json.loads((audit / "conclusion.json").read_text())
            _same(valid_receipt(receipt), True, "decision digest")
            decision = receipt["sha256"]
            _same(receipt["sha256"], expected["sha256"], name)
            _same(
                receipt["payload"], q.get("conclusion", {k: v for k, v in q.items() if k != "action"}), name
            )
        env.submit_raw(name, raw)
        answer = json.loads(safe_read_beneath(env.work_dir, f"lab/responses/{name}.json"))
        _same(_stable(answer), _stable(expected), name)
        for path in answer.get("artifact_files", {}).values():
            _same(safe_read_beneath(env.work_dir, path), safe_read_beneath(old, path), path)
    _same(prediction, ledger["prediction_sha256"], "graded prediction")
    _same(decision, ledger["decision_sha256"], "graded decision")
    actual = json.loads(json.dumps(env.grade()))
    keys = ("complete", "ledger", "rejected")
    if not regrade:
        keys += ("passed", "parts", "score")
    handoff = env.root / "handoff.json"
    _same(handoff.exists(), (source / "handoff.json").exists(), "handoff presence")
    if handoff.exists():
        _same(_stable_handoff(handoff), _stable_handoff(source / "handoff.json"), "handoff")
    for key in keys:
        _same(actual[key], ledger[key], key)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--task", choices=FAMILIES)
    task.add_argument("--replay", type=Path)
    parser.add_argument(
        "--regrade", action="store_true", help="With --replay, allow changed source hashes and scoring, still verify inputs and desk traffic"
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--arm", default="full")
    parser.add_argument("--handoff", type=Path, help="Trusted donor's host-only handoff.json")
    parser.add_argument("--policy", default="conventional",
                        help="prior or conventional. Magnetic also supports no_history (qualification), "
                             "no_sem, no_density, no_assay, images_only, assay_only and shuffled.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inherited = json.loads(args.handoff.read_text()) if args.handoff else None
    if args.regrade and not args.replay:
        parser.error("--regrade requires --replay")
    if args.task == "disposition":
        from .disposition import POLICIES
        if args.policy not in POLICIES:
            parser.error("Invalid disposition control")
    elif args.policy not in ("prior", "conventional"):
        if args.replay or args.task != "magnetic":
            parser.error("Ablations require --task magnetic")
        from .magnetic import POLICIES, QUALIFICATION
        if args.policy not in POLICIES or (args.policy == "no_history" and args.arm not in QUALIFICATION):
            parser.error("Invalid magnetic control for this arm")
    if args.replay:
        source = json.loads((args.replay / "instance.json").read_text())
        args.task, args.seed, args.arm = (source[k] for k in ("task", "seed", "arm"))
        _same(source["image"], image_id(), "installed image ID")
    args.out.mkdir(parents=True, mode=0o700)
    env = FactoryInvestigation(args.task, args.seed, args.out, arm=args.arm, inherited=inherited)
    try:
        env.reset()
        if args.replay:
            grade = replay(args.replay, env, regrade=args.regrade)
        else:
            save(args.out / "manifest.json", {"policy": args.policy})
            env.family.baseline(env.call, env.prompt, env.work_dir / "inputs", policy=args.policy)
            grade = env.grade()
        print(json.dumps({"replayed": bool(args.replay), "passed": grade["passed"], "out": str(args.out)}))
    finally:
        env.close(remove_work_dir=False)


if __name__ == "__main__":
    main()
