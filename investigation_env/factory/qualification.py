"""Describe one cohort of completed magnetic runs after independent desk replay."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def summarize(paths):
    """The sampling unit is the charge. Never pool arms or silently drop incomplete jobs."""
    cohort = None
    seeds, grades, resumed = set(), [], []
    for root in paths:
        instance = json.loads((root / "instance.json").read_text())
        manifest = json.loads((root / "manifest.json").read_text())
        if instance["task"] not in ("magnetic", "disposition"):
            raise ValueError("Expected a magnetic investigation")
        # Early runs recorded the prompt variant as the hashed launcher path.
        feedback = manifest.get(
            "feedback", any(Path(f).name == "feedback.py" for f in manifest.get("sources", {}))
        )
        # The original pilot recorded instrument code in the launcher manifest.
        instruments = instance["code_sha256"].get("factory_lab/factory_zero/instruments.py")
        if instruments is None:
            instruments = next(
                (v for k, v in manifest.get("sources", {}).items() if Path(k).name == "instruments.py"), None
            )
        sources = dict(instance["code_sha256"])
        if instruments is not None:
            sources["factory_lab/factory_zero/instruments.py"] = instruments
        key = (
            hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
            instance["arm"],
            manifest["policy"],
            feedback,
            instance["image"],
            instance["code_sha256"]["magnetic.py"],
            instruments,
            instance["code_sha256"]["disposition.py"] if instance["task"] == "disposition" else None,
        )
        if cohort and cohort != key:
            raise ValueError("Keep arms, policies, prompts, images, task and instrument versions separate")
        cohort = key
        if instance["seed"] in seeds:
            raise ValueError(f"Repeated charge {instance['seed']}")
        seeds.add(instance["seed"])
        grade = json.loads((root / "grade.json").read_text())
        grades.append(grade)
        events = root / "transport.jsonl"
        if (root / "recovery.json").exists() or (
            events.exists()
            and any(json.loads(line)["attempt"] > 1 for line in events.read_text().splitlines())
        ):
            resumed.append(instance["seed"])
    if not grades:
        raise ValueError("No runs")

    code_hash, arm, policy, feedback, image, task_hash, instrument_hash, disposition_hash = cohort
    parts = [g["parts"] for g in grades]
    checks = ["decision_ok", "forecast_ok", "evidence_ok", "false_accept"]
    if arm in ("qualification", "metrology", "exchange"):
        checks += [
            "hot_values_ok",
            "intervention_ok",
            "history_ok",
            "metrology_ok",
            "magnetic_anchor",
            "blanks_intact",
            "within_time",
            "excess_hold",
        ]
    if disposition_hash:
        checks += ["coherent", "probabilities_ok", "hot_values_ok", "intervention_ok", "history_ok",
                   "metrology_ok", "excess_hold", "unnecessary_finish", "within_time", "blanks_intact"]
    counts = {k: sum(bool(p.get(k)) for p in parts) for k in checks}
    if "magnetic_anchor" in checks:
        # Separate a wrong manufacturing prediction from a missed SEM cutoff.
        # Keep the original host verdict, including its evidence requirements.
        accurate = [
            g["parts"] for g in grades
            if g["complete"] and g["parts"].get("decision_ok") and g["parts"].get("forecast_ok")
        ]
        counts["decision_and_forecast_ok"] = len(accurate)
        counts["metrology_only_miss"] = sum(
            p.get("metrology_ok") is False
            and all(p.get(k) for k in ("history_ok", "magnetic_anchor", "blanks_intact", "within_time"))
            for p in accurate
        )
    # Signed errors are forecast minus simulated outcome. Keep the two states
    # separate and expose the denominator when a prediction was malformed.
    errors = {}
    for k in ("intercept_um", "Br_T", "Hci_kOe", "annealed_Hci_kOe"):
        values = [v for p in parts if "errors" in p for v in p["errors"][k]]
        if values:
            errors[k] = dict(
                blanks=len(values),
                high=sum(v > 0 for v in values),
                low=sum(v < 0 for v in values),
                bias=mean(values),
                mae=mean(map(abs, values)),
            )
    brier = [p["brier"] for p in parts if "brier" in p]
    summary = dict(
        arm=arm,
        policy=policy,
        feedback=feedback,
        image=image,
        code_sha256=code_hash,
        magnetic_sha256=task_hash,
        instruments_sha256=instrument_hash,
        charges=len(seeds),
        seeds=sorted(seeds),
        reconnected=sorted(resumed),
        routes=dict(Counter(p["expected"] for p in parts)),
        complete=sum(g["complete"] for g in grades),
        passed=sum(g["passed"] for g in grades),
        counts=counts,
        # A correct disposition can coexist with a failed quantitative forecast.
        decision_by_forecast={
            decision: {
                forecast: sum(
                    g["complete"] and bool(g["parts"].get("decision_ok")) == d
                    and bool(g["parts"].get("forecast_ok")) == f for g in grades
                )
                for forecast, f in (("pass", True), ("fail", False))
            }
            for decision, d in (("correct", True), ("incorrect", False))
        },
        errors=errors,
        probabilities=len(brier),
        mean_brier=mean(brier) if brier else None,
    )
    if disposition_hash:
        summary["disposition_sha256"] = disposition_hash
        # A missing prediction or a mismatched conclusion cannot earn zero loss.
        for field in ("finished_brier", "diagnostics_usd", "loss_usd", "regret_usd"):
            values = [g["parts"][field] for g in grades if g["complete"] and field in g["parts"]]
            summary[field] = dict(charges=len(values), mean=mean(values) if values else None)
    return summary


def paired(original, exchanged):
    """Can one fixed forecast pass both correctly registered microstructures?"""
    a, b = summarize(original), summarize(exchanged)
    if (a["arm"], b["arm"]) != ("qualification", "exchange") or any(
        a[k] != b[k] for k in ("policy", "image", "feedback", "seeds", "code_sha256")
    ):
        raise ValueError("Expected the same charges and investigator in qualification and exchange")

    def index(paths):
        for path in paths:
            instance = json.loads((path / "instance.json").read_text())
            (work,) = path.glob("inv_work_*")
            yield instance["seed"], (instance, work / "inputs", json.loads((path / "grade.json").read_text()))

    alternate = dict(index(exchanged))
    shifts, changes, wins, forecasts = set(), set(), set(), set()
    correct_switches = accurate_pairs = 0
    for seed, (first, inputs, grade) in index(original):
        second, control, other = alternate[seed]
        left, right = grade["parts"], other["parts"]
        x, y = left["truth"], right["truth"]
        if (
            first["prompt"] != second["prompt"]
            or first["start"] != second["start"]
            or x["Br_T"] != y["Br_T"]
            or x["intercept_um"] != y["intercept_um"][::-1]
            or (inputs / "study.json").read_bytes() != (control / "study.json").read_bytes()
            or any(
                (inputs / f"{i}.png").read_bytes() != (control / f"{j}.png").read_bytes()
                for i, j in (("C", "E"), ("E", "C"))
            )
        ):
            raise ValueError(f"Broken exchange pairing for charge {seed}")
        # Predefined by the two hidden outcomes, never by either investigator's success.
        if any(
            abs(v - w) > 0.80 + 2e-12
            for k in ("Hci_kOe", "annealed_Hci_kOe")
            for v, w in zip(x[k], y[k], strict=True)
        ):
            shifts.add(seed)
        if left["expected"] != right["expected"]:
            changes.add(seed)
        if grade["complete"] and other["complete"] and left.get("decision_ok") and right.get("decision_ok"):
            correct_switches += seed in changes
            accurate_pairs += bool(left.get("forecast_ok") and right.get("forecast_ok"))
        if grade["passed"] and other["passed"]:
            wins.add(seed)
        if left.get("hot_values_ok") and right.get("hot_values_ok"):
            forecasts.add(seed)
    return dict(
        qualification=a,
        exchange=b,
        pairs=a["charges"],
        changed_route=len(changes),
        correct_switches=correct_switches,
        decision_and_forecast_both=accurate_pairs,
        passed_both=len(wins),
        disjoint_hot_targets=sorted(shifts),
        disjoint_both_hot_in_tolerance=len(shifts & forecasts),
        disjoint_passed_both=len(shifts & wins),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Original run directories for one arm and policy")
    parser.add_argument(
        "--exchange", nargs="+", type=Path, help="Matched exchange runs for a qualification cohort"
    )
    args = parser.parse_args()
    result = paired(args.runs, args.exchange) if args.exchange else summarize(args.runs)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
