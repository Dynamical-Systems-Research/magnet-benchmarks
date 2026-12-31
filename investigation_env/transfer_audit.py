"""Host-side diagnostics for a completed public MPMS-3 transfer replay."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rollout_core.sandbox import safe_read_output_bytes

from .grader import DeliverableError, parse_forecast_table
from .real import stage_real_forecast_transfer
from .tasks import grade_instance


def audit(outputs: Path) -> dict:
    """Require one row per public query and report signed errors in each quantity's units."""
    raw = safe_read_output_bytes(outputs, "forecasts.csv", max_bytes=8_000_000)
    if raw is None:
        raise ValueError("Missing or unreadable forecasts.csv")
    # Stage public queries on the host. Both checks use the same captured submission.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        _, truth = stage_real_forecast_transfer(work)
        targets = truth["target_y"]
        (work / "forecasts.csv").write_bytes(raw)
        tbl = parse_forecast_table(work, targets)
        official = grade_instance(truth["task"], work, truth)
        with (work / "target_queries.csv").open(newline="") as f:
            labels = {r["query_id"]: r["quantity"] for r in csv.DictReader(f)}

    by_quantity = {}
    for quantity in sorted(set(labels.values())):
        mask = np.array([labels[key] == quantity for key in targets])
        error = (tbl.p50 - tbl.y_true)[mask]
        covered = ((tbl.y_true >= tbl.p05) & (tbl.y_true <= tbl.p95))[mask]
        by_quantity[quantity] = {
            "n": len(error), "covered": int(covered.sum()), "predicted_high": int((error > 0).sum()),
            "mean_p50_minus_observed": round(float(error.mean()), 6),
            "mae": round(float(np.abs(error).mean()), 6),
        }
    return {"submission_sha256": hashlib.sha256(raw).hexdigest(), "official": official, "by_quantity": by_quantity}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, help="Directory containing forecasts.csv")
    try:
        print(json.dumps(audit(parser.parse_args().outputs), indent=2, allow_nan=False))
    except (DeliverableError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
