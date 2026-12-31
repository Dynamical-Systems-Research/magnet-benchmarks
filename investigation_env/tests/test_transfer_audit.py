"""The supplementary audit keeps the historical score and checks unique query IDs."""

import csv

import pytest

from investigation_env.grader import DeliverableError
from investigation_env.real import stage_real_forecast_transfer
from investigation_env.tasks import grade_instance
from investigation_env.transfer_audit import audit


@pytest.mark.parametrize("separator", [",", ", "])
def test_full_coverage_can_hide_directional_error(tmp_path, separator):
    _, truth = stage_real_forecast_transfer(tmp_path)
    with (tmp_path / "forecasts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        f.write(separator.join(["query_id", "p05", "p50", "p95"]) + "\n")
        for key, y in reversed(truth["target_y"].items()):
            writer.writerow([key, y - 1, y + .25, y + 1])
    actual = audit(tmp_path)
    assert actual["official"] == grade_instance(truth["task"], tmp_path, truth)
    assert set(actual["by_quantity"]) == {"Br_kG", "BHmax_MGOe", "Hci_kOe"}
    for part in actual["by_quantity"].values():
        assert part["covered"] == part["predicted_high"] == part["n"] == 6
        assert part["mean_p50_minus_observed"] == .25


@pytest.mark.parametrize("fault", ["duplicate", "foreign", "blank", "missing", "extra", "nan", "crossed"])
def test_reject_ambiguous_forecasts(tmp_path, fault):
    _, truth = stage_real_forecast_transfer(tmp_path)
    rows = ["query_id,p05,p50,p95", *(f"{key},1,2,3" for key in truth["target_y"])]
    if fault == "missing":
        rows.pop()
    elif fault in ("duplicate", "foreign", "blank"):
        rows.append({"duplicate": rows[1], "foreign": "unknown,1,2,3", "blank": ",1,2,3"}[fault])
    else:
        rows[-1] = rows[-1].split(",")[0] + {"extra": ",1,2,3,4", "nan": ",1,nan,3", "crossed": ",3,2,1"}[fault]
    (tmp_path / "forecasts.csv").write_text("\n".join(rows))
    with pytest.raises((ValueError, DeliverableError)):
        audit(tmp_path)
