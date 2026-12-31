"""The desk that runs an investigator's file requests against the lab, one action at a time."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import threading
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from factory_lab.safe_files import open_beneath, safe_read_beneath, safe_write_beneath
from factory_lab.strict_json import _decode

from .world import FactoryWorld

LAB_CALL_HELPER = '''"""Minimal stdlib helper for sending requests to the Factory Zero host desk."""
import json, sys, time
from pathlib import Path

def call(name, payload, timeout=120.0):
    req = Path("lab/requests") / f"{name}.json"
    resp = Path("lab/responses") / f"{name}.json"
    req.parent.mkdir(parents=True, exist_ok=True)
    if req.exists() or resp.exists():
        raise ValueError("Use a fresh request name. Read the existing response to replay it.")
    tmp = req.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.rename(req)
    t0 = time.monotonic()
    while True:
        try:
            return json.loads(resp.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            # The desk may still be writing a large response.
            pass
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"Timed out waiting for {resp}")
        time.sleep(0.05)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 inputs/lab_call.py <req_name> '<json_or_path>'", file=sys.stderr)
        sys.exit(2)
    raw = sys.argv[2]
    data = json.loads(raw if raw.lstrip().startswith("{") else Path(raw).read_text(encoding="utf-8"))
    out = call(sys.argv[1], data)
    print(json.dumps(out, indent=2))
'''


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FactoryZeroDesk:
    """Race-free, symlink-safe 8-action host desk bridging an isolated workspace to FactoryWorld."""

    ACTIONS = (
        "inspect_factory",
        "create_specimen",
        "run_operation",
        "measure",
        "simulate_what_if",
        "manage_order",
        "freeze_prediction",
        "conclude",
    )

    def __init__(
        self,
        work_dir: Path | str,
        world: FactoryWorld,
        *,
        audit_dir: Path | str | None = None,
        max_requests: int | None = None,
        max_specimens: int | None = None,
        max_cost_usd: float | None = None,
        session=None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.world = world
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        self.max_requests = int(max_requests) if max_requests is not None else None
        self.max_specimens = int(max_specimens) if max_specimens is not None else None
        self._initial_specimen_count = len(world.specimens)
        self.max_cost_usd = max_cost_usd

        self.req_dir = self.work_dir / "lab" / "requests"
        self.resp_dir = self.work_dir / "lab" / "responses"
        self.art_dir = self.work_dir / "lab" / "artifacts"
        self.req_dir.mkdir(parents=True, exist_ok=True)
        self.resp_dir.mkdir(parents=True, exist_ok=True)
        self.art_dir.mkdir(parents=True, exist_ok=True)
        if self.audit_dir is not None:
            self.audit_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self.responses_cache: dict[str, dict[str, Any]] = {}
        self.closed = False
        self.request_count = 0
        self.call_counts: dict[str, int] = {"compute_exploration": 0, "lab_committed": 0, "records": 0}
        self.session = session
        if session is not None:
            session.attach(self)
        self._write_ledger()

    def _public_ledger(self) -> dict[str, Any]:
        return {
            "requests_logged": self.request_count,
            "requests_allowed": self.max_requests,
            "call_breakdown": dict(self.call_counts),
            "specimens_created_this_job": len(self.world.specimens) - self._initial_specimen_count,
            "specimens_total_in_factory": len(self.world.specimens),
            "specimens_allowed_this_job": self.max_specimens,
            "closed": self.closed,
            "factory_clock_min": round(self.world.factory_clock_min, 2),
            "predictions_frozen": len(self.world.predictions),
            "decisions_recorded": len(self.world.decisions),
            "resources": self.world.economics_summary(),
        }

    def _write_ledger(self) -> None:
        safe_write_beneath(
            self.work_dir,
            "lab/ledger.json",
            json.dumps(self._public_ledger(), indent=2, allow_nan=False) + "\n",
            create_dirs=True,
        )

    def _save_artifacts(self, req_id: str, artifacts: dict[str, Any]) -> dict[str, str]:
        saved: dict[str, str] = {}
        for name, data in artifacts.items():
            if name.endswith("_csv") and isinstance(data, dict):
                cols = list(data.keys())
                n_rows = len(data[cols[0]]) if cols else 0
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(cols)
                for i in range(n_rows):
                    w.writerow([data[c][i] for c in cols])
                rel = f"lab/artifacts/{req_id}/{name}.csv"
                safe_write_beneath(self.work_dir, rel, buf.getvalue())
                saved[name] = rel
            elif name.endswith("_rows") and isinstance(data, list) and data:
                cols = list(data[0].keys())
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=cols)
                w.writeheader()
                w.writerows(data)
                rel = f"lab/artifacts/{req_id}/{name}.csv"
                safe_write_beneath(self.work_dir, rel, buf.getvalue())
                saved[name] = rel
            else:
                rel = f"lab/artifacts/{req_id}/{name}.json"
                safe_write_beneath(
                    self.work_dir, rel, json.dumps(data, indent=2, allow_nan=False) + "\n"
                )
                saved[name] = rel
        return saved

    def _resolve_workspace_file(self, rel_str: str) -> Path:
        p = Path(rel_str)
        if p.is_absolute():
            # Allow /work/... mapped to work_dir
            if str(p).startswith("/work/"):
                p = Path(str(p)[len("/work/") :])
            else:
                raise ValueError("geometry_file must be a path inside the workspace")
        resolved = (self.work_dir / p).resolve()
        if not resolved.is_relative_to(self.work_dir.resolve()):
            raise ValueError("geometry_file path escape refused")
        if resolved.is_symlink() or not resolved.is_file():
            raise FileNotFoundError(f"Workspace geometry file not found: {rel_str}")
        return resolved

    def _persist_prediction(self, record: dict[str, Any]) -> None:
        if self.audit_dir is None:
            return
        name = f"prediction_{record['prediction_id']}.json"
        data = json.dumps(record, indent=2, allow_nan=False) + "\n"
        try:
            fd = open_beneath(self.audit_dir, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError as exc:
            raise ValueError(f"Receipt {name} already exists. Use a fresh audit directory for each world.") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)

    def _handle_request(self, req_id: str, req: dict[str, Any]) -> dict[str, Any]:
        action = str(req.get("action") or "").strip()
        if action not in self.ACTIONS:
            return {
                "status": "rejected",
                "reason": f"Unsupported action {action!r}; valid actions: {list(self.ACTIONS)}",
            }
        fields = {
            "run_operation": {"operation", "params"},
            "measure": {"instrument_id", "target_id", "config"},
            "create_specimen": {"kind", "material_id", "lot_id", "geometry", "geometry_file",
                                "assigned_order_id", "initial_state", "specimen_id"},
        }
        if action in fields:
            extra = req.keys() - fields[action] - {"action", "request_id"}
            if extra:
                return {"status": "rejected", "reason": f"Unsupported {action} fields: {sorted(extra)}"}
        if self.closed and action != "inspect_factory":
            return {"status": "rejected", "reason": "Investigation is already concluded"}
        if self.max_requests is not None and self.request_count >= self.max_requests and action != "conclude":
            return {"status": "rejected", "reason": "Request budget exhausted; submit conclude"}
        if (
            self.max_cost_usd is not None
            and self.world.economics_summary().get("total_cost_usd", self.world.economics_summary().get("total_resource_cost_usd", 0.0)) >= self.max_cost_usd
            and action in ("run_operation", "measure")
        ):
            return {"status": "rejected", "reason": "Factory spending budget exhausted; submit conclude"}

        self.request_count += 1
        if action in ("inspect_factory", "simulate_what_if"):
            self.call_counts["compute_exploration"] += 1
        elif action in ("freeze_prediction", "conclude"):
            self.call_counts["records"] += 1
        else:
            self.call_counts["lab_committed"] += 1
        try:
            if action == "inspect_factory":
                return {
                    "status": "ok",
                    "action": action,
                    "available_actions": list(self.ACTIONS),
                    **self.world.inspect_factory(
                        scope=str(req.get("scope", "all")),
                        asset_filter=req.get("asset_filter"),
                        specimen_id=req.get("specimen_id"),
                    ),
                }

            if action == "create_specimen":
                if self.max_specimens is not None and len(self.world.specimens) - self._initial_specimen_count >= self.max_specimens:
                    return {"status": "rejected", "reason": "Specimen budget for this investigation exhausted"}
                gfile = self._resolve_workspace_file(req["geometry_file"]) if req.get("geometry_file") else None
                res = self.world.create_specimen(
                    kind=str(req.get("kind", "polymer_part")),
                    material_id=str(req["material_id"]),
                    lot_id=req.get("lot_id"),
                    geometry=req.get("geometry"),
                    geometry_file=gfile,
                    assigned_order_id=req.get("assigned_order_id"),
                    initial_state=req.get("initial_state"),
                    specimen_id=req.get("specimen_id"),
                )
                return {"action": action, **res}

            if action == "run_operation":
                res = self.world.run_operation(
                    str(req["operation"]),
                    dict(req.get("params") or {}),
                )
                return {"action": action, **res}

            if action == "measure":
                res = self.world.measure(
                    instrument_id=str(req["instrument_id"]),
                    target_id=req.get("target_id"),
                    config=dict(req.get("config") or {}),
                )
                artifacts = res.pop("artifacts", None)
                if artifacts:
                    res["artifact_files"] = self._save_artifacts(req_id, artifacts)
                return {"action": action, **res}

            if action == "simulate_what_if":
                bad_req_keys = sorted(k for k in req if k not in ("action", "plan", "param_overrides", "initialization", "request_id"))
                if bad_req_keys:
                    return {
                        "status": "rejected",
                        "action": action,
                        "reason": f"Unsupported simulate_what_if request key(s): {bad_req_keys}. Valid keys: ['action', 'plan', 'param_overrides', 'initialization']",
                    }
                plan = req.get("plan")
                if not isinstance(plan, list) or not plan:
                    return {"status": "rejected", "reason": "simulate_what_if requires non-empty list 'plan'"}
                res = self.world.simulate_what_if(
                    plan=plan,
                    param_overrides=req.get("param_overrides"),
                    initialization=str(req.get("initialization", "nominal")),
                )
                return {"action": action, **res}

            if action == "manage_order":
                res = self.world.manage_order(
                    str(req["command"]),
                    dict(req.get("params") or {}),
                )
                return {"action": action, **res}

            if action == "freeze_prediction":
                payload = req.get("prediction")
                if not isinstance(payload, dict) or not payload:
                    return {"status": "rejected", "reason": "freeze_prediction requires non-empty 'prediction' dict"}
                res = self.world.freeze_prediction(payload, persist=self._persist_prediction if self.session is None else None)
                return {"action": action, **res}

            if action == "conclude":
                payload = req.get("conclusion") if isinstance(req.get("conclusion"), dict) else {
                    k: v for k, v in req.items() if k != "action"
                }
                if not payload.get("decision"):
                    return {"status": "rejected", "reason": "conclude requires 'decision' field"}
                res = self.world.conclude(payload)
                self.closed = True
                if self.audit_dir is not None:
                    safe_write_beneath(
                        self.audit_dir,
                        "conclusion.json",
                        json.dumps(self.world.decisions[-1], indent=2, allow_nan=False) + "\n",
                    )
                return {"action": action, **res}

        except (KeyError, ValueError, TypeError, FileNotFoundError) as exc:
            return {"status": "rejected", "action": action, "reason": f"{type(exc).__name__}: {exc}"}

        return {"status": "rejected", "reason": "unhandled_request"}

    def process_pending(self, *, debounce_partial_s: float = 0.0, only: str | None = None) -> list[str]:
        """Process any new JSON request files in lab/requests using O_NOFOLLOW."""
        with self._lock, (self.session.mutex if self.session else nullcontext()):
            if not self.req_dir.is_dir() or self.req_dir.is_symlink():
                return []
            processed: list[str] = []
            now = time.time()
            # A synchronous HTTP request must never pick up another client's
            # uncommitted file after a restart. Native inboxes still drain in order.
            pending = sorted(self.req_dir.glob("*.json")) if only is None else [self.req_dir / f"{only}.json"]
            for req_fp in pending:
                if req_fp.is_symlink() or not req_fp.is_file():
                    continue
                req_id = req_fp.stem
                if req_id in self.responses_cache or not req_id or req_id.startswith("."):
                    continue
                req = {}
                raw = None
                try:
                    mtime = req_fp.lstat().st_mtime
                    raw = safe_read_beneath(self.work_dir, f"lab/requests/{req_fp.name}", max_bytes=512_000)
                    # Keep invalid numbers and ambiguous keys out of both dispatch and audit replay.
                    decoded = _decode(raw)
                    if not isinstance(decoded, dict):
                        raise TypeError("Request must be a JSON object")
                    req = decoded
                    resp = {"request_id": req_id, **self._handle_request(req_id, req)}
                except json.JSONDecodeError:
                    if debounce_partial_s > 0.0 and (now - mtime) < debounce_partial_s:
                        continue
                    resp = {"request_id": req_id, "status": "rejected", "reason": "malformed_json"}
                except Exception as exc:
                    resp = {"request_id": req_id, "status": "rejected", "reason": f"{type(exc).__name__}: {exc}"}

                row = {
                    "utc": _utc(),
                    "request_id": req_id,
                    "request": req,
                    "request_sha256": _sha256_bytes(raw) if raw is not None else None,
                    "response": resp,
                }
                if self.session is not None:
                    self.session.commit(self, row)
                elif self.audit_dir is not None:
                    with (self.audit_dir / "requests_audit.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, allow_nan=False) + "\n")
                self.responses_cache[req_id] = resp
                safe_write_beneath(
                    self.work_dir,
                    f"lab/responses/{req_id}.json",
                    json.dumps(resp, indent=2, allow_nan=False) + "\n",
                )
                processed.append(req_id)

            if processed:
                self._write_ledger()
            return processed
