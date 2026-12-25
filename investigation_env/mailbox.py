"""Generalized race-free host-side file-mailbox lab shared by interactive investigation tasks.

Enforces budgets, deterministic caching, and symlink-safe O_NOFOLLOW I/O strictly on the host.
The agent cannot tamper with authoritative host state or escape /work through symlinks.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rollout_core.sandbox import safe_read_beneath, safe_write_beneath


@dataclass(frozen=True)
class ExtraBudget:
    """Typed secondary resource cap paired with its ledger counter key (must end with '_used')."""

    key: str
    maximum: int

    def __post_init__(self) -> None:
        if not self.key.endswith("_used") or len(self.key) <= len("_used"):
            raise ValueError(f"ExtraBudget.key must end with '_used', got {self.key!r}")
        if self.maximum <= 0:
            raise ValueError(f"ExtraBudget.maximum must be positive, got {self.maximum}")

    @property
    def remaining_key(self) -> str:
        return self.key.removesuffix("_used") + "_remaining"

    @property
    def label(self) -> str:
        return self.key.removesuffix("_used")


class GenericMailboxLab:
    """Host-side interactive lab dispatching JSON requests in /work/lab/requests/*.json."""

    def __init__(
        self,
        work_dir: Path,
        *,
        credit_budget: int,
        handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        initial_state: dict[str, Any] | None = None,
        extra_budget: ExtraBudget | None = None,
    ) -> None:
        if int(credit_budget) <= 0:
            raise ValueError(f"credit_budget must be positive, got {credit_budget}")
        self.work_dir = Path(work_dir)
        self.req_dir = self.work_dir / "lab" / "requests"
        self.resp_dir = self.work_dir / "lab" / "responses"
        self.req_dir.mkdir(parents=True, exist_ok=True)
        self.resp_dir.mkdir(parents=True, exist_ok=True)

        self.credit_budget = int(credit_budget)
        self.extra_budget = extra_budget
        self._handler = handler
        self._lock = threading.Lock()
        self._frozen = False

        self.state: dict[str, Any] = {
            "credits_used": 0,
            "credit_budget": self.credit_budget,
            "observations": [],
            **(dict(initial_state) if initial_state else {}),
        }
        if self.extra_budget is not None:
            self.state["extra_budget_max"] = self.extra_budget.maximum
        self.responses_cache: dict[str, dict[str, Any]] = {}
        self._write_ledger()

    def set_budget_caps(self, *, credit_budget: int, extra_budget_max: int | None = None) -> None:
        """Atomically update active credit and secondary caps in both host state and ledger."""
        if int(credit_budget) <= 0:
            raise ValueError(f"credit_budget must be positive, got {credit_budget}")
        with self._lock:
            self.credit_budget = int(credit_budget)
            self.state["credit_budget"] = self.credit_budget
            if self.extra_budget is not None and extra_budget_max is not None:
                self.extra_budget = ExtraBudget(self.extra_budget.key, int(extra_budget_max))
                self.state["extra_budget_max"] = self.extra_budget.maximum
            self._write_ledger()

    def freeze(self) -> None:
        """Drain any pending complete requests and lock the lab against further mutations before snapshot/grade."""
        self.process_pending(debounce_partial_s=0.0)
        with self._lock:
            self._frozen = True

    def _safe_write_lab(self, rel_path: str, text: str) -> None:
        try:
            safe_write_beneath(self.work_dir, rel_path, text, create_dirs=True)
        except OSError:
            pass

    def _public_ledger(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "credits_used": int(self.state["credits_used"]),
            "credits_remaining": self.credit_budget - int(self.state["credits_used"]),
            "observations": list(self.state["observations"]),
        }
        if self.extra_budget is not None:
            used = int(self.state.get(self.extra_budget.key, 0))
            out[self.extra_budget.key] = used
            out[self.extra_budget.remaining_key] = self.extra_budget.maximum - used
        return out

    def _write_ledger(self) -> None:
        self._safe_write_lab("lab/ledger.json", json.dumps(self._public_ledger(), indent=2) + "\n")

    def export_authoritative_state(self) -> dict[str, Any]:
        """Host-only authoritative record used by grade() and saved for offline re-grading."""
        with self._lock:
            return self._public_ledger()

    def _store_response(self, req_id: str, resp: dict[str, Any]) -> None:
        self.responses_cache[req_id] = resp
        self._safe_write_lab(f"lab/responses/{req_id}.json", json.dumps(resp, indent=2) + "\n")

    def process_pending(self, *, debounce_partial_s: float = 0.0) -> str:
        """Process any new JSON request files safely using O_NOFOLLOW beneath work_dir.

        When debounce_partial_s > 0 (async polling mode), very recently modified files that fail
        JSON parsing are skipped until settled so in-flight writes are not permanently rejected.
        """
        with self._lock:
            if self._frozen:
                return ""
            try:
                lab_dir = self.work_dir / "lab"
                if lab_dir.is_symlink() or self.req_dir.is_symlink() or not self.req_dir.is_dir():
                    return ""
                req_files = sorted(self.req_dir.glob("*.json"))
            except OSError:
                return ""

            processed_msgs: list[str] = []
            now = time.time()
            for req_fp in req_files:
                try:
                    if req_fp.is_symlink() or not req_fp.is_file():
                        continue
                    mtime = req_fp.lstat().st_mtime
                except OSError:
                    continue
                req_id = req_fp.stem
                if not req_id or "/" in req_id or "\\" in req_id or ".." in req_id or req_id.startswith("."):
                    continue
                if req_id in self.responses_cache:
                    resp_fp = self.resp_dir / f"{req_id}.json"
                    try:
                        if not resp_fp.exists() and not resp_fp.is_symlink():
                            self._safe_write_lab(f"lab/responses/{req_id}.json", json.dumps(self.responses_cache[req_id], indent=2) + "\n")
                    except OSError:
                        pass
                    continue

                try:
                    raw_bytes = safe_read_beneath(self.work_dir, f"lab/requests/{req_fp.name}", max_bytes=256_000)
                    req = json.loads(raw_bytes.decode("utf-8"))
                except json.JSONDecodeError:
                    if debounce_partial_s > 0.0 and (now - mtime) < debounce_partial_s:
                        continue
                    resp = {"request_id": req_id, "status": "rejected", "reason": "malformed_request: JSONDecodeError"}
                    self._store_response(req_id, resp)
                    processed_msgs.append(f"{req_id}: rejected")
                    continue
                except Exception as exc:
                    resp = {"request_id": req_id, "status": "rejected", "reason": f"malformed_request: {type(exc).__name__}"}
                    self._store_response(req_id, resp)
                    processed_msgs.append(f"{req_id}: rejected")
                    continue

                try:
                    if not isinstance(req, dict):
                        raise ValueError("request must be a JSON object")
                    obs_before = len(self.state["observations"])
                    resp = self._handler(req, self.state)
                    for obs_item in self.state["observations"][obs_before:]:
                        if isinstance(obs_item, dict):
                            obs_item.setdefault("request_id", req_id)
                    resp = {"request_id": req_id, **resp}
                except Exception as exc:
                    resp = {"request_id": req_id, "status": "rejected", "reason": f"malformed_request: {type(exc).__name__}"}

                self._store_response(req_id, resp)
                processed_msgs.append(f"{req_id}: {resp.get('status', 'unknown')}")

            if processed_msgs:
                self._write_ledger()
                rem_c = self.credit_budget - int(self.state["credits_used"])
                extra_txt = ""
                if self.extra_budget is not None:
                    rem_e = self.extra_budget.maximum - int(self.state.get(self.extra_budget.key, 0))
                    extra_txt = f", {self.extra_budget.label} remaining: {rem_e}"
                return (
                    f"[Lab mailbox processed {len(processed_msgs)} request(s): {', '.join(processed_msgs)}. "
                    f"Credits remaining: {rem_c}{extra_txt}. "
                    "Read /work/lab/responses/<id>.json or /work/lab/ledger.json.]"
                )
            return ""
