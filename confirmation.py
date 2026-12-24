"""One-time browser decisions for paid Cloud Offload rental confirmation."""

from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


ALLOWED_IDLE_TTL_SECONDS = frozenset({0, 300, 900, 1800})


class ConfirmationError(RuntimeError):
    """A confirmation request was invalid, cancelled, or not answered."""


def _is_processing_interrupted() -> bool:
    """Poll ComfyUI's cancel flag when running inside ComfyUI."""
    try:
        import comfy.model_management
    except ImportError:
        return False
    checker = getattr(comfy.model_management, "processing_interrupted", None)
    if not callable(checker):
        return False
    return bool(checker())


@dataclass
class _PendingConfirmation:
    report: dict[str, Any]
    partition_id: str
    created_at: float = field(default_factory=time.time)
    event: threading.Event = field(default_factory=threading.Event)
    decision: dict[str, Any] | None = None


class ConfirmationBroker:
    """Join one worker thread to one browser response without storing reports."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: dict[str, _PendingConfirmation] = {}

    def open(self, report: dict[str, Any], partition_id: str) -> str:
        confirmation_id = str(uuid.uuid4())
        with self._lock:
            self._pending[confirmation_id] = _PendingConfirmation(
                report=report,
                partition_id=str(partition_id or ""),
                created_at=time.time(),
            )
        return confirmation_id

    def pending_requests(self) -> list[dict[str, Any]]:
        """Return serializable metadata for all currently waiting confirmations."""
        with self._lock:
            items: list[dict[str, Any]] = []
            for confirmation_id, pending in self._pending.items():
                if pending.event.is_set():
                    continue
                items.append(
                    {
                        "confirmation_id": confirmation_id,
                        "partition_id": pending.partition_id,
                        "report": copy.deepcopy(pending.report),
                        "created_at": pending.created_at,
                    }
                )
            return items

    def resolve(self, confirmation_id: str, decision: dict[str, Any]) -> bool:
        with self._lock:
            pending = self._pending.get(str(confirmation_id))
            if pending is None or pending.event.is_set():
                return False
            normalized = self._validated_decision(pending.report, decision)
            pending.decision = normalized
            pending.event.set()
            return True

    def wait(
        self,
        confirmation_id: str,
        *,
        cancellation_event: threading.Event | None = None,
        timeout_seconds: float = 300,
    ) -> dict[str, Any]:
        key = str(confirmation_id)
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        try:
            while True:
                with self._lock:
                    pending = self._pending.get(key)
                if pending is None:
                    raise ConfirmationError("Rental confirmation is no longer active")
                if pending.event.is_set():
                    if pending.decision is None:
                        raise ConfirmationError("Rental confirmation returned no decision")
                    return pending.decision
                if cancellation_event is not None and cancellation_event.is_set():
                    raise ConfirmationError("Cloud partition was cancelled before rental")
                if _is_processing_interrupted():
                    raise ConfirmationError("Cloud partition was cancelled before rental")
                if pending.event.wait(0.1):
                    if pending.decision is None:
                        raise ConfirmationError("Rental confirmation returned no decision")
                    return pending.decision
                if cancellation_event is not None and cancellation_event.is_set():
                    raise ConfirmationError("Cloud partition was cancelled before rental")
                if _is_processing_interrupted():
                    raise ConfirmationError("Cloud partition was cancelled before rental")
                if time.monotonic() >= deadline:
                    raise ConfirmationError("Rental confirmation timed out before launch")
        finally:
            with self._lock:
                self._pending.pop(key, None)

    def discard(self, confirmation_id: str) -> None:
        with self._lock:
            self._pending.pop(str(confirmation_id), None)

    @staticmethod
    def _validated_decision(
        report: dict[str, Any], decision: dict[str, Any]
    ) -> dict[str, Any]:
        if not isinstance(decision, dict):
            raise ConfirmationError("Rental confirmation decision must be an object")
        action = str(decision.get("action") or "").strip().lower()
        if action not in {"start_now", "countdown_elapsed", "cancel"}:
            raise ConfirmationError("Rental confirmation action is not supported")
        if action == "cancel":
            return {"action": "cancel", "dont_show_again": False}
        candidate_ids = {
            str(item.get("candidate_id") or "")
            for item in report.get("candidates") or []
            if item.get("candidate_id")
        }
        candidate_id = str(decision.get("candidate_id") or "")
        if candidate_id not in candidate_ids:
            raise ConfirmationError(
                "The selected GPU is not in the current preflight report"
            )

        normalized: dict[str, Any] = {
            "action": action,
            "candidate_id": candidate_id,
            "dont_show_again": bool(decision.get("dont_show_again")),
        }

        scaling_curve = report.get("scaling_curve") or []
        matched_plan: dict[str, Any] | None = None
        if "plan_id" in decision and decision.get("plan_id") is not None:
            plan_id = str(decision.get("plan_id") or "").strip()
            if not plan_id:
                raise ConfirmationError("Selected plan_id must be a non-empty string")
            if scaling_curve:
                matched_plan = next(
                    (
                        item
                        for item in scaling_curve
                        if isinstance(item, dict)
                        and str(item.get("plan_id") or "") == plan_id
                    ),
                    None,
                )
                if matched_plan is None:
                    raise ConfirmationError(
                        "The selected plan is not in the current preflight scaling curve"
                    )
                if (
                    matched_plan.get("candidate_id")
                    and str(matched_plan["candidate_id"]) != candidate_id
                ):
                    raise ConfirmationError(
                        "Selected candidate_id does not match the chosen scaling curve plan"
                    )
            else:
                rec_plan_id = str(
                    (report.get("recommendation") or {}).get("plan_id") or ""
                )
                if not rec_plan_id or plan_id != rec_plan_id:
                    raise ConfirmationError(
                        "The selected plan is not in the current preflight report"
                    )
            normalized["plan_id"] = plan_id

        if "selected_slots" in decision and decision.get("selected_slots") is not None:
            raw_slots = decision["selected_slots"]
            if isinstance(raw_slots, bool) or not isinstance(raw_slots, int):
                raise ConfirmationError("selected_slots must be an integer between 1 and 16")
            if raw_slots < 1 or raw_slots > 16:
                raise ConfirmationError("selected_slots must be between 1 and 16")
            if matched_plan is not None:
                expected_slots = matched_plan.get("total_slots", matched_plan.get("slots"))
                if expected_slots is not None and int(expected_slots) != raw_slots:
                    raise ConfirmationError(
                        "selected_slots does not match the chosen scaling curve plan"
                    )
            normalized["selected_slots"] = raw_slots

        if (
            "allocation_plan_digest" in decision
            and decision.get("allocation_plan_digest") is not None
        ):
            digest = str(decision["allocation_plan_digest"] or "").strip()
            if not digest:
                raise ConfirmationError("allocation_plan_digest must be non-empty")
            expected_digest = (
                (matched_plan or {}).get("allocation_plan_digest")
                or report.get("allocation_plan_digest")
            )
            if expected_digest and digest != str(expected_digest):
                raise ConfirmationError(
                    "Allocation plan digest does not match the current preflight report"
                )
            normalized["allocation_plan_digest"] = digest

        if (
            "idle_ttl_seconds" in decision
            and decision.get("idle_ttl_seconds") is not None
        ):
            raw_ttl = decision["idle_ttl_seconds"]
            if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
                raise ConfirmationError(
                    "idle_ttl_seconds must be one of 0, 300, 900, 1800"
                )
            if raw_ttl not in ALLOWED_IDLE_TTL_SECONDS:
                raise ConfirmationError(
                    "idle_ttl_seconds must be one of 0, 300, 900, 1800"
                )
            normalized["idle_ttl_seconds"] = raw_ttl

        if "max_cost_usd" in decision and decision.get("max_cost_usd") is not None:
            raw_max_cost = decision["max_cost_usd"]
            if isinstance(raw_max_cost, bool) or not isinstance(
                raw_max_cost, (int, float)
            ):
                raise ConfirmationError("max_cost_usd must be a positive number")
            max_cost = float(raw_max_cost)
            if not math.isfinite(max_cost) or max_cost <= 0:
                raise ConfirmationError("max_cost_usd must be a positive number")
            normalized["max_cost_usd"] = max_cost

        return normalized


confirmation_broker = ConfirmationBroker()
