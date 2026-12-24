import threading

import pytest

from confirmation import ConfirmationBroker, ConfirmationError


def report():
    return {
        "candidates": [
            {"candidate_id": "gpu-1"},
            {"candidate_id": "gpu-2"},
        ]
    }


def test_one_time_confirmation_returns_validated_browser_decision():
    broker = ConfirmationBroker()
    confirmation_id = broker.open(report(), "part-1")

    assert broker.resolve(
        confirmation_id,
        {
            "action": "start_now",
            "candidate_id": "gpu-2",
            "dont_show_again": True,
        },
    )
    assert broker.wait(confirmation_id) == {
        "action": "start_now",
        "candidate_id": "gpu-2",
        "dont_show_again": True,
    }
    assert broker.resolve(
        confirmation_id, {"action": "cancel"}
    ) is False


def test_confirmation_rejects_a_candidate_outside_the_safe_report():
    broker = ConfirmationBroker()
    confirmation_id = broker.open(report(), "part-1")

    with pytest.raises(ConfirmationError, match="not in the current preflight"):
        broker.resolve(
            confirmation_id,
            {"action": "start_now", "candidate_id": "gpu-3"},
        )

    broker.discard(confirmation_id)


def test_cancellation_stops_a_waiting_confirmation_before_rental():
    broker = ConfirmationBroker()
    confirmation_id = broker.open(report(), "part-1")
    cancellation = threading.Event()
    cancellation.set()

    with pytest.raises(ConfirmationError, match="cancelled before rental"):
        broker.wait(confirmation_id, cancellation_event=cancellation)


def test_comfyui_processing_interrupted_aborts_wait_within_100ms(monkeypatch):
    import sys
    import time
    import types

    interrupted = {"flag": False}
    comfy_pkg = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.processing_interrupted = lambda: interrupted["flag"]
    comfy_pkg.model_management = mm_mod
    monkeypatch.setitem(sys.modules, "comfy", comfy_pkg)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm_mod)

    broker = ConfirmationBroker()
    confirmation_id = broker.open(report(), "part-1")

    def trigger_interrupt():
        time.sleep(0.02)
        interrupted["flag"] = True

    timer = threading.Thread(target=trigger_interrupt, daemon=True)
    timer.start()
    start = time.monotonic()
    with pytest.raises(ConfirmationError, match="cancelled before rental"):
        broker.wait(confirmation_id, timeout_seconds=10)
    elapsed = time.monotonic() - start
    timer.join(timeout=1)

    assert elapsed < 0.25
    assert broker.resolve(confirmation_id, {"action": "cancel"}) is False


def test_pending_requests_supports_reload_rehydration():
    broker = ConfirmationBroker()
    r1 = report()
    r2 = report()
    id1 = broker.open(r1, "part-1")
    id2 = broker.open(r2, "part-2")

    pending = broker.pending_requests()
    assert [item["confirmation_id"] for item in pending] == [id1, id2]
    assert pending[0]["partition_id"] == "part-1"
    assert pending[0]["report"] == r1

    assert broker.resolve(id1, {"action": "start_now", "candidate_id": "gpu-1"}) is True
    assert [item["confirmation_id"] for item in broker.pending_requests()] == [id2]
    broker.discard(id2)
    assert broker.pending_requests() == []


def test_confirmation_validates_curve_plan_slots_digest_ttl_and_max_cost():
    curve_report = {
        "candidates": [{"candidate_id": "gpu-1"}, {"candidate_id": "gpu-2"}],
        "scaling_curve": [
            {
                "plan_id": "plan-k2",
                "candidate_id": "gpu-2",
                "total_slots": 2,
                "allocation_plan_digest": "sha256:" + "a" * 64,
            }
        ],
    }
    broker = ConfirmationBroker()
    cid = broker.open(curve_report, "part-curve")

    with pytest.raises(ConfirmationError, match="scaling curve"):
        broker.resolve(
            cid,
            {"action": "start_now", "candidate_id": "gpu-2", "plan_id": "plan-nope"},
        )
    with pytest.raises(ConfirmationError, match="selected_slots"):
        broker.resolve(
            cid,
            {"action": "start_now", "candidate_id": "gpu-2", "plan_id": "plan-k2", "selected_slots": 4},
        )
    with pytest.raises(ConfirmationError, match="digest"):
        broker.resolve(
            cid,
            {
                "action": "start_now",
                "candidate_id": "gpu-2",
                "plan_id": "plan-k2",
                "allocation_plan_digest": "sha256:wrong",
            },
        )
    with pytest.raises(ConfirmationError, match="idle_ttl_seconds"):
        broker.resolve(
            cid,
            {"action": "start_now", "candidate_id": "gpu-2", "idle_ttl_seconds": 123},
        )
    with pytest.raises(ConfirmationError, match="max_cost_usd"):
        broker.resolve(
            cid,
            {"action": "start_now", "candidate_id": "gpu-2", "max_cost_usd": 0},
        )

    assert broker.resolve(
        cid,
        {
            "action": "start_now",
            "candidate_id": "gpu-2",
            "plan_id": "plan-k2",
            "selected_slots": 2,
            "allocation_plan_digest": "sha256:" + "a" * 64,
            "idle_ttl_seconds": 300,
            "max_cost_usd": 2.5,
        },
    ) is True
    assert broker.wait(cid) == {
        "action": "start_now",
        "candidate_id": "gpu-2",
        "dont_show_again": False,
        "plan_id": "plan-k2",
        "selected_slots": 2,
        "allocation_plan_digest": "sha256:" + "a" * 64,
        "idle_ttl_seconds": 300,
        "max_cost_usd": 2.5,
    }
