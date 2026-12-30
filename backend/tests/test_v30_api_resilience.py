"""Short CI profile of the same offline soak used for local measurement."""

import asyncio

import pytest

from tests.soak_v30_api import SoakConfig, run_soak


@pytest.mark.parametrize("kwargs", [
    {"rounds": 0}, {"rounds": 241}, {"rounds": True},
    {"hold_seconds": -1}, {"hold_seconds": 1.0}, {"hold_seconds": float("nan")},
    {"sample_every": 0}, {"sample_every": 241}, {"budget_seconds": 91},
    {"budget_seconds": 1}, {"budget_seconds": float("inf")},
])
def test_soak_config_rejects_unbounded_work(kwargs):
    with pytest.raises(ValueError):
        SoakConfig(**kwargs)


def test_short_soak_recovers_between_repeated_saturation_and_cancel_cycles():
    report = asyncio.run(run_soak(SoakConfig(rounds=3, hold_seconds=.005, sample_every=1)))
    assert report["rounds_completed"] == 3
    assert report["http_analysis"] == {
        "attempts": 44, "success": 19, "cancelled_awaiters": 6,
        "capacity_503": 12, "model_503": 1, "worker_500": 3, "invalid_422": 3,
    }
    assert report["capacity"]["limit"] == 8
    assert report["capacity"]["peak_active"] == 8
    assert report["capacity"]["active"] == 0
    assert report["capacity"]["admitted"] == report["capacity"]["completed"] == 29
    assert report["capacity"]["saturated"] == 12
    assert report["capacity"]["failed"] == 4
    assert report["capacity"]["cancelled_before_start"] == 0
    assert report["synthetic"]["loads"] == 2
    assert report["synthetic"]["preflights"] == 1
    assert report["synthetic"]["predictions"] == 28
    assert report["probes"]["health_200"] == report["probes"]["ready_200"] == 3
    assert report["probes"]["invalid_422"] == 3
    assert report["log_observations"]["errors"] == 4
    assert report["log_observations"]["private_marker_leaked"] is False
    assert report["memory"]["samples"][0]["phase"] == "warm"
    assert report["memory"]["samples"][-1]["phase"] == "closed"
    assert report["memory"]["samples"][-1]["python_traced_current_bytes"] >= 0
    assert report["latency_ms"]["capacity_503"]["count"] == 12
    assert report["latency_ms"]["recovery_200"]["count"] == 3


def test_budget_timeout_restores_process_local_state_and_stops_tracing():
    from importlib import import_module
    import tracemalloc

    from app.services import model_service

    route = import_module("app.api.routes.analyze")
    original_capacity = route.capacity
    original_loader = model_service.load_model
    with pytest.raises(TimeoutError):
        asyncio.run(run_soak(SoakConfig(rounds=24, hold_seconds=.25, budget_seconds=5)))
    assert route.capacity is original_capacity
    assert model_service.load_model is original_loader
    assert model_service.readiness_model() == "unknown"
    assert model_service.get_model.cache_info().currsize == 0
    assert not tracemalloc.is_tracing()
