"""Offline reporting against synthetic V31 snapshots, never a live server."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

CLI = Path(__file__).resolve().parents[1] / "operational_report.py"
LIMIT = (1 << 63) - 1
OUTCOMES = ("2xx", "413", "422", "4xx_other", "503", "5xx_other", "other",
            "cancelled", "disconnected", "incomplete", "exception")


def snapshot():
    return {
        "schema_version": 1, "scope": "process_local",
        "latency_upper_bounds_ms": [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000],
        "routes": {
            name: dict(observations=0, outcomes=dict.fromkeys(OUTCOMES, 0),
                       latency_buckets=[0]*12, latency_ns_total=0, latency_ns_max=0,
                       counters_saturated=False)
            for name in ("analyze", "health", "readiness")
        },
        "capacity": dict(limit=2, active=0, peak_active=0, admitted=0, completed=0,
                         failed=0, saturated=0, cancelled_before_start=0,
                         latency_ns_total=0, latency_ns_max=0),
        "readiness": "unknown",
    }


def observe(snap, route, outcome, ns):
    data = snap["routes"][route]
    data["observations"] += 1
    data["outcomes"][outcome] += 1
    index = next((i for i, bound in enumerate(snap["latency_upper_bounds_ms"])
                  if ns <= bound * 1_000_000), 11)
    data["latency_buckets"][index] += 1
    data["latency_ns_total"] += ns
    data["latency_ns_max"] = max(data["latency_ns_max"], ns)


def invoke(tmp_path, *values, same_process=False):
    paths = []
    for i, value in enumerate(values):
        path = tmp_path / f"snapshot-{i}.json"
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        paths.append(str(path))
    return subprocess.run(
        [sys.executable, "-B", "-E", "-S", str(CLI),
         *(["--same-process"] if same_process else []), *paths],
        capture_output=True, text=True, timeout=10,
    )


def report(tmp_path, *values, same_process=False):
    result = invoke(tmp_path, *values, same_process=same_process)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_single_snapshot_reports_intervals_and_distinct_outcomes(tmp_path):
    snap = snapshot()
    observe(snap, "analyze", "2xx", 1_000_000)
    observe(snap, "analyze", "503", 5_000_000)
    observe(snap, "analyze", "exception", 6_000_000_000)
    snap["capacity"].update(active=1, peak_active=2, admitted=3, completed=2,
                            failed=1, saturated=2)
    result = report(tmp_path, snap)
    row = result["snapshots"][0]["routes"]["analyze"]
    assert row["observations"] == 3
    assert row["outcomes"]["503"] == 1
    assert row["outcomes"]["exception"] == 1
    assert row["p50_ms_interval"] == {"lower_exclusive": 1, "upper_inclusive": 5}
    assert row["p95_ms_interval"] == {"lower_exclusive": 5000, "upper_inclusive": None}
    assert result["snapshots"][0]["capacity"]["at_limit"] is False
    assert result["snapshots"][0]["capacity"]["saturated"] == 2
    assert result["snapshots"][0]["routes"]["health"]["p95_ms_interval"] is None
    assert result["comparison"]["status"] == "not_requested"


def test_same_process_comparison_uses_only_new_counts_and_readiness(tmp_path):
    first = snapshot()
    observe(first, "analyze", "503", 20_000_000)
    first["readiness"] = "unavailable"
    first["capacity"].update(admitted=1, active=1, peak_active=1, saturated=1)
    second = copy.deepcopy(first)
    observe(second, "analyze", "2xx", 4_000_000)
    second["capacity"].update(active=0, completed=1, latency_ns_total=2_000_000,
                              latency_ns_max=2_000_000)
    second["readiness"] = "loaded_verified"
    comparison = report(tmp_path, first, second, same_process=True)["comparison"]
    assert comparison["status"] == "operator_asserted_same_process"
    assert comparison["routes"]["analyze"]["observations"] == 1
    assert comparison["routes"]["analyze"]["outcomes"]["503"] == 0
    assert comparison["routes"]["analyze"]["p95_ms_interval"]["upper_inclusive"] == 5
    assert comparison["routes"]["analyze"]["maximum_ms"] is None
    assert comparison["capacity"]["completed"] == 1
    assert comparison["capacity"]["saturated"] == 0
    assert comparison["readiness_transition"] == ["unavailable", "loaded_verified"]


def test_independent_snapshots_not_subtracted_by_default(tmp_path):
    first = snapshot()
    second = copy.deepcopy(first)
    observe(second, "health", "2xx", 0)
    result = report(tmp_path, first, second)
    assert len(result["snapshots"]) == 2
    assert result["comparison"] == {"status": "independent_snapshots"}


def test_decreased_counters_do_not_claim_recovery(tmp_path):
    first = snapshot()
    observe(first, "analyze", "503", 1)
    first["readiness"] = "unavailable"
    second = snapshot()
    second["readiness"] = "loaded_verified"
    assert report(tmp_path, first, second, same_process=True)["comparison"] == {
        "status": "counter_regression_or_reset"
    }


def test_saturated_fields_suppress_precision_and_deltas(tmp_path):
    first = snapshot()
    second = copy.deepcopy(first)
    observe(second, "analyze", "exception", LIMIT + 1)
    second["routes"]["analyze"].update(
        counters_saturated=True, latency_ns_total=LIMIT, latency_ns_max=LIMIT)
    second["capacity"]["saturated"] = LIMIT
    result = report(tmp_path, first, second, same_process=True)
    row = result["snapshots"][1]["routes"]["analyze"]
    assert row["p50_ms_interval"] is None
    assert row["mean_ms"] is None
    assert result["comparison"]["routes"]["analyze"] == {"status": "saturated"}
    assert result["comparison"]["capacity"] == {"status": "saturated"}


@pytest.mark.parametrize("bad", [
    b'{"SECRET": "private-token"}', b'{"schema_version": 1, "schema_version": 1}',
    b'{"SECRET": NaN}', b"[" * 70000, b'\xff', b'{"private-token":',
])
def test_bad_input_rejected_without_raw_record_details(tmp_path, bad):
    result = invoke(tmp_path, bad)
    assert result.returncode == 2
    assert not result.stdout
    assert result.stderr.strip() == "Invalid or unreadable V31 snapshot."
    assert "private-token" not in result.stderr


def test_inconsistent_counts_or_unexpected_fields_rejected(tmp_path):
    for mutate in (
        lambda s: s["routes"]["health"].update(observations=1),
        lambda s: s["capacity"].update(active=3),
        lambda s: s["routes"]["analyze"].update(observations=True),
        lambda s: s.update(secret="private-token"),
        lambda s: s.update(readiness="private-token"),
    ):
        snap = snapshot()
        mutate(snap)
        result = invoke(tmp_path, snap)
        assert result.returncode == 2
        assert "private-token" not in result.stdout + result.stderr

def test_impossible_latency_aggregates_are_rejected(tmp_path):
    snap = snapshot()
    observe(snap, "health", "2xx", 2_000_000)
    snap["routes"]["health"].update(latency_ns_total=1, latency_ns_max=1)
    assert invoke(tmp_path, snap).returncode == 2


def test_comparison_detects_regressed_histogram_even_if_totals_increase(tmp_path):
    first = snapshot()
    observe(first, "analyze", "2xx", 500_000)
    second = snapshot()
    observe(second, "analyze", "2xx", 3_000_000)
    observe(second, "analyze", "2xx", 5_000_000)
    assert report(tmp_path, first, second, same_process=True)["comparison"] == {
        "status": "counter_regression_or_reset"
    }


def test_real_v31_snapshot_schema_is_accepted_offline(tmp_path):
    # Actual V31 snapshot assembly; CLI runs separately without a live server or model load.
    from app.main import operational_snapshot
    value = json.loads(json.dumps(operational_snapshot()))
    result = report(tmp_path, value)
    assert result["scope"] == "process_local"
    assert result["snapshots"][0]["readiness"] in {
        "unknown", "unavailable", "preflight_verified", "loaded_verified"
    }
    assert set(result["snapshots"][0]["routes"]) == {"analyze", "health", "readiness"}
