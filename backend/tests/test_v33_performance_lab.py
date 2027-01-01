"""Deterministic tests; never benchmark a real machine in CI."""
import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from performance_lab import compare, execute_phases, summarize, validate_report


def test_summary_counts_errors_separately():
    report = summarize([(200, 1.0), (200, 3.0), (503, 0.1)], 0.01)
    assert report == dict(requests=3, successful=2, failures=1,
                          p50_ms=1.0, p95_ms=3.0, max_ms=3.0,
                          successful_per_second=200.0)
    assert summarize([(503, 1.0)], 0.1)["p95_ms"] is None


def test_fixed_workload_and_failed_cold_stops():
    calls = []
    active = peak = 0

    async def request(index):
        nonlocal active, peak
        calls.append(index)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return 200, 1.0

    results = asyncio.run(execute_phases(request))
    assert [(k, v["requests"]) for k, v in results.items()] == [
        ("cold", 1), ("warm", 16), ("concurrent", 32)]
    assert calls == list(range(49))
    assert peak == 4

    async def unavailable(index):
        assert index == 0
        return 503, 1.0

    assert list(asyncio.run(execute_phases(unavailable))) == ["cold"]


def fixture():
    # Entire schema, with synthetic metrics and no identifying URL data.
    return dict(schema_version=1, basis="local-real-model-asgi",
                environment=dict(platform="Windows", machine="AMD64",
                                 processor="synthetic", logical_cpus=8,
                                 python="3.12.14", dependencies="fixture",
                                 model_sha256="0"*64, workload="v33-fixed-1"),
                preflight_ms=1.0, readiness="loaded_verified",
                phases={k: summarize([(200, 10.0)]*n, 1.0)
                        for k, n in (("cold",1),("warm",16),("concurrent",32))},
                memory={k: dict(current_bytes=1024, peak_bytes=2048)
                        for k in ("before_preflight","after_preflight","after_requests")})


def test_compare_only_compatible_successful_reports():
    base = fixture()
    current = copy.deepcopy(base)
    current["phases"]["warm"]["p95_ms"] = 13.0
    current["phases"]["warm"]["max_ms"] = 13.0
    assert compare(base, current)["phases"]["warm"]["p95_change_percent"] == 30.0
    assert compare(base, current)["phases"]["warm"]["p95_regression_flag"] is True
    current["environment"]["python"] = "3.13"
    assert compare(base, current)["status"] == "incompatible"


@pytest.mark.parametrize("change", ["nan", "wrong_count", "extra", "type"])
def test_validate_rejects_malformed_report(change):
    report = fixture()
    if change == "nan":
        report["phases"]["cold"]["p95_ms"] = float("nan")
    elif change == "wrong_count":
        report["phases"]["warm"]["requests"] += 1
    elif change == "extra":
        report["url"] = "private"
    else:
        report["memory"]["after_requests"]["peak_bytes"] = True
    with pytest.raises(ValueError):
        validate_report(report)


def test_compare_cli_rejects_invalid_without_echo(tmp_path):
    p = tmp_path / "report.json"
    p.write_text('{"private":"not-for-output"}')
    cli = Path(__file__).resolve().parents[1] / "performance_lab.py"
    result = subprocess.run([sys.executable, "-B", str(cli), "compare", str(p), str(p)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "not-for-output" not in result.stderr + result.stdout
