"""V33: bounded, offline benchmark of the actual pinned serving model."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

BASIS = "local-real-model-asgi"
COUNTS = {"cold": 1, "warm": 16, "concurrent": 32}
CONCURRENCY = 4
MAX_REPORT_BYTES = 16 * 1024
MEMORY_PHASES = ("before_preflight", "after_preflight", "after_requests")
ENV_KEYS = {"platform", "machine", "processor", "logical_cpus", "python",
            "dependencies", "model_sha256", "workload"}


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def summarize(results, elapsed):
    successful = [ms for status, ms in results if status == 200]
    return dict(requests=len(results), successful=len(successful),
                failures=len(results) - len(successful),
                p50_ms=round(percentile(successful, .5), 3) if successful else None,
                p95_ms=round(percentile(successful, .95), 3) if successful else None,
                max_ms=round(max(successful), 3) if successful else None,
                successful_per_second=round(len(successful) / elapsed, 3))


async def execute_phases(request):
    """Fixed fixture count; one true first request, sequential, then batches of four."""
    phases = {}
    index = 0
    for phase, count in COUNTS.items():
        width = CONCURRENCY if phase == "concurrent" else 1
        start = time.perf_counter()
        results = []
        for offset in range(0, count, width):
            batch = await asyncio.gather(*(request(i) for i in range(index, index + width)))
            results.extend(batch)
            index += width
        phases[phase] = summarize(results, max(time.perf_counter() - start, 1e-9))
        if phase == "cold" and phases[phase]["failures"]:
            break
    return phases


def require(condition):
    if not condition:
        raise ValueError("Invalid benchmark report")


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate_report(report):
    """Read only fixed aggregate fields, never echo a baseline's contents."""
    require(type(report) is dict and set(report) == {
        "schema_version", "basis", "environment", "preflight_ms",
        "readiness", "phases", "memory"})
    require(type(report["schema_version"]) is int and report["schema_version"] == 1
            and report["basis"] == BASIS and number(report["preflight_ms"]))
    env = report["environment"]
    require(type(env) is dict and set(env) == ENV_KEYS)
    require(all(type(env[k]) is str and len(env[k]) <= 2048 for k in ENV_KEYS - {"logical_cpus"}))
    require(type(env["logical_cpus"]) is int and env["logical_cpus"] > 0
            and re.fullmatch("[0-9a-f]{64}", env["model_sha256"]) is not None
            and env["workload"] == "v33-fixed-1")
    require(report["readiness"] in ("loaded_verified", "unavailable", "preflight_verified", "unknown"))
    phases = report["phases"]
    require(type(phases) is dict and set(phases) in (set(COUNTS), {"cold"}))
    for k, phase in phases.items():
        require(type(phase) is dict and set(phase) == {
            "requests", "successful", "failures", "p50_ms", "p95_ms", "max_ms",
            "successful_per_second"})
        require(all(type(phase[field]) is int and phase[field] >= 0
                    for field in ("requests", "successful", "failures")))
        require(phase["requests"] == COUNTS[k] == phase["successful"] + phase["failures"])
        require(number(phase["successful_per_second"]))
        metrics = [phase[field] for field in ("p50_ms", "p95_ms", "max_ms")]
        if phase["successful"]:
            require(all(number(v) for v in metrics) and metrics == sorted(metrics))
        else:
            require(metrics == [None] * 3 and phase["successful_per_second"] == 0)
    require((set(phases) == {"cold"}) == (phases["cold"]["failures"] == 1))
    memory = report["memory"]
    require(type(memory) is dict and set(memory) == set(MEMORY_PHASES))
    for sample in memory.values():
        require(type(sample) is dict and set(sample) == {"current_bytes", "peak_bytes"})
        require(all(v is None or type(v) is int and v >= 0 for v in sample.values()))
        if all(v is not None for v in sample.values()):
            require(sample["current_bytes"] <= sample["peak_bytes"])
    return report


def compare(baseline, current):
    validate_report(baseline)
    validate_report(current)
    if baseline["environment"] != current["environment"]:
        return {"status": "incompatible"}
    if any(r["readiness"] != "loaded_verified" or set(r["phases"]) != set(COUNTS)
           or any(v["failures"] for v in r["phases"].values()) for r in (baseline, current)):
        return {"status": "incomplete_or_failed"}
    phases = {}
    for key in COUNTS:
        old, new = baseline["phases"][key], current["phases"][key]
        p95_old, p95_new = old["p95_ms"], new["p95_ms"]
        delta = (p95_new - p95_old) / p95_old * 100 if p95_old else None
        phases[key] = {"p95_change_percent": round(delta, 2) if delta is not None else None,
                       "p95_change_ms": round(p95_new - p95_old, 3),
                       "p95_regression_flag": (delta is not None and delta >= 20
                                               and p95_new - p95_old >= 1)}
    old = baseline["memory"]["after_requests"]["peak_bytes"]
    new = current["memory"]["after_requests"]["peak_bytes"]
    return {"status": "comparable", "phases": phases,
            "peak_memory_change_bytes": new - old if old is not None and new is not None else None,
            "note": "Descriptive comparison only; repeat on the same idle host. Not a CI gate."}


async def measure():
    # Keep imports local: compare mode needs only Python's standard library.
    import httpx
    from app.main import app
    from app.services import model_service
    from app.services.model_integrity import TRUSTED_ARTIFACT
    from tests.benchmark_v27_api import memory_bytes

    def memory():
        current, peak = memory_bytes()
        return dict(current_bytes=current, peak_bytes=peak)

    # Real verified loader, no patch or direct deserialization. Fresh child only.
    if model_service.get_model.cache_info().currsize:
        raise RuntimeError("Cold model cache was already populated")
    snapshots = {"before_preflight": memory()}
    start = time.perf_counter()
    async with app.router.lifespan_context(app):
        preflight_ms = round((time.perf_counter() - start) * 1000, 3)
        snapshots["after_preflight"] = memory()
        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://offline.invalid", trust_env=False) as client:
            async def request(index):
                url = f"https://service.invalid/fixture/{index}?sample=1"
                started = time.perf_counter()
                response = await client.post("/api/v1/analyze", json={"url": url})
                elapsed_ms = (time.perf_counter() - started) * 1000
                status = response.status_code
                if status == 200:
                    data = response.json()
                    if data.get("url") != url or data.get("model_version") != TRUSTED_ARTIFACT.model_version:
                        status = 500
                return status, elapsed_ms

            phases = await execute_phases(request)
            snapshots["after_requests"] = memory()
    packages = ("fastapi", "starlette", "httpx", "scikit-learn",
                "numpy", "scipy", "joblib", "pandas", "tldextract", "anyio", "pydantic")
    dependencies = ";".join(f"{p}={version(p)}" for p in packages)
    dependencies += ";threads=" + ",".join(
        os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    return validate_report(dict(schema_version=1, basis=BASIS,
                environment=dict(platform=platform.platform(), machine=platform.machine(),
                                 processor=platform.processor(), logical_cpus=os.cpu_count() or 1,
                                 python=platform.python_version(), dependencies=dependencies,
                                 model_sha256=TRUSTED_ARTIFACT.sha256, workload="v33-fixed-1"),
                preflight_ms=preflight_ms, readiness=model_service.readiness_model(),
                phases=phases, memory=snapshots))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def read_report(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    require(len(raw) <= MAX_REPORT_BYTES)
    return validate_report(json.loads(raw, object_pairs_hook=_unique_pairs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="command", required=True)
    choices.add_parser("run", help="Run fixed offline workload in a fresh child process")
    comparison = choices.add_parser("compare", help="Compare two explicitly saved reports")
    comparison.add_argument("baseline")
    comparison.add_argument("current")
    choices.add_parser("_worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            output = compare(read_report(args.baseline), read_report(args.current))
        elif args.command == "_worker":
            os.environ.pop("PHISHGUARD_LOG_METRICS", None)
            output = asyncio.run(measure())
        else:
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "_worker"],
                                   env=env, capture_output=True, timeout=90, check=True)
            require(len(child.stdout) <= MAX_REPORT_BYTES)
            output = validate_report(json.loads(child.stdout))
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    except Exception:
        print("Benchmark could not produce a valid report.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
