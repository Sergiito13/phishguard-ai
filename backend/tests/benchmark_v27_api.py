"""Bounded in-process ASGI benchmark; never loads a real model or visits a URL.

Run from backend: python -B -m tests.benchmark_v27_api
The measurements include validation, the real feature extractor and synthetic
predict_proba; not production network, true model or full web server costs.
"""

import asyncio
import ctypes
import json
import math
import os
import platform
import time
from unittest.mock import patch

import httpx
import numpy as np

from app.main import app
from app.services import model_service as service
import predict_url as predictor

ENDPOINT = "/api/v1/analyze"
BATCH = 8
ROUNDS = 16
WARMUP = 8


def memory_bytes():
    """Current and lifetime-peak resident memory (Windows)."""
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return None, int(peak if platform.system() == "Darwin" else peak * 1024)
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    *[(name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                        "PagefileUsage", "PeakPagefileUsage")]]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    data = ProcessMemory()
    data.cb = ctypes.sizeof(data)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(data.WorkingSetSize), int(data.PeakWorkingSetSize)


class FixedProbability:
    def predict_proba(self, values):
        assert values.shape == (1, len(predictor.FEATURE_COLUMNS))
        assert np.isfinite(values).all()
        return np.array([[0.75, 0.25]], dtype=np.float64)


def percentile(values, quantile):
    values = sorted(values)
    return values[math.ceil(quantile * len(values)) - 1]


async def measure():
    latencies = []
    calls = 0
    package = {"model": FixedProbability(), "feature_columns": list(predictor.FEATURE_COLUMNS),
               "threshold": 0.5, "calibrated": False, "model_version": "synthetic-v27-benchmark"}

    def load():
        nonlocal calls
        calls += 1
        return package

    async def request(client, index):
        url = f"https://service.invalid/fixture/{index}?sample=1"
        start = time.perf_counter()
        response = await client.post(ENDPOINT, json={"url": url})
        elapsed = (time.perf_counter() - start) * 1000
        assert response.status_code == 200 and response.json()["url"] == url
        assert response.json()["prediction"] == "not_flagged"
        return elapsed

    service.get_model.cache_clear()
    with patch.object(service, "load_model", load):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://offline.invalid") as client:
            # Cold import/model state excluded from steady-state latency; actual
            # synthetic model retrieval has occurred during this warmup.
            loaded_rss, loaded_peak = memory_bytes()
            for i in range(WARMUP):
                await request(client, i)
            warm_rss, warm_peak = memory_bytes()
            start = time.perf_counter()
            for round_index in range(ROUNDS):
                latencies.extend(await asyncio.wait_for(asyncio.gather(*(
                    request(client, WARMUP + round_index * BATCH + i) for i in range(BATCH)
                )), timeout=10))
            elapsed = time.perf_counter() - start
            end_rss, peak = memory_bytes()
    service.get_model.cache_clear()
    assert calls == 1 and len(latencies) == BATCH * ROUNDS
    mib = lambda value: round(value / 2**20, 2) if value is not None else None
    return {"requests": len(latencies), "concurrency": BATCH, "warmup": WARMUP,
            "successful": len(latencies), "synthetic_loads": calls,
            "elapsed_s": round(elapsed, 6), "throughput_req_s": round(len(latencies) / elapsed, 2),
            "p50_ms": round(percentile(latencies, .50), 3), "p95_ms": round(percentile(latencies, .95), 3),
            "p99_ms": round(percentile(latencies, .99), 3), "max_ms": round(max(latencies), 3),
            "loaded_working_set_mib": mib(loaded_rss), "loaded_peak_mib": mib(loaded_peak),
            "warm_working_set_mib": mib(warm_rss), "warm_peak_mib": mib(warm_peak),
            "end_working_set_mib": mib(end_rss), "process_peak_working_set_mib": mib(peak),
            "python": platform.python_version(), "platform": platform.system(),
            "basis": "ASGI in-process, genuine feature extraction, fixed synthetic estimate; no real estimator or network"}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(measure()), indent=2))
