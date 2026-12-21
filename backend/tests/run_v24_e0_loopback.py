"""Opt-in loopback RC smoke for a trusted, previously pinned E0 archive."""

import argparse
import ctypes as c
from ctypes import wintypes as w
from hashlib import file_digest
import http.client
from importlib import import_module
import json
from pathlib import Path
import platform
import socket
import statistics
import sys
import threading
import time
from unittest.mock import patch

MIB = 1024**2
FIXTURES = ("https://contract.invalid/", "https://portal.contract.invalid/docs/fixture",
            "http://archive.contract.invalid/public/demo")
N_COLD, N_WARM = 5, 120


class Memory(c.Structure):
    _fields_ = [("size", w.DWORD), ("load", w.DWORD)] + [
        (x, c.c_ulonglong) for x in ("total", "available", "page", "apage", "virt", "avirt", "ex")
    ]


class Counters(c.Structure):
    _fields_ = [("size", w.DWORD), ("faults", w.DWORD)] + [
        (x, c.c_size_t) for x in ("peak", "current", "qpp", "qp", "qnp", "qn", "commit", "peak_commit")
    ]


class Basic(c.Structure):
    _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong), ("flags", w.DWORD),
                ("minimum", c.c_size_t), ("maximum", c.c_size_t), ("active", w.DWORD),
                ("affinity", c.c_size_t), ("priority", w.DWORD), ("schedule", w.DWORD)]


class Limits(c.Structure):
    _fields_ = [("basic", Basic), ("io", c.c_ulonglong * 6),
                ("process_limit", c.c_size_t), ("job_limit", c.c_size_t),
                ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


class MemoryGuard:
    def __init__(self, cap_mib=384):
        self.cap = cap_mib
        self.kernel = c.WinDLL("kernel32", use_last_error=True)
        self.kernel.GetCurrentProcess.restype = w.HANDLE
        self.proc = self.kernel.GetCurrentProcess()
        self.counters = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        self.counters.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
        self.kernel.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = w.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.floor, self.peak, self.commit = 2**64 - 1, 0, 0
        start = time.monotonic()
        ready = 0
        while ready < 3:
            if self.check(reserve=0) >= 3072 + self.cap:
                ready += 1
            else:
                ready = 0
                self.floor = 2**64 - 1
            require(time.monotonic() - start < 30, "windows_headroom_not_available")
            time.sleep(.25)
        self.job = self.kernel.CreateJobObjectW(None, None)
        limits = Limits()
        limits.basic.flags = 0x8 | 0x100 | 0x200
        limits.basic.active = 1
        limits.process_limit = limits.job_limit = self.cap * MIB
        require(self.job and self.kernel.SetInformationJobObject(self.job, 9, c.byref(limits), c.sizeof(limits)),
                "windows_job_configuration_failed")
        require(self.kernel.AssignProcessToJobObject(self.job, self.proc), "windows_job_assignment_failed")

    def check(self, reserve=3072):
        mem, process = Memory(), Counters()
        mem.size, process.size = c.sizeof(mem), c.sizeof(process)
        require(self.kernel.GlobalMemoryStatusEx(c.byref(mem)), "windows_memory_unavailable")
        require(self.counters(self.proc, c.byref(process), process.size), "windows_peak_unavailable")
        self.floor = min(self.floor, mem.available)
        self.peak = max(self.peak, process.peak)
        self.commit = max(self.commit, process.peak_commit)
        require(mem.available >= reserve*MIB and self.peak <= self.cap*MIB, "windows_memory_guard_failed")
        return mem.available/MIB


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summary(times):
    ordered = sorted(times)
    return dict(n=len(times), p50_ms=round(statistics.median(ordered), 3),
                p95_ms=round(ordered[-(len(ordered)//20+1)], 3))


def run(args):
    guard = MemoryGuard()
    root = Path(__file__).resolve().parents[2]
    sys.path[0:0] = [str(root/"backend"), str(args.site_packages.resolve())]
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    import uvicorn
    from app.main import app
    from threadpoolctl import threadpool_limits

    service = import_module("app.services.model_service")
    prediction = import_module("predict_url")
    extractor = import_module("extract_domains").EXTRACTOR
    require(extractor.suffix_list_urls == () and not extractor._cache.enabled, "extractor_not_offline")
    manifest = args.archive/"manifest.json"
    metrics = args.archive/"metrics.json"
    artifact = args.archive/"E0.private.joblib"
    expected = {manifest: args.manifest_sha256, metrics: args.metrics_sha256}
    for path, digest in expected.items():
        require(fingerprint(path) == digest, "archive_metadata_mismatch")
    metadata = json.loads(manifest.read_bytes())
    expected[artifact] = metadata["files"][artifact.name]
    require(fingerprint(artifact) == expected[artifact], "e0_artifact_mismatch")
    plan = metadata["plan"]
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__}
    require(plan["versions"] == versions, "archive_runtime_mismatch")
    columns = plan["feature_columns"]
    require(columns == list(prediction.FEATURE_COLUMNS), "archive_feature_order_mismatch")
    # The archived estimator is not the default deployed joblib package.
    # An in-memory test adapter supplies only its original cutoff and metadata.
    threshold = json.loads(metrics.read_bytes())["results"]["E0"]["calibrated"]["threshold"]
    loads = 0
    def load_frozen_e0():
        nonlocal loads
        loads += 1
        return dict(model=joblib.load(artifact), feature_columns=columns, threshold=threshold,
                    calibrated=False, model_version="E0-frozen-development")

    cold, warm = [], []
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical",
                                            access_log=False, loop="asyncio", http="h11"))
    with socket.socket() as sock, threadpool_limits(limits=1):
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        def request(url=None):
            guard.check()
            start = time.perf_counter_ns()
            if url is None:
                connection.request("GET", "/api/v1/health")
            else:
                connection.request("POST", "/api/v1/analyze", json.dumps({"url":url}),
                                   {"Content-Type":"application/json"})
            res = connection.getresponse()
            payload = json.loads(res.read())
            return res.status, payload, (time.perf_counter_ns()-start)/1e6

        def scored(url):
            status, payload, elapsed = request(url)
            require(status == 200 and payload["url"] == url and payload["threshold"] == threshold
                    and payload["features_analyzed"] == len(columns)
                    and payload["model_version"] == "E0-frozen-development"
                    and payload["calibrated"] is False
                    and payload["prediction"] in {"not_flagged","potential_phishing"}
                    and 0 <= payload["phishing_score"] <= 1, "invalid_frozen_e0_verdict")
            return elapsed

        try:
            until = time.monotonic() + 8
            while not server.started and time.monotonic() < until:
                time.sleep(.025)
            require(server.started and request()[0] == 200, "loopback_not_ready")
            with patch.object(service,"load_model",side_effect=load_frozen_e0):
                for i in range(N_COLD):
                    service.get_model.cache_clear()
                    cold.append(scored(FIXTURES[i%len(FIXTURES)]))
                for i in range(N_WARM):
                    warm.append(scored(FIXTURES[i%len(FIXTURES)]))
            require(loads == N_COLD, "unexpected_cached_loader_count")
            for failure,status in ((FileNotFoundError("SYNTHETIC"),503),(ValueError("SYNTHETIC"),422),
                                   (RuntimeError("SYNTHETIC"),500)):
                service.get_model.cache_clear()
                with patch.object(service,"load_model",side_effect=failure):
                    code,payload,_ = request(FIXTURES[0])
                    require(code == status and set(payload)=={"detail"} and "SYNTHETIC" not in payload["detail"],
                            "failure_emitted_verdict_or_detail")
        finally:
            connection.close()
            server.should_exit = True
            thread.join(8)
            service.get_model.cache_clear()
        require(not thread.is_alive(), "loopback_not_stopped")
    for path, digest in expected.items():
        require(fingerprint(path) == digest, "archive_mutated")
    guard.check()
    print(json.dumps({"runtime":versions,"artifact":"E0-frozen-development","cold_cache":summary(cold),
                      "warm":summary(warm),"loads":loads,"rss_peak_mib":round(guard.peak/MIB,1),
                      "commit_peak_mib":round(guard.commit/MIB,1),"windows_floor_mib":round(guard.floor/MIB,1),
                      "failure_statuses":[503,422,500],"archive_pins_verified_before_and_after":True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--site-packages",required=True,type=Path)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--metrics-sha256",required=True)
    run(parser.parse_args())
