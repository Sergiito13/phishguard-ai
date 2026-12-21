"""Opt-in ordinary-loader certification using the trusted archived E0 in a private lab."""

import argparse
import http.client
import json
from pathlib import Path
import platform
import socket
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v24_e0_loopback import FIXTURES, MemoryGuard, fingerprint, require, summary

ROOT = Path(__file__).resolve().parents[2]
SLOT = ROOT / "ml" / "models" / "hgb_baseline.joblib"


def run(args):
    require(not (ROOT / ".git").exists() and SLOT.parent.resolve() == SLOT.parent and
            SLOT.parent.is_dir() and not SLOT.exists() and not SLOT.is_symlink(),
            "private_lab_and_empty_model_slot_required")
    manifest = args.archive / "manifest.json"
    metrics = args.archive / "metrics.json"
    artifact = args.archive / "E0.private.joblib"
    pins = {manifest: args.manifest_sha256, metrics: args.metrics_sha256}
    for path, digest in pins.items():
        require(fingerprint(path) == digest, "archive_metadata_pin_mismatch")
    metadata = json.loads(manifest.read_bytes())
    pins[artifact] = metadata["files"][artifact.name]
    require(fingerprint(artifact) == pins[artifact], "e0_artifact_pin_mismatch")

    guard = MemoryGuard(cap_mib=288)
    sys.path[0:0] = [str(ROOT / "backend"), str(args.site_packages.resolve())]
    from importlib import import_module
    from threadpoolctl import threadpool_limits
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    import uvicorn
    from app.main import app

    service = import_module("app.services.model_service")
    api = import_module("predict_url")
    require(api.MODEL_FILE.resolve() == SLOT, "ordinary_loader_path_changed")
    plan = metadata["plan"]
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__}
    require(plan["versions"] == versions, "archive_runtime_mismatch")
    columns = plan["feature_columns"]
    threshold = json.loads(metrics.read_bytes())["results"]["E0"]["calibrated"]["threshold"]
    require(columns == list(api.FEATURE_COLUMNS) and type(threshold) in (float,int)
            and 0 <= threshold <= 1, "archive_order_or_cutoff_mismatch")
    extractor = import_module("extract_domains").EXTRACTOR
    require(extractor.suffix_list_urls == () and not extractor._cache.enabled, "extractor_not_offline")

    owned = False
    def create_slot():
        nonlocal owned
        stream = SLOT.open("xb")
        owned = True
        return stream

    def clear_slot():
        nonlocal owned
        require(owned and SLOT.is_file() and not SLOT.is_symlink(), "private_slot_not_owned")
        SLOT.unlink()
        owned = False

    with threadpool_limits(limits=1):
        try:
            print("stage:raw_archive_type", flush=True)
            with create_slot() as stream:
                stream.write(artifact.read_bytes())
            require(fingerprint(SLOT) == pins[artifact], "raw_lab_copy_mismatch")
            try:
                service.load_model()
            except ValueError as exc:
                require(str(exc) == "Invalid model package", "unexpected_raw_rejection")
            else:
                raise RuntimeError("raw_archive_incorrectly_accepted")
            clear_slot()
            guard.check()

            print("stage:wrapper_reproduction", flush=True)
            e0 = joblib.load(artifact)
            require(type(e0).__name__ == "HistGradientBoostingClassifier" and
                    np.array_equal(e0.classes_, [0,1]), "unexpected_frozen_estimator")
            # No deployment model-version was archived. The loader's optional
            # field stays absent (normal API fallback is "unknown").
            envelope = dict(model=e0, feature_columns=columns, threshold=threshold, calibrated=False)
            expected = [api.predict_url(url,envelope) for url in FIXTURES]
            rows = np.array([[api.extract_url_features(url)[col] for col in columns]
                             for url in FIXTURES], dtype=np.float64)
            full_scores = e0.predict_proba(rows)
            fingerprints = []
            for rebuild in range(2):
                guard.check()
                with create_slot() as stream:
                    joblib.dump(envelope,stream,compress=3)
                fingerprints.append(fingerprint(SLOT))
                packaged = service.load_model()
                require(set(packaged) == set(envelope) and packaged["threshold"] == threshold and
                        packaged["feature_columns"] == columns and packaged["calibrated"] is False,
                        "ordinary_loader_metadata_drift")
                require(np.array_equal(packaged["model"].predict_proba(rows),full_scores) and
                        [api.predict_url(url,packaged) for url in FIXTURES] == expected,
                        "ordinary_loader_prediction_drift")
                del packaged
                if rebuild == 0:
                    clear_slot()
            require(len(set(fingerprints)) == 1, "wrapper_not_byte_reproducible")
            del e0, envelope
            service.get_model.cache_clear()
            require(service.get_model.cache_info().currsize == 0, "ordinary_loader_not_cold")

            print("stage:ordinary_http", flush=True)
            server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=0,log_level="critical",
                                                    access_log=False,loop="asyncio",http="h11"))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0))
                conn = http.client.HTTPConnection("127.0.0.1",sock.getsockname()[1],timeout=5)
                thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
                def request(i=None):
                    guard.check()
                    start = time.perf_counter_ns()
                    if i is None:
                        conn.request("GET","/api/v1/health")
                    else:
                        conn.request("POST","/api/v1/analyze",json.dumps({"url":FIXTURES[i]}),
                                     {"Content-Type":"application/json"})
                    response = conn.getresponse()
                    payload = json.loads(response.read())
                    return response.status,payload,(time.perf_counter_ns()-start)/1e6

                before = time.perf_counter_ns()
                thread.start()
                try:
                    until = time.monotonic()+8
                    while not server.started and time.monotonic() < until:
                        time.sleep(.025)
                    require(server.started and request()[0] == 200 and
                            service.get_model.cache_info().currsize == 0, "ordinary_health_failed")
                    start_to_health = (time.perf_counter_ns()-before)/1e6
                    status,payload,first = request(0)
                    require(status == 200 and payload == expected[0], "ordinary_first_verdict_changed")
                    warm = []
                    for i in range(60):
                        idx = i % len(FIXTURES)
                        status,payload,elapsed = request(idx)
                        require(status == 200 and payload == expected[idx], "ordinary_warm_verdict_changed")
                        warm.append(elapsed)
                    require(service.get_model.cache_info().misses == 1 and
                            service.get_model.cache_info().hits == len(warm), "ordinary_cache_count_mismatch")
                finally:
                    conn.close()
                    server.should_exit = True
                    thread.join(8)
                    service.get_model.cache_clear()
                require(not thread.is_alive(), "ordinary_lab_server_not_stopped")
            require(fingerprint(SLOT) == fingerprints[-1], "lab_wrapper_mutated")
            for path,digest in pins.items():
                require(fingerprint(path) == digest, "archive_mutated")
            guard.check()
            print(json.dumps({"runtime":versions,"archived_type":"HistGradientBoostingClassifier",
                              "raw_package_rejected":"ValueError: Invalid model package",
                              "lab_rebuilds":2,"byte_reproducible":True,"exact_fixture_parity":len(FIXTURES),
                              "http_matches":len(warm)+1,"listener_to_health_ms":round(start_to_health,3),
                              "first_request_ms":round(first,3),"warm":summary(warm),
                              "rss_peak_mib":round(guard.peak/(1024**2),1),
                              "commit_peak_mib":round(guard.commit/(1024**2),1),
                              "windows_floor_mib":round(guard.floor/(1024**2),1),
                              "e0_version_field":"unknown","e0_calibrated":False}))
        finally:
            if owned:
                clear_slot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-packages",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--metrics-sha256",required=True)
    try:
        run(parser.parse_args())
    except RuntimeError as err:
        code = str(err)
        print(code if code.replace("_","").isalnum() else type(err).__name__, file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(type(err).__name__, file=sys.stderr)
        sys.exit(1)
