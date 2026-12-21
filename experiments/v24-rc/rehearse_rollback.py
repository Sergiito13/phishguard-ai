"""Offline release rehearsal. Use only a trusted local API model package."""
import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.error import URLError, HTTPError
from urllib.request import build_opener, ProxyHandler, Request

API_PORT = 18754
API_URL = f"http://127.0.0.1:{API_PORT}/api/v1"
SYNTHETIC_URL = "https://service.invalid/rc-check"
PUBLIC_FIELDS = {
    "url", "prediction", "phishing_score", "threshold",
    "calibrated", "model_version", "features_analyzed",
}
HTTP = build_opener(ProxyHandler({}))
RUN = (
    "import sys, uvicorn; from app.main import app; "
    "import predict_url; from pathlib import Path; "
    "predict_url.MODEL_FILE=Path(sys.argv[1]); "
    "uvicorn.run(app,host='127.0.0.1',port=18754,access_log=False,log_level='critical')"
)


def response(route, body=None):
    request = Request(API_URL + route, data=body, headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(request, timeout=8) as reply:
            return reply.status, json.load(reply)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


@contextmanager
def api(root, artifact):
    with socket.socket() as test_socket:
        test_socket.bind(("127.0.0.1", API_PORT))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "GOTO_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1"}
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", RUN, str(artifact)], cwd=root / "backend", env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        until = time.monotonic() + 25
        while time.monotonic() < until and process.poll() is None:
            try:
                if response("/health")[0] == 200:
                    break
            except URLError:
                pass
            time.sleep(0.15)
        else:
            raise RuntimeError("The isolated FastAPI server failed to start.")
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=8)


class QuietStatic(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def web_assets(root):
    directory = root / "frontend" / "dist"
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietStatic, directory=directory)) as serve:
        worker = Thread(target=serve.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{serve.server_port}"
            with HTTP.open(base, timeout=5) as reply:
                html = reply.read().decode()
            asset = re.search(r'src="(/assets/[A-Za-z0-9._-]+[.]js)"', html)
            if not asset:
                raise RuntimeError("No entry asset in the compiled web build.")
            with HTTP.open(base + asset.group(1), timeout=5) as reply:
                content = reply.read()
            if b"http://127.0.0.1:18754" not in content:
                raise RuntimeError("The compiled web bundle does not target the isolated API.")
            return asset.group(1), sha256(content).hexdigest()
        finally:
            serve.shutdown()
            worker.join(timeout=5)


def rehearsal(previous, candidate, trusted_package):
    before = sha256(trusted_package.read_bytes()).digest()
    released = {}
    payload = json.dumps({"url": SYNTHETIC_URL}).encode()
    with tempfile.TemporaryDirectory(prefix="phishguard-rc-") as temp:
        sandbox = Path(temp)
        for label, root, e0, expected in (
            ("previous", previous, trusted_package, 200),
            ("candidate", candidate, trusted_package, 200),
            ("candidate_missing_package", candidate, sandbox / "not-present.joblib", 503),
            ("restored_previous", previous, trusted_package, 200),
        ):
            asset = web_assets(root)
            with api(root, e0):
                health = response("/health")[0]
                status, result = response("/analyze", payload)
                assert health == 200 and status == expected, (label, health, status)
                if expected == 200:
                    assert set(result) == PUBLIC_FIELDS
                    assert result["url"] == SYNTHETIC_URL
                    assert result["prediction"] in {"not_flagged", "potential_phishing"}
                else:
                    assert set(result) == {"detail"}, "No verdict on service failure"
                released[label] = (asset, status, result)
                print(f"{label}: health HTTP {health}; analyze HTTP {status}; asset {asset[0]}")
    assert released["previous"] == released["restored_previous"], "Rollback failed"
    assert released["previous"][2] == released["candidate"][2], "Synthetic model output changed"
    assert released["candidate"][0] != released["previous"][0], "Web bundle did not switch"
    assert before == sha256(trusted_package.read_bytes()).digest(), "The model package was changed"
    print("PASS: release switch, readiness failure, rollback and model-package integrity.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--trusted-package", type=Path, required=True)
    args = parser.parse_args()
    rehearsal(args.previous.resolve(strict=True), args.candidate.resolve(strict=True),
              args.trusted_package.resolve(strict=True))


if __name__ == "__main__":
    main()
