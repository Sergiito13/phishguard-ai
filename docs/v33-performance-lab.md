# V33 — Local performance laboratory

An explicit operator command for the tracked, integrity-pinned serving model.
It complements V27 (fixed synthetic estimator), V30 (synthetic resilience soak),
V31 (runtime aggregate counters) and V32 (offline reports). No server or browser
is launched, no model is trained, and no new dependency, API endpoint or
runtime configuration is introduced.

From backend, using the existing project environment and the same reviewed
serving dependencies:

    python -B performance_lab.py run > ..\benchmark-first.json
    python -B performance_lab.py run > ..\benchmark-second.json
    python -B performance_lab.py compare ..\benchmark-first.json ..\benchmark-second.json

In Windows PowerShell 5, use a UTF-8 output encoding (PowerShell 7 defaults to
UTF-8 without BOM); the report reader expects UTF-8 JSON. Keep generated
reports outside Git, and do not benchmark on a live or production process.

## Measurement protocol

- The run command uses a new bounded child process, forcibly reaped on a
  90-second deadline, with OpenMP, MKL and OpenBLAS limited to two threads.
  The internal worker is not the supported entry point.
- It runs the actual FastAPI lifespan and pinned-model integrity checks.
  The measured preflight covers entering the lifespan, not interpreter or
  module import time. The first request runs with an empty model cache and
  includes verified lazy deserialization, real feature extraction and
  estimation. It is not a cold OS filesystem-cache experiment.
- After that first successful request, 16 sequential analyses and 32 analyses
  in batches of four are measured. Fixed reserved .invalid fixtures are only
  passed as strings to the real ASGI API. No HTTP listener, DNS or external
  HTTP request is used; prediction and feature extraction are text-only.
- Reports give attempt, successful and failure counts, nearest-rank p50/p95
  and maximum of successful requests only, and successful requests per second
  over each phase's full elapsed wall time. Failed first requests stop the
  workload. A failed/missing pinned model is never replaced with a stub or
  reported as a successful real-model measurement.
- Windows current and lifetime-peak resident working set are exact OS counters
  in bytes sampled before lifespan, after preflight and after requests.
  POSIX current resident size is unavailable (null); lifetime-peak RSS is
  normalized to bytes by the existing V27 helper. These are whole child
  process measurements, not isolated estimator memory or host free memory.
- Output contains aggregate metrics, package versions, OS/CPU metadata and
  the reviewed model digest, but no URLs, verdicts, user identifiers, request
  or response bodies. No automatic persistence. The caller chooses whether
  to redirect JSON to a file.
- The comparator requires identical protocol, model digest, dependencies,
  Python and platform/CPU metadata. It refuses to interpret unsuccessful or
  incomplete runs. Report files are explicitly chosen, bounded to 16 KiB,
  structurally validated and never echoed on error. Use the same physical
  computer with background load minimized; matching metadata is necessary,
  not proof of identical conditions.
- A p95 change of at least +20% and +1 ms is an advisory regression flag,
  not a production SLA or automatic CI gate. Repeat observations before
  diagnosing; the cold phase is one sample. The tool also reports change in
  peak resident memory when both measurements are available. It cannot
  establish throughput or latency of a deployed process over a real network.

## Verification

    python -B -m pytest -p no:cacheprovider -q tests/test_v33_performance_lab.py

Tests exercise fixed phase sequencing/concurrency, failure stopping, aggregate
statistics, compatible comparison, strict report validation and the real CLI
invalid-file path; no estimator or timing assertion is used in CI.

### Local verification on 2027-01-01

Two fresh actual-model runs on the same Windows development laptop, Python
3.12.14 and scikit-learn 1.9.1, verified 49/49 successful requests each, with
model readiness loaded_verified. Observed (not guaranteed performance):

| Metric | First run | Second run |
| --- | ---: | ---: |
| Lifespan preflight (ms) | 41.357 | 20.104 |
| First analysis (ms) | 2368.092 | 1198.906 |
| Warm p50 / p95 (ms) | 3.752 / 4.343 | 1.953 / 2.396 |
| Concurrent p50 / p95 (ms) | 15.889 / 20.644 | 6.759 / 8.256 |
| Concurrent successful requests/s | 179.809 | 418.153 |
| Peak resident working set (bytes) | 195772416 | 195395584 |

The comparison was compatible with no latency flags; no code or model changed
between runs. The observed variability is a reminder to repeat experiments,
not evidence of an optimization. No production service was measured.
