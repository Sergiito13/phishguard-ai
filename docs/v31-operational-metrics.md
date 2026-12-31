# V31 - bounded, process-local operational metrics

This feature observes the existing FastAPI service, not target websites. It
adds no HTTP endpoint, network telemetry, persistence, dependency, request
logging, or model/feature/threshold change. All measurements are metadata
from the actual ASGI request lifecycle, without URLs, bodies, query strings,
headers, client addresses, exceptions, predictions or identifiers in the
metrics. Unknown paths/methods and CORS preflights are ignored, never used as
labels. Redirects on the three fixed route families are counted as other
HTTP outcomes. The public API schema and contracts remain unchanged.

## Measurements

- Exactly three route groups: POST analyze and GET health/readiness
  (including trailing slash and mounted root paths).
- One terminal observation per request which reaches the middleware,
  classified as 2xx, 413, 422, other 4xx, 503, other 5xx, other HTTP status,
  cancelled, disconnected, incomplete or exception. A response counts as
  completed after the ASGI final-body send returns, unless a disconnect was
  already observed. Cancelled or failed partial responses do not count as
  successful. The server may not observe every remote disconnect; a returned
  ASGI send is not proof of network delivery. Unhandled application
  exceptions intercepted before an outer ASGI 500 are counted as exceptions.
- Monotonic elapsed nanoseconds from entry to termination, including request
  processing, body handling and local response sending. This is not
  end-to-end client latency, model-only latency or observed network time.
  Fixed disjoint latency buckets have inclusive upper bounds 1, 5, 10, 25,
  50, 100, 250, 500, 1000, 2500 and 5000 ms, plus a final overflow bucket.
  Buckets cover all terminal outcomes, including cancellation/errors.
  Average or percentile intervals can be derived from unsaturated counts;
  exact p95 is not inferred from them. No raw latency samples retained.
- Existing V29 capacity snapshot: configured worker limit, current and peak
  active, admitted/completed/failed/saturated/cancelled-before-start Futures,
  worker total/max latency. Different counting boundaries: a cancelled ASGI
  waiter can still own a worker slot, and an ASGI 503 is not necessarily a
  capacity rejection. Capacity and HTTP counters are not added together.
- Existing last model integrity/readiness state plus actual responses to
  health/readiness probes. This is an observation of the running process, not
  historical uptime, active polling, a deployment SLA, multiworker aggregation,
  a measurement of live internet reachability or model accuracy.

Each route has fixed-size counters and a 12-bin histogram under one lock;
counters cap at 2^63-1 and a per-route counters_saturated flag warns when
truncation occurred. No raw records or unbounded labels. Storage is constant
regardless of traffic. Snapshot returns independent copies; the capacity,
readiness and HTTP snapshots are gathered separately and are not an atomic
cross-subsystem transaction. Counters start at process construction, reset on
restart and are not shared across worker processes. Compare successive
snapshots from the same process, and do not subtract across restarts.

## Operator use

Runtime counting is always in memory; no output by default. From backend,
use the existing serving command with an explicit one-session environment
variable to opt in to aggregate snapshots. Example for a controlled local
instance in PowerShell, with the project's installed Python environment:

    $env:PHISHGUARD_LOG_METRICS = '1'
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info --no-access-log
    # After stopping that dedicated instance, clear the session setting:
    Remove-Item Env:PHISHGUARD_LOG_METRICS

This emits JSON aggregate snapshots through the existing Uvicorn error
logger at INFO every 60 seconds and on normal lifespan shutdown. No file,
remote sink, logging handler or listener is created by V31. If an operator
configures external logging infrastructure independently, these aggregates
may be forwarded by that existing infrastructure; choose a local-only
destination for this use. The example disables ordinary Uvicorn access
logging separately to avoid storing client details from unrelated logs.
No need to enable reporting in a deployed service to use the feature.

For tooling already running inside the actual service process,
app.main.operational_snapshot() returns the same schema; importing it in a
different Python process does not inspect a live server. No token, admin
endpoint, scraper or new route is provided.

## Verification

From backend, reuse the existing compatible Python environment and set
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS
to 1:

    python -B -m pytest -p no:cacheprovider -q tests/test_v31_operational_metrics.py
    python -B -m pytest -p no:cacheprovider -q tests

Tests use synthetic ASGI requests and mocked predictions only. They exercise
the real validation, admission and response handling; concurrency, bounded
storage, fixed labels, copied snapshots, cancellation, disconnect, incomplete
response, exception, logger opt-in/periodic/shutdown and absence of a public
metrics route are checked. No real user request, model unpickling, production
traffic, remote endpoint or capacity/SLA claim is involved.

### Local synthetic sample (Windows, Python 3.12.2)

A separate short in-process ASGI run used a single worker, held one
synthetic prediction while returning one capacity 503, then released it and
issued an invalid URL, synthetic failure and synthetic model-unavailable
request. The snapshot observed 5 analyze responses: 1 successful 2xx, 1
invalid 422, 2 responses with 503, and 1 other 5xx. Capacity recorded 3
admitted/completed Futures, 2 failed, 1 saturation rejection, peak 1/1,
and final active 0. Analyze latency total 5.0875 ms, maximum 3.6656 ms;
four observations at or below 1 ms, one above 1 and at or below 5 ms.
Health returned 200 (0.4017 ms); readiness returned 503 (0.2225 ms,
unknown model state because no model was loaded or preflighted). These
measurements are for synthetic observations in one process, not serving
performance targets. No real API or model was used.

Local validation: 131/131 backend tests, including 8 V31 tests, and 26/26
cross-client contract checks against the prior stable extension checkout.
