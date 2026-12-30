# V29 - capacity and serving readiness

Scope: API availability only. No estimator, integrity pin, threshold, features,
training, dataset, E0, deployment, production configuration or dependencies changed.

## Health versus model readiness

`GET /api/v1/health` remains the existing 200 liveness response. It must not be
used as a model availability guarantee. `GET /api/v1/readiness` returns a
fixed, non-cacheable JSON envelope (no URL, paths, version or exception):

| HTTP | `status` | `model` | Meaning |
|--|--|--|--|
| 503 | `not_ready` | `unknown` | No verified startup/cold-load observation, or cache cleared. |
| 200 | `ready` | `preflight_verified` | Last startup preflight verified immutable manifest, runtime distribution metadata and bounded exact file bytes without deserializing. **Not a guarantee of cold load or prediction success, nor a live disk assertion.** |
| 200 | `ready` | `loaded_verified` | A verified package entered the process cache; loaded model remains valid relative to that pin even if its disk file subsequently changes. Not a guarantee of current inference availability or accuracy. |
| 503 | `not_ready` | `unavailable` | Observed preflight or cold-load failure. Exact-pin restoration permits later lazy recovery. |

Readiness reads a tiny RAM state independent of the serving model lock. No
readiness call triggers disk I/O, deserialization, refresh, inference or target
network access. A preflight observation cannot overwrite a newer cold-load
or cache reset decision. V28 cold loading repeats verification of the bytes
and package before cache admission. A failed cold load updates readiness;
subsequent successful lazy load recovers it. The model stays loaded as before.
No endpoint reports a per-request exception, URL, capacity counters or private
paths. Health remains 200 when readiness fails, and both are async to avoid
competing for analysis worker threads. Readiness is an integrity observation,
not load-balancer capacity, congestion, downstream health or deployment SLA.

## Admission and cancellation

`POST /api/v1/analyze` retains V27 schema, transport cap and structural validation
precedence; invalid URLs still return generic 422 even when capacity is full.
A fixed process-wide gate admits at most eight scheduled/running analyses.
A dedicated eight-worker executor runs the existing prediction/response validation;
submissions beyond capacity fail immediately with generic HTTP 503
`{"detail":"Analysis capacity temporarily unavailable."}` and `Retry-After: 1`.
The header is exposed under existing CORS origins. Clients should not infer a
verdict from any 503, and should not automatically retry indefinitely. No retry
loop, dynamic limit, IP tracking, user ID, public metrics endpoint or new dependency.

The slot belongs to the underlying concurrent Future, **not** to the request
coroutine. A cancellation before the worker starts can cancel the Future; a
running worker is not interrupted and retains its slot until actual completion.
The gate counts submitted work, so the executor cannot accumulate an unlimited
queue. A closed gate refuses new admission and waits for executing workers;
process-lifetime executor threads are created lazily and joined on interpreter
shutdown. There is no attempt to kill inference or release its slot early.

Fixed, saturating integer counters in RAM: limit, active/peak active, admitted,
completed, failed worker outcomes, saturated, cancelled-before-start, total and
maximum admission-to-completion latency in nanoseconds. No per-request record,
input, exception or identifier retained; internal snapshot only. Counters are
per process and reset on process restart. The limit does not bound total HTTP
connections, body buffering before admission, proxy workers, worker-process
count or estimator internal threading. It is not IP rate limiting or an SLA.

## Validation (Windows local)

- Five baseline regressions failed as expected before implementation; eight
  new cases now pass. **110/110 Python tests** including the earlier 102.
  Synthetic ASGI saturation test cancels one waiter while its worker is active,
  rejects four extra valid requests while allowing liveness/readiness and
  preserving 422 for malformed URL, then verifies capacity recovers. Explicit
  close waits for the worker; cancelled unscheduled Future releases exactly once.
- **26/26 Node cross-client tests** (React + authorized extension checkout
  including the new protection diagnostic): real ASGI saturation 503 is never
  a verdict; all four readiness states plus liveness are consumed correctly.
  The diagnostics-specific tests are optional when an extension checkout with
  that module is unavailable. No browser, HTTP listener or real URL visited.
- Existing bounded V27 benchmark rerun once: Python 3.12.2, 8 warmups, 128 requests
  in 16 batches of 8, 128 successes and one synthetic load. Actual feature
  extractor, deterministic synthetic estimator. 0.110774 s, 1155.51 requests/s,
  nearest-rank p50 3.952 ms, p95 6.272 ms, p99/max 6.481 ms. Peak/ending process
  working set 112.94 MiB (imports 106.36 MiB, warmup 112.64 MiB). One local point
  measurement, not production throughput or real model performance.

Reproduce from `backend` in existing compatible Python environment, setting
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`
to `1`: `python -B -m pytest -p no:cacheprovider -q tests` and
`python -B -m tests.benchmark_v27_api`. From root, set `PHISHGUARD_PYTHON` and
optional `PHISHGUARD_EXTENSION_DIR`, then run
`node --test frontend/tests/v24-cross-client-contract.test.mjs` (Node 24.22.3).
No actual estimator deserialization/inference in the new tests, only synthetic
fixtures and the existing V28 preflight pin check. No real deployment checked.
