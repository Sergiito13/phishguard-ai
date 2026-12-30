# V30 - repeatable offline API resilience soak

Scope: validation only. The existing V29 serving implementation, artifact,
integrity pin, feature extractor, threshold, E0, dataset, training, dependencies,
production configuration and deployment remain unchanged. The new harness is
not an online load test, network scanner or attack. It never opens a listening
socket, visits a target, deserializes the ML artifact or generates a genuine
verdict. All HTTP calls use in-process ASGITransport, reserved synthetic
.invalid addresses and explicitly mocked preflight, loader and prediction.
Real validation, service cache/readiness, executor admission, response
validation, cancellation and error handling are exercised.

## Workload and safety bounds

One preflight and a deliberately failed cold load followed by successful lazy
recovery. Then each cycle:

1. Admit eight analyses, including one designated synthetic prediction failure.
   All eight worker bodies hold on a finite gate for a configured interval.
2. Cancel two awaiting ASGI tasks, without cancelling their executing workers.
   Verify the eight slots are still occupied.
3. Submit four additional valid analyses: all must return the generic capacity
   503 with Retry-After: 1. Probe liveness/readiness and preserve the invalid-URL
   422 precedence while every slot is occupied.
4. Release the workers. Require five contended 200 responses and one deliberate
   500; the cancelled awaiters are not counted as successful client responses.
   Require all actual Futures to complete, no active slots, and a successful
   recovery request. Check cumulative counter deltas on every cycle.

The default CLI uses 120 cycles, a 200 ms minimum synthetic hold per cycle and
a 90 s budget. Configuration rejects more than 240 rounds, holds above
250 ms, invalid sampling intervals and budgets outside 5-90 s. The cooperative
deadline reserves four seconds for cleanup; synthetic workers also have their
own three-second finite wait. An external 90 s process supervisor was used
for the measured run (including interpreter startup). These limits are
harness limits, not production admission/timeout requirements. There is no
unbounded task submission or automatic retry. Raw responses and private input
are not retained in the report. Bounded latency samples and memory checkpoints
are retained for aggregate reporting; this instrumentation itself consumes
some memory. The logger observer checks only aggregate counts and absence of
a synthetic private marker/fixture URL.

The same harness runs three short cycles in the normal Python suite. Tests
also reject unbounded configs and exercise a deadline expiry, ensuring the
test restores the original pool and loader, clears the test cache, and stops
tracemalloc. The long profile is deliberately opt-in, not added to CI.

## Measured local run (Windows, Python 3.12.2)

120/120 rounds; 36.221 s workload, 37.819 s including interpreter/start-stop,
2.859 process CPU seconds. Exact analysis outcomes:

| Outcome | Count |
|---|---:|
| HTTP analysis attempts | 1682 |
| 200 successful client responses | 721 |
| Cancelled ASGI awaiters | 240 |
| Expected 503 capacity | 480 |
| Expected 503 cold model load | 1 |
| Expected 500 synthetic worker fault | 120 |
| Expected 422 malformed URL | 120 |

1082 admitted and 1082 completed Futures; peak active 8/8; final active 0.
121 failed worker outcomes as intentionally injected; 480 saturation rejections;
0 cancelled-before-start Futures. The two cancelled clients per cycle had
already started their workers, and those workers retained admission until
actual finish. 1081 synthetic predictions, two load attempts, one preflight.
120/120 health and readiness probes each returned 200 while saturated. All
120 recovery analyses returned 200. 121 expected generic error log messages;
no fixture URL or private marker leaked in the tested error envelopes/logs.

| Client-side latency (in-process, milliseconds) | p50 | p95 | max |
|---|---:|---:|---:|
| Capacity rejection 503 (480) | 7.009 | 9.002 | 10.458 |
| Health 200 (120) | 6.123 | 8.214 | 8.656 |
| Readiness 200 (120) | 6.092 | 8.034 | 8.428 |
| Invalid URL 422 (120) | 6.399 | 8.762 | 10.267 |
| Recovery 200 (120) | 3.050 | 4.354 | 12.425 |
| Contended 200 (600) | 283.207 | 304.110 | 325.866 |

The contended latency includes the intentional 200 ms minimum worker hold,
other probes and overhead of tracing. No throughput/latency SLA is inferred.
Cold failure/recovery are individual measurements, not percentile estimates.

### Memory and recovery

GC was performed before each sample, after every 12 completed cycles and at
warmup and shutdown. Working set is real Windows process resident memory
(using the existing V27 platform helper); process peak includes its lifetime.
Tracemalloc samples Python allocations only, not RSS, native allocations,
GPU or process-wide memory. Linux/macOS return only the existing peak RSS
metric where current OS RSS is not provided by that helper.

| Sample | Working set MiB | Python traced current MiB |
|---|---:|---:|
| Warm baseline after cold recovery | 109.055 | 0.895 |
| Drained after 120 rounds | 110.992 | 1.091 |
| Closed executor/cache after GC | 110.836 | 1.075 |
| Peak | 111.020 | 1.384 (Python traced peak) |

The final process working set was +1.781 MiB over warm baseline, approximately
0.156 MiB below the last drained sample. Python tracing includes the harness'
bounded latency observations and sampling bookkeeping, so the slight growth
cannot be attributed solely to the API. No stuck slots were observed. One
36-second synthetic run does not prove a lack of memory leaks; longer real
deployment, native ML allocation, multiple worker processes, real network
traffic and concurrent clients remain untested. No deployment SLA or actual
phishing model quality claim is made.

## Reproduction

Use the project's existing compatible Python environment and installed
dependencies. From backend set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS and NUMEXPR_NUM_THREADS to 1, then:

    python -B -m pytest -p no:cacheprovider -q tests
    python -B -m tests.soak_v30_api

For a short local profile:

    python -B -m tests.soak_v30_api --rounds 3 --hold-seconds 0.005 --sample-every 1

Use the cooperative budget plus a dedicated process supervisor with a 90 s
hard cutoff if a strict wall-clock bound including interpreter startup is
needed. The command emits one JSON aggregate report. Keep it local; no new
runtime endpoint or service instrumentation is introduced.

Validation: 123/123 backend tests (13 new V30 cases); 120/120 soak cycles.
Existing V29 cross-client and V27 benchmarks were not repeated because no
serving contract or production implementation changed.
