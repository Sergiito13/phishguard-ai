# V27 — API robustness

Local synthetic regression on `develop`, independent of V26. No model, threshold, feature schema, training data, prediction corpus, production configuration or deployment changes. No website visited. No new dependencies.

## Reproduced defects and fixes

The initial 30 V27 cases had 25 failures on the unchanged API; 5 passed. The failures represented four distinct defects, not 25 unrelated vulnerabilities.

- Invalid request schemas returned framework validation envelopes including the rejected input. A lone escaped Unicode surrogate produced a 500 rather than 422. Analysis request validation now returns the same generic 422 detail as structural errors, with no rejected URL, raw body or exception detail. Existing 200 verdict and 500/503 error contracts remain intact.
- Invalid URL structures reached model loading before validation; when the model was missing an invalid FTP URL gave 503. Reuse the existing validator before loading the model. The predictor's own validation remains the second check; the feature extractor and estimator are unchanged.
- The 2,048-character URL restriction did not bound the whole JSON request (e.g. a large extra field was accepted). The analysis POST now enforces 32 KiB of received bytes before JSON decoding, returning a generic 413. Test exact and one-byte-over envelope, streamed chunks without Content-Length, 2,048/2,049 ASCII and Unicode characters, proxy root path and CORS. Escaped non-BMP characters use up to 12 bytes each, so the existing character limit remains usable. Gzip request decoding is not supported or added: compressed input under the cap returns existing controlled 400 without model inference. This cap applies to bytes the ASGI app receives, not total transport/proxy memory, aggregate concurrency, decoded upstream input or rate limiting.
- Eight simultaneous first requests loaded the synthetic model eight times. A lock around cached lookup and load now gives one successful load per process, retaining existing cache diagnostics and retry after exceptions. Prediction itself is not serialized. This is not a global lock across worker processes or a denial-of-service guarantee.

## Validation (Windows, 29 December 2026)

- Full backend: **73/73 tests**, including 33 V27 scenarios. Covers 2048/2049 boundaries, invalid input and malformed JSON, privacy/no model load on rejected input, streaming, CORS/preflight, gzip/transport, 8 simultaneous cold requests, unavailable-model and prediction-failure recovery.
- Cross-client tests: **17/17**, actual emitted offline FastAPI responses consumed by the existing React client and an existing extension source checkout. Both 422 and 413 stay errors, not verdicts. No browser/server was required for these contract tests.
- Diff check clean. Other ML/LUC code untouched; full project CI is required on a published exact head before integration. No physical deployment, real-server network/load test or real E0 scoring was performed.

## Bounded latency / working set

One actual run: Python 3.12.2 on Windows, 8 warmups followed by 128 requests in 16 batches of 8. The ASGI entry point and real feature extractor execute; `predict_proba` is a deterministic synthetic fixture. No HTTP listener, HTTP over network or genuine model artifact. 128/128 successes, one synthetic model load.

| Metric | Observed |
|--|--:|
| Total steady-state time | 0.136456 s |
| Throughput | 938.03 req/s |
| p50 | 5.569 ms |
| p95 | 9.027 ms |
| p99 | 11.007 ms |
| Max | 11.152 ms |
| Working set after imports | 106.00 MiB |
| Working set after warmup | 113.36 MiB |
| Process peak working set / end | 113.83 MiB |

Windows process working set measured by GetProcessMemoryInfo, not tracemalloc. Peak is process lifetime, not incremental model cost. Nearest-rank percentiles. This is a local synthetic point measurement, not production throughput SLA, full-server memory, real estimator cost or an assurance of stability under unbounded load.

### Reproduce offline

From `backend` using existing Python environment and local packages:

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
python -B -m pytest -p no:cacheprovider -q tests
python -B -m tests.benchmark_v27_api
```

From repository root, set `PHISHGUARD_PYTHON` to the local Python executable and optional `PHISHGUARD_EXTENSION_DIR` to an authorized extension checkout, then `node --test frontend/tests/v24-cross-client-contract.test.mjs` (Node 22.17.0 used). With extension path omitted only the web contract runs. All test URLs are synthetic or reserved placeholders; do not introduce real URLs or load the real model.
