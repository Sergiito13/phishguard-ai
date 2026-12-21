# V24 release-candidate E0 loopback smoke

Validated the FastAPI source at develop `e9f1acc` on Windows with Python
3.12.14, NumPy 2.5.4, pandas 2.3.3 and scikit-learn 1.9.1, matching the
archived E0 manifest. Only the pinned archive manifest, aggregate metrics
for the recorded cutoff, and authorized estimator were consulted. Their
fingerprints matched before and after. No corpus, protected evaluation,
training, publication, deployment or new model artifact was involved.

The in-memory test adapter supplies the frozen E0 estimator, its archived
feature order and unchanged recorded decision cutoff. The model tag
`E0-frozen-development` is test-only; the cutoff selected on calibration
data is not probability calibration. The API's ordinary packaged baseline
is a different file and was not substituted. This smoke exercises the
real ASGI route, validation, extraction and estimator over TCP loopback,
but does not certify ordinary deployment-loader packaging of E0.

| Local sequential HTTP | Requests | p50 | p95 |
| --- | ---: | ---: | ---: |
| Application model cache cleared per call | 5 | 46.972 ms | 748.085 ms |
| Warm cached estimator | 120 | 6.632 ms | 8.241 ms |

Cold includes startup costs on first inference and repeated cache-cleared
loads, not a fresh process or a cold Windows file cache for every call.
With five observations, its nearest-rank p95 is the maximum. All payloads
were inert `.invalid` examples; no destinations were visited. Health was
checked first over the same loopback listener. Mock load failures produced
503, 422 and 500 with no verdict or synthetic exception detail. The hard
Windows Job Object commit cap was 384 MiB and active-process cap was one.
Observed peak working set: 187.6 MiB; peak committed: 154.3 MiB. Windows
available-memory sample minimum: 3096.2 MiB. The harness requires three
startup samples with at least 3456 MiB available and checks the 3072 MiB
reserve between requests. These bounds are for this local smoke, not a
hosting or throughput guarantee.

## Reproduce, opt-in and local only

Use this checkout's script, the existing pinned Windows interpreter,
historical dependency environment and reviewed archive bindings. Pass only
the pre-approved manifest and metrics pins from the existing trusted
local experimental configuration, never the output of hashing an
unverified replacement archive. Keep these arguments and archives private.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $trustedPython -I -B -S backend/tests/run_v24_e0_loopback.py `
  --archive $trustedArchive --site-packages $trustedSitePackages `
  --manifest-sha256 $approvedManifestPin --metrics-sha256 $approvedMetricsPin
```

This runner is deliberately not part of CI: it needs private, trusted
local artifacts. It does not write or export them.
