# V24 RC1: ordinary-loader E0 lab passes

Verified the production **code path**, not a production deployment, at RC
`8ffedb5`. The previous [loader-gate result](v24-rc1-ordinary-e0-loader.md)
documented an incomplete lab run; this run completes the same check in
one bounded local process. The routine tracked package
`0.1.0-experimental` remains distinct and untouched.

1. Verified the trusted archive manifest and aggregate metrics against
   their existing private pins and the estimator against the manifest.
   The bare estimator was a `HistGradientBoostingClassifier`, not an
   API package. A byte-identical disposable copy at the ordinary model
   filename was rejected by the unchanged loader with
   `ValueError: Invalid model package`.
2. Serialized the estimator into the existing API envelope twice,
   independently, retaining the exact archived decision cutoff and
   ordered 20 features. Both serialized lab files were byte-identical.
   The ordinary loader returned matching metadata and bit-exact class
   scores on three inert `.invalid` fixtures, as did evaluation of the
   original estimator. The archive has no deployment model identifier:
   the optional field is omitted and the unchanged API returns
   `unknown`. `calibrated=false` describes the probabilities, not the
   selection of a decision cutoff.
3. The actual unmodified FastAPI endpoint, model service and loader
   read that same envelope from the default filename in a new private
   source-only export. The 61 loopback replies had exact parity with the
   direct frozen E0 output; health left the model cache cold and there
   was exactly one subsequent cache miss. No model-loader monkeypatch,
   remote request or browser was used.

| Bounded sequential request path | Result |
| --- | ---: |
| In-process listener start to HTTP health | 129.117 ms |
| First analysis after empty API model cache | 40.235 ms |
| Warm HTTP, 60 requests, p50 / nearest-rank p95 | 3.811 / 6.056 ms |
| Peak Windows working set / peak committed memory | 186.5 / 153.5 MiB |
| Minimum sampled memory available to Windows | 3310.7 MiB |

Listener-start timing excludes interpreter/OS startup and fixture
preparation; the first analysis is not a cold disk-cache measurement.
The pinned runtime was Python 3.12.14, NumPy 2.5.4, pandas 2.3.3 and
scikit-learn 1.9.1 with single-thread numerical libraries and one worker.
The Windows Job Object limited commit to 288 MiB, required three
preflight samples of at least 3360 MiB and checked a 3072 MiB Windows
reserve during the smoke. These timings are observational, not a
production or concurrency SLA.

## Reproduce privately

Export only `backend/app` and `ml/src` from the exact RC into a fresh OS
temporary directory **outside every Git checkout**. Use an empty
`ml/models` slot. Copy the two opt-in smoke scripts
`run_v24_e0_loader_direct.py` and `run_v24_e0_loopback.py` into that
tree's `backend/tests`; do not export the tracked routine model. With
the pinned local interpreter, offline feature extractor, approved local
archive and known metadata pins, the command is:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $trustedPython -I -B -S $labScript --site-packages $trustedSitePackages `
  --archive $trustedArchive --manifest-sha256 $approvedManifestPin `
  --metrics-sha256 $approvedMetricsPin
```

The runner refuses a Git-root lab and refuses to replace an existing
model. It deletes its disposable files and the test controller then
removes its own source-only export. The private archive was fingerprinted
before and after. Neither packages, weights, dataset rows, private pins
nor cutoff values enter Git. The release gate is closed **for local
ordinary-loader compatibility only**; no production promotion, package
publication or change to the original model took place.
