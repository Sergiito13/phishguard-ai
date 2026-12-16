# Development status

See the [LUC-012 release gates](docs/release-readiness.md) for validated runs, installation evidence and open reviews.

Version 0.8.1 hardens offline diversity reporting ahead of release review; it is not a stable release. The offline CLI initializes a private store, imports one declared local inventory at a time and reports or exports provisional totals. See README.md for commands and ARCHITECTURE.md for trust limits.

Local verification uses synthetic fixtures and bundled Python 3.12.14 on Windows. Run from ml with these commands.

```sh
python -B -E -S -m unittest discover -s legitimate_url_collector/tests -v
python -B -E -S -m legitimate_url_collector.benchmark
```

The benchmark verifies 15,000 rows without a timing threshold. The [LUC-only GitHub Actions workflow](../../.github/workflows/luc-ci.yml) passed all four Linux/Windows and Python 3.11/3.12 jobs on the 0.7.0 and 0.8.0 checkpoints. See the [draft PR](https://github.com/Sergiito13/phishguard-ai/pull/12) for the current head status.

The [LUC-011 offline checkpoint](docs/pilot-validation.md) found 2 existing examples ready for human review through an external trusted wrapper. The CLI remains provisional. Representative acquisition and independent rollout review remain open. TRAIN and production are unchanged.
