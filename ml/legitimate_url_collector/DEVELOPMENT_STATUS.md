# Development status

Version 0.7.0 records the LUC-011 offline checkpoint; it is not a stable release. The offline CLI initializes a private store, imports one declared local inventory at a time and reports or exports provisional totals. See README.md for commands and ARCHITECTURE.md for trust limits.

Local verification uses synthetic fixtures and bundled Python 3.12.14 on Windows. Run from ml with these commands.

```sh
python -B -E -S -m unittest discover -s legitimate_url_collector/tests -v
python -B -E -S -m legitimate_url_collector.benchmark
```

The benchmark verifies 15,000 rows without a timing threshold. The [Ubuntu and Windows workflow](docs/proposed-luc.yml) is an inert proposal only. Cross-platform CI has neither been activated nor run.

The [LUC-011 offline checkpoint](docs/pilot-validation.md) found 2 existing examples ready for human review through an external trusted wrapper. The CLI remains provisional. Representative acquisition and independent rollout review remain open. TRAIN and production are unchanged.
