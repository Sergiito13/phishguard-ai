# Development status

Version 0.6.0 covers LUC-000 through LUC-010. The offline CLI initializes a private store, imports one declared local inventory at a time and reports or exports provisional totals. See README.md for commands and ARCHITECTURE.md for trust limits.

Local verification uses synthetic fixtures and bundled Python 3.12.14 on Windows. Run from ml with these commands.

```sh
python -B -E -S -m unittest discover -s legitimate_url_collector/tests -v
python -B -E -S -m legitimate_url_collector.benchmark
```

The benchmark verifies 15,000 rows without a timing threshold. The proposed [Ubuntu and Windows workflow](docs/proposed-luc.yml) targets develop and main pushes and pull requests touching this package. It awaits root review and installation. GitHub Actions has not run.

LUC-011 remains pending. No real data pilot, calibrated grouping provider, trusted cross-checker, raw export, training or release integration has been validated or enabled.
