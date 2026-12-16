# PhishGuard Legitimate URL Collector

LUC-000 provides help and version information for a future offline collector of previously authorized legitimate URL inventories. It reads no inventories and makes no network requests. A URL's presence in a source establishes neither legitimacy nor permission to reuse it.

Use Python 3.11 or newer. From `ml`, run

```sh
python -m legitimate_url_collector --help
python -m legitimate_url_collector --version
python -B -m unittest discover -s legitimate_url_collector/tests -v
```

With no arguments the CLI prints help. Invalid arguments exit with code 2.

For an optional offline installation from `ml/legitimate_url_collector` in an environment already equipped with pip, setuptools >=64 and wheel, run

```sh
python -m pip install --no-index --no-deps --no-build-isolation .
legitimate-url-collector --version
```

The runtime uses only the standard library. See [the roadmap](ROADMAP.md) for planned capabilities and [architecture](ARCHITECTURE.md) for data boundaries.
