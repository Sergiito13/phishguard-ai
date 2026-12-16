# PhishGuard Legitimate URL Collector

Version 0.1.1 adds a Python reader for explicitly authorized local Tranco snapshots. The CLI still provides help and version information only. The reader makes no network requests.

## Domain inventory

Pass an open local binary stream and immutable source claims. This synthetic example uses reserved domains.

```python
from datetime import date
from io import BytesIO

from legitimate_url_collector.inventory import count_rows
from legitimate_url_collector.tranco import TrancoSource, read_tranco

source = TrancoSource(
    list_id="TEST1", retrieved_on=date(2025, 1, 1),
    authorization_ref="fixture-authorization", authorized=True,
)
with BytesIO(b"1,Example.org\r\n2,example.net\n") as stream:
    counts = count_rows(read_tranco(stream, source))
    assert counts["parsed"] == 2
```

Supply a stable snapshot ID (1–64 ASCII letters or digits), a retrieval date and an opaque evidence reference for the intended use (1–128 ASCII characters, starting with a letter or digit, also allowing dot, underscore, colon and hyphen). Keep paths and sensitive material out of these identifiers. The caller must establish authorization before reading. LUC records the declaration without verifying rights, legitimacy or admission.

Iterate directly for each row's source, one-based line and outcome (RankedDomain or Reject). The caller owns the stream. count_rows consumes the iterator once and returns parsed and rejected totals plus counts by rejection code. Missing codes count as zero.

Use headerless, unquoted rank,domain records with LF or CRLF and an optional final newline. See [decisions](DECISIONS.md) for limits and normalization.

## Verification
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
