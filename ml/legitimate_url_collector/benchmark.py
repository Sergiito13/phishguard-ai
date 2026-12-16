"""Run from ml with python -m legitimate_url_collector.benchmark."""
import json
import tempfile
from pathlib import Path
from time import perf_counter

from .operations import ingest, report
from .persistence import transaction


def main():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        store = root / "store"
        store.mkdir(mode=0o700)
        with transaction(store, initialize=True):
            pass
        config = root / "config"
        config.write_text(json.dumps(dict(
            dataset_id="Synthetic", authorized=True, authorization_ref="benchmark",
            retrieved_on="2025-01-01", format="jsonl", url_field="url",
        )), encoding="utf-8")
        source = root / "rows"
        with source.open("wb") as stream:
            for i in range(5000):
                line = json.dumps({"url": f"https://sample.example/{i}"}).encode() + b"\n"
                stream.write(line + line + b"invalid\n")
        start = perf_counter()
        ingest(store, config, source)
        elapsed = perf_counter() - start
        counts = report(store)["provisional"]
        if counts != dict(rows=15000, parsed=10000, rejected=5000, pending=5000,
                          unsupported=0, duplicates=5000):
            raise RuntimeError("unexpected synthetic counts")
        print(f"15000 synthetic rows in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
