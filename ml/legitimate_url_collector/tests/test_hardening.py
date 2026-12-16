import gzip
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from legitimate_url_collector import operations
from legitimate_url_collector.local import read
from legitimate_url_collector.persistence import Ledger, checked
if __package__:
    from .test_operations import Workspace
else:
    from test_operations import Workspace


class Hardening(Workspace, unittest.TestCase):
    def test_budget_includes_bad_rows(self):
        for limit in ("MAX_BYTES", "MAX_ROWS", "MAX_UNIQUE"):
            with patch.object(operations, limit, 2):
                self.source.write_bytes(b"\n\n\n")
                self.run_cli("import", 1)
        with patch.object(operations, "MAX_BYTES", 2):
            stream = operations.Bounded(io.BytesIO(b"abc"), bytes(32))
            stream.read(2)
            with self.assertRaises(OverflowError):
                stream.readline(10)
        with patch.object(operations, "MAX_UNIQUE", 1):
            self.source.write_bytes(b'{"url":"https://a.example"}\n{"url":"https://b.example"}')
            self.run_cli("import", 1)
        self.assertEqual(self.totals()["snapshots"], 0)

    def test_gzip_expansion_aborts(self):
        self.claims.pop("url_field")
        self.claims["format"] = "xml.gz"
        self.source.write_bytes(gzip.compress(b" " * (4 * 1024 * 1024 + 1)))
        self.run_cli("import", 1)
        self.assertEqual(self.totals()["snapshots"], 0)

    def test_private_provider_error_and_interrupt_after_insert(self):
        private = "https://private.example/path?account=synthetic"
        error = OSError(5, private, str(self.source))
        error.add_note(private)
        with self.assertRaises(OSError) as caught:
            read(Broken(error), 1)
        self.assertIsNone(caught.exception.__context__)
        self.assertIsNone(caught.exception.__cause__)
        self.assertNotIn(private, repr(caught.exception))
        self.source.write_bytes(b'{"url":"https://private.example/path"}')
        with patch.object(operations, "normalize", side_effect=error), self.assertNoLogs():
            output = self.run_cli("import", 1)
        self.assertNotIn("private.example", output)
        self.assertNotIn(str(self.source), output)
        save = Ledger.save

        def interrupted(*args):
            save(*args)
            raise KeyboardInterrupt(private)

        with patch.object(Ledger, "save", interrupted):
            self.assertNotIn(private, self.run_cli("import", 130))
        self.assertEqual(self.totals()["snapshots"], 0)
        self.assertIn("Imported", self.run_cli("import"))

    def test_process_loss(self):
        self.source.write_bytes(b"bad")
        self.run_cli("import")
        before = self.totals()
        child = """
import os, sys
from legitimate_url_collector.persistence import transaction
with transaction(sys.argv[1]) as ledger:
    ledger.db.execute("PRAGMA cache_size=2")
    for n in range(100):
        ledger.save(str(n).encode(), {"counts": {}, "payload": "x"*4096})
    os._exit(17)
"""
        result = subprocess.run([sys.executable, "-B", "-E", "-S", "-c", child, str(self.store)],
                                cwd=Path(__file__).resolve().parents[2], timeout=20)
        self.assertEqual(result.returncode, 17)
        self.assertEqual(self.totals(), before)
        self.assertIn("Already imported", self.run_cli("import"))

    def test_midstream_failure_and_retry(self):
        self.source.write_bytes(b'{"url":"https://sample.example/"}\n' * 3)
        original = operations.records

        def failing(*args):
            yield next(iter(original(*args)))
            raise RuntimeError("sensitive provider detail")

        with patch.object(operations, "records", failing):
            self.assertNotIn("sensitive", self.run_cli("import", 1))
        self.assertEqual(self.totals()["snapshots"], 0)
        self.assertIn("duplicates=2", self.run_cli("import"))

    def test_paths_and_key(self):
        self.source.write_bytes(b"bad")
        for path in ("relative", self.store / ".." / self.source.name, self.store):
            with self.assertRaises(ValueError):
                checked(path)
        key = self.store / "local.key"
        key.write_bytes(bytes(32))
        self.run_cli("report", 1)
        link = self.source.parent / "link"
        try:
            link.symlink_to(self.source)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaises(ValueError):
            checked(link)


class Broken:
    def __init__(self, error):
        self.error = error

    def read(self, size):
        raise self.error
