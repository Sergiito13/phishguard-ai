import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from datetime import date

from legitimate_url_collector.inventory import Reject, count_rows
from legitimate_url_collector.tranco import (
    MAX_ROW_BYTES, RankedDomain, TrancoSource, read_tranco,
)

SOURCE = TrancoSource("TEST1", date(2025, 1, 1), "fixture-authorization", True)


def rows(data):
    return list(read_tranco(io.BytesIO(data), SOURCE))


class TrancoTests(unittest.TestCase):
    def test_required_claims(self):
        for change in (
            {"list_id": ""}, {"list_id": "LATEST"}, {"list_id": "test\n"},
            {"retrieved_on": "2025-01-01"}, {"authorization_ref": " "},
            {"authorized": False}, {"authorized": 1},
        ):
            with self.assertRaises(ValueError):
                replace(SOURCE, **change)
        with self.assertRaises(FrozenInstanceError):
            SOURCE.list_id = "OTHER"
        stream = io.BytesIO(b"1,example.org")
        with self.assertRaises(TypeError):
            next(read_tranco(stream, None))
        self.assertEqual(stream.tell(), 0)

    def test_order_duplicates_and_provenance(self):
        data = b"1000000,A-1.Example.ORG\r\n1,example.org\n1,example.org"
        result = rows(data)
        self.assertEqual([r.line for r in result], [1, 2, 3])
        self.assertTrue(all(r.source is SOURCE for r in result))
        self.assertEqual(SOURCE.source, "Tranco")
        self.assertEqual([r.outcome for r in result], [
            RankedDomain(1000000, "a-1.example.org"),
            RankedDomain(1, "example.org"), RankedDomain(1, "example.org"),
        ])

    def test_strict_fields(self):
        for rank in (b"", b"0", b"01", b"-1", b"+1", b" 1", b"1 ", b"1.0",
                     b"1000001", b"9" * 800, b"rank"):
            self.assertIs(rows(rank + b",example.org")[0].outcome, Reject.RANK)
        for domain in (
            b"", b"example", b".example.org", b"example.org.", b"a..example.org",
            b" example.org", b"example.org ", b"example.org\r", b"example.org\x00",
            b"example.org:443", b"https://example.org", b"a@example.org",
            b"example.org/a", b"example.org?q", b"example.org#x", b'"example.org"',
            b"192.0.2.1", b"[2001:db8::1]", b"0xc0.0x00.0x02.0x01",
            b"-a.example", b"a-.example", b"a_b.example", b"a" * 64 + b".example",
            b"\xff.example", "é.example".encode(), b"XN--9ca.example",
        ):
            self.assertIs(rows(b"1," + domain)[0].outcome, Reject.DOMAIN)
        prefix = (b"a" * 63 + b".") * 3
        for size, valid in ((53, True), (54, False)):
            result = rows(b"1," + prefix + b"a" * size + b".example")
            self.assertEqual(isinstance(result[0].outcome, RankedDomain), valid)

    def test_bounded_and_lazy(self):
        class Guard(io.BytesIO):
            def readline(self, size=-1):
                if not 0 < size <= MAX_ROW_BYTES + 2:
                    raise AssertionError("unbounded read")
                return super().readline(size)

        first = b"1,example.org\r\n"
        stream = Guard(first + b"x" * 100000 + b"\r\n2,example.net\n")
        reader = read_tranco(stream, SOURCE)
        self.assertEqual(next(reader).line, 1)
        self.assertEqual(stream.tell(), len(first))
        self.assertIs(next(reader).outcome, Reject.OVERSIZED)
        self.assertEqual(next(reader).line, 3)
        self.assertEqual(list(reader), [])
        for ending in (b"\r\n", b"\n", b""):
            full = b"x" * MAX_ROW_BYTES
            self.assertIs(rows(full + ending)[0].outcome, Reject.FIELD_COUNT)
            self.assertIs(rows(full + b"x" + ending)[0].outcome, Reject.OVERSIZED)

    def test_counts_and_privacy(self):
        data = b"\r\n \nsecret\n1,secret,extra\nsecret,example.org\n1,secret@example.org\n1,secret.example\n"
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertNoLogs(level="DEBUG"):
            result = rows(data)
            counts = count_rows(iter(result))
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("secret", repr((result, counts)))
        self.assertEqual(counts, dict(parsed=1, rejected=6, blank=2, field_count=2,
                                      rank=1, domain=1))
        self.assertEqual(count_rows(iter(rows(b""))), dict(parsed=0, rejected=0))

    def test_read_failure(self):
        class Broken(io.BytesIO):
            def readline(self, size=-1):
                raise OSError("secret")

        with self.assertRaises(OSError) as caught:
            next(read_tranco(Broken(), SOURCE))
        self.assertNotIn("secret", str(caught.exception))
