import json
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from datetime import date

from legitimate_url_collector.inventory import Reject, count_rows
from legitimate_url_collector.local import LINE_BYTES, LocalSource
from legitimate_url_collector.common_crawl import read_common_crawl

SOURCE = LocalSource("fixture-002", date(2025, 1, 1), "purpose-1", True, "cc-jsonl")
URL = "https://archive.example/東京/café?q=private#hidden"
STAMP = "20240229235959"


def record(**changes):
    obj = dict(url=URL, timestamp=STAMP, status="200")
    obj.update(changes)
    return json.dumps(obj, ensure_ascii=False).encode() + b"\n"


def rows(data, source=SOURCE):
    return list(read_common_crawl(io.BytesIO(data), source))


class CrawlTests(unittest.TestCase):
    def test_claims(self):
        for kwargs in (dict(authorized=1), dict(authorized=False), dict(dataset_id=""),
                       dict(retrieved_on="today"), dict(authorization_ref="a/b"), dict(format="")):
            with self.assertRaises(ValueError):
                replace(SOURCE, **kwargs)
        with self.assertRaises(FrozenInstanceError):
            SOURCE.authorized = False
        with self.assertRaises(TypeError):
            rows(record(), replace(SOURCE, format="jsonl"))

    def test_history(self):
        first, second = rows(record(verified=True) + record(status=302, redirect="https://other.example"))
        self.assertIs(first.source, SOURCE)
        self.assertEqual((first.line, second.line), (1, 2))
        self.assertEqual(first.outcome.url, URL)
        self.assertEqual(first.outcome.status, 200)
        self.assertFalse(first.outcome.verified)
        self.assertFalse(second.outcome.verified)
        self.assertEqual(second.outcome.url, URL)

    def test_cdxj(self):
        prefix = b"example,archive)/ 20240229235959 "
        data = prefix + b'{"url":"https://archive.example","status":200}\n'
        result = rows(data + prefix + record(timestamp="20240229235958") + record(),
                      replace(SOURCE, format="cdxj"))
        self.assertEqual(result[0].outcome.timestamp, STAMP)
        self.assertEqual(result[1].outcome, Reject.TIMESTAMP)
        self.assertEqual(result[2].outcome, Reject.FORMAT)

    def test_invalid_fields(self):
        for key, reason, values in [
            ("status", Reject.STATUS, [True, 200.0, None, " 200", "２００", 99, 600]),
            ("timestamp", Reject.TIMESTAMP, [int(STAMP), "20230229235959", "20240101246060", None]),
            ("url", Reject.URL, [[], None, "ftp://a.example", "https://a.example:65536",
                                  "https://a.example/a b", "https://a.example/%zz",
                                  "https://a.example/雪\n", "http://[bad", "https://a.example/\\x"]),
        ]:
            for value in values:
                with self.subTest(key=key, value=value):
                    self.assertEqual(rows(record(**{key: value}))[0].outcome, reason)

    def test_recovery(self):
        data = (b"x" * (3 * LINE_BYTES) + b'\n\n\xff\n{"x":{"a":1,"a":2}}\n'
                b'{"x":NaN}\n[]\n{' + b"\n" + record())
        result = rows(data)
        self.assertEqual([r.outcome for r in result[:-1]], [
            Reject.OVERSIZED, Reject.BLANK, Reject.ENCODING, Reject.DUPLICATE_KEY,
            Reject.FORMAT, Reject.FORMAT, Reject.FORMAT])
        self.assertEqual(count_rows(result)["parsed"], 1)
        self.assertEqual(result[-1].line, 8)

    def test_silent(self):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            result = rows(record() + record(url="https://secret@a.example") + b"secret")
        self.assertEqual(result[1].outcome, Reject.URL)
        self.assertEqual(buf.getvalue(), "")
        for marker in ("secret", "private", "hidden", "archive.example", "purpose-1"):
            self.assertNotIn(marker, repr(result))


    def test_bounded_reads_through_drain(self):
        class Limited(io.BytesIO):
            def readline(self, size):
                if not 0 < size <= LINE_BYTES + 2:
                    raise AssertionError("unbounded read")
                return super().readline(size)

        stream = Limited(b"x" * (5 * LINE_BYTES) + b"\n" + record().rstrip())
        bad, good = read_common_crawl(stream, SOURCE)
        self.assertEqual(bad.outcome, Reject.OVERSIZED)
        self.assertEqual(good.line, 2)
        self.assertFalse(stream.closed)
