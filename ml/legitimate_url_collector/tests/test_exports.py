from unittest.mock import patch
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date

from legitimate_url_collector.inventory import Reject, count_rows
from legitimate_url_collector.local import LINE_BYTES, InputError, LocalSource
from legitimate_url_collector import exports

SOURCE = LocalSource("fixture-004", date(2025, 1, 1), "purpose-3", True, "jsonl")
URL = "https://data.example/é,東京?private#hidden"
ITEM = ('{"url":"' + URL + '","label":"verified"}').encode()


def rows(data, fmt="jsonl", key="url"):
    return list(exports.read_export(io.BytesIO(data), replace(SOURCE, format=fmt), url_field=key))


class ExportTests(unittest.TestCase):
    def test_explicit_field(self):
        for key in ("label", "", " url", None, ["url"]):
            with self.assertRaises(ValueError):
                rows(ITEM, key=key)
        self.assertEqual(rows(ITEM, key="page_url")[0].outcome, Reject.URL)
        self.assertEqual(rows(ITEM.replace(b'"url"', b'"page_url"'), key="page_url")[0].outcome.url, URL)
        with self.assertRaises(TypeError):
            rows(ITEM, "cc-jsonl")

    def test_no_inference(self):
        for data, fmt in ((ITEM, "jsonl"), (b"[" + ITEM + b"]", "json"),
                          (f'url,label\r\n"{URL}",verified'.encode(), "csv")):
            row, = rows(data, fmt)
            self.assertEqual(row.source.format, fmt)
            self.assertEqual(row.outcome.url, URL)
            self.assertEqual(row.line, 2 if fmt == "csv" else 1)
            self.assertFalse(hasattr(row.outcome, "label"))

    def test_csv_header(self):
        for header in (b"", b"url,url", b"label", b"url,", b'url,"bad', b"\xff"):
            with self.assertRaises(InputError):
                rows(header, "csv")

    def test_csv_recovery(self):
        data = (b'url,n\n"broken\nbad"quote,1\nx\n' + b"x" * (LINE_BYTES + 1)
                + b'\nhttps://a.example,"a""b"\n')
        result = rows(data, "csv")
        self.assertEqual([r.outcome for r in result[:-1]],
                         [Reject.FORMAT, Reject.FORMAT, Reject.FIELD_COUNT, Reject.OVERSIZED])
        self.assertEqual(result[-1].line, 6)
        self.assertEqual(result[-1].outcome.url, "https://a.example")

    def test_jsonl_boundaries(self):
        data = (ITEM.ljust(LINE_BYTES) + b'\r\n' + ITEM.ljust(LINE_BYTES + 1)
                + b'\n\xff\n\n{"url":1,"u\\u0072l":2}\n{"url":false}\nnull\n' + ITEM)
        result = rows(data)
        self.assertEqual(count_rows(result)["parsed"], 2)
        self.assertEqual([r.outcome for r in result[1:-1]],
                         [Reject.OVERSIZED, Reject.ENCODING, Reject.BLANK, Reject.DUPLICATE_KEY,
                          Reject.URL, Reject.FORMAT])

    def test_json_atomic(self):
        for data in (b"{}", b"[", b"[1,]", b"\xff", b"[Infinity]", b"[" * 2000,
                     b"[" + ITEM + b',{"nested":{"a":1,"a":2}}]'):
            with self.assertRaises(InputError):
                rows(data, "json")
        self.assertEqual(rows(b"[]", "json"), [])
        self.assertEqual(rows(b"[null,{}]", "json")[1].outcome, Reject.URL)
        with patch.object(exports, "DOCUMENT_BYTES", 8):
            with self.assertRaises(InputError) as error:
                rows(b"[" + ITEM + b"]", "json")
            self.assertEqual(error.exception.reason, Reject.OVERSIZED)
        with patch.object(exports, "RECORDS", 1):
            with self.assertRaises(InputError):
                rows(b"[1,2]", "json")

    def test_silent_failure(self):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            result = rows(ITEM + b'\n{"url":"https://secret@a.example"}')
            with self.assertRaises(InputError) as error:
                rows(b"[" + ITEM, "json")
        self.assertEqual(buf.getvalue(), "")
        for marker in ("secret", "private", "hidden"):
            self.assertNotIn(marker, repr(result) + str(error.exception))

    def test_read_failure(self):
        class Broken(io.BytesIO):
            def readline(self, size):
                raise OSError("private")
        with self.assertRaisesRegex(OSError, "^inventory read failed$"):
            list(exports.read_export(Broken(), SOURCE, url_field="url"))
