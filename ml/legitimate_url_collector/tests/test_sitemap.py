import gzip
from unittest.mock import patch
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date

from legitimate_url_collector.inventory import Reject
from legitimate_url_collector.local import InputError, LocalSource
from legitimate_url_collector import sitemap

SOURCE = LocalSource("fixture-003", date(2025, 1, 1), "purpose-2", True, "xml")
NS = sitemap.NS
URL = "https://maps.example/雪?private=1&amp;x=2#hidden"
ENTRY = f"<url><loc>{URL}</loc><lastmod>2024-02-29</lastmod></url>"


def doc(body=ENTRY):
    return f'<urlset xmlns="{NS}">{body}</urlset>'.encode()


def parse(data, compressed=False):
    return sitemap.read_sitemap(io.BytesIO(data), replace(SOURCE, format="xml.gz") if compressed else SOURCE)


class SitemapTests(unittest.TestCase):
    def fails(self, data, reason=Reject.XML, compressed=False):
        with self.assertRaises(InputError) as caught:
            parse(data, compressed)
        self.assertEqual(caught.exception.reason, reason)
        self.assertNotIn("private", str(caught.exception))

    def test_plain_and_gzip(self):
        data = b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8"?>' + doc("<!--ok-->" + ENTRY * 2)
        for result in (parse(data), parse(gzip.compress(data), True)):
            self.assertEqual(result[1].line, 2)
            self.assertEqual(result[0].outcome.url, URL.replace("&amp;", "&"))
            self.assertEqual(result[0].outcome.lastmod, "2024-02-29")
            self.assertEqual(result[0].source.dataset_id, SOURCE.dataset_id)

    def test_optional_fields(self):
        def with_fields(extra):
            return doc(ENTRY.replace("</url>", extra + "</url>"))

        freq = "<changefreq>weekly</changefreq>"
        priority = "<priority>0.75</priority>"
        for fields in (freq, priority, freq + priority, "<priority>1.0</priority>"):
            self.assertEqual(parse(with_fields(fields)), parse(doc()))
        for fields in (freq * 2, priority * 2, priority + freq, "<changefreq>often</changefreq>",
                       "<priority>1.01</priority>", "<priority>NaN</priority>",
                       "<priority>1e0</priority>", "<priority>-0.1</priority>"):
            self.fails(with_fields(fields))

    def test_namespace(self):
        data = f'<s:urlset xmlns:s="{NS}"><s:url><s:loc>https://a.example</s:loc></s:url></s:urlset>'
        self.assertIsNone(parse(data.encode())[0].outcome.lastmod)
        for bad in (doc().replace(NS.encode(), b"urn:other"), doc().replace(b"xmlns=", b"xmlns:x="),
                    doc().replace(b"<url>", b'<url xmlns:x="urn:other">'),
                    doc().replace(b"<url>", b'<url xmlns="">'), doc("<x:url/>"),
                    doc().replace(b"<url>", b'<url xmlns:xml="urn:other">')):
            self.fails(bad)

    def test_structural_errors_are_atomic(self):
        for body in ("<url/>", "<unknown/>", "<url><loc/><loc/></url>", "bad",
                     ENTRY.replace("02-29", "02-31"), ENTRY.replace("<url>", '<url a="1">'),
                     "<!--a--b-->", "<!--broken", "<?foo x?>", "<url><loc><x/></loc></url>"):
            self.fails(doc(ENTRY + body))
        self.fails(doc()[:-1])
        self.fails(doc() + b"\xff", Reject.ENCODING)
        self.fails(b'<?xml version="1.0" encoding="latin1"?>' + doc())
        self.fails(doc().decode().encode("utf-16"), Reject.ENCODING)

    def test_no_resolution(self):
        for decl in (b'<!DOCTYPE urlset SYSTEM "https://blocked.example">',
                     b'<!DOCTYPE urlset [<!ENTITY x "private">]>', b"<!DOCTYPE urlset>"):
            self.fails(decl + doc())
        self.fails(doc(ENTRY.replace(URL, "&unknown;")))
        self.fails(f'<sitemapindex xmlns="{NS}"/>'.encode(), Reject.INDEX)

    def test_limits(self):
        blob = gzip.compress(doc())
        with patch.object(sitemap, "COMPRESSED_BYTES", len(blob) - 1):
            self.fails(blob, Reject.OVERSIZED, True)
        with patch.object(sitemap, "DOCUMENT_BYTES", len(doc())):
            self.assertEqual(len(parse(blob, True)), 1)
            self.fails(gzip.compress(doc(" " * 100000 + ENTRY)), Reject.OVERSIZED, True)
            self.fails(doc(ENTRY * 2), Reject.OVERSIZED)
        with patch.object(sitemap, "RECORDS", 1):
            self.fails(doc(ENTRY * 2), Reject.RECORD_LIMIT)

    def test_gzip_integrity(self):
        blob = gzip.compress(doc())
        for data in (blob[:-1], blob + blob, blob + b"x", b"private", blob[:-8] + bytes(8)):
            self.fails(data, Reject.GZIP, True)

    def test_silent(self):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            result = parse(doc(ENTRY + ENTRY.replace(URL, "https://secret@maps.example")))
            self.fails(doc("<!--private--->"))
        self.assertEqual(result[1].outcome, Reject.URL)
        self.assertEqual(buf.getvalue(), "")
        for marker in ("secret", "private", "hidden"):
            self.assertNotIn(marker, repr(result))


    def test_short_reads_and_late_failure(self):
        class Short(io.BytesIO):
            def read(self, size):
                if not 0 < size <= 65536:
                    raise AssertionError("unbounded read")
                return super().read(min(7, size))

        class Failing(Short):
            def read(self, size):
                block = super().read(size)
                if not block:
                    raise OSError("private")
                return block

        stream = Short(doc())
        self.assertEqual(len(sitemap.read_sitemap(stream, SOURCE)), 1)
        self.assertFalse(stream.closed)
        with self.assertRaisesRegex(OSError, "^inventory read failed$"):
            sitemap.read_sitemap(Failing(doc()), SOURCE)
