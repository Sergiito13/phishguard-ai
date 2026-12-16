import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from legitimate_url_collector.cli import main


class Workspace:
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.store = root / "store"
        self.store.mkdir(mode=0o700)
        self.config = root / "declaration"
        self.source = root / "inventory"
        self.claims = dict(dataset_id="Synthetic1", retrieved_on="2025-01-01",
                           authorization_ref="fixture-only", authorized=True, format="jsonl",
                           url_field="url")
        self.run_cli("init")

    def run_cli(self, command, status=0):
        args = [command, "--store", str(self.store)]
        if command == "import":
            self.config.write_text(json.dumps(self.claims), encoding="utf-8")
            args += ["--config", str(self.config), "--input", str(self.source)]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(args), status)
        self.assertEqual((out if status else err).getvalue(), "")
        return (err if status else out).getvalue()

    def totals(self):
        return json.loads(self.run_cli("export"))


class Operations(Workspace, unittest.TestCase):
    def test_binding_privacy_and_counts(self):
        self.source.write_bytes(b'{"url":"https://Sensitive.example/hidden"}\n'
                                b'{"url":"https://sensitive.example/hidden"}\n'
                                b'{"url":"https://sensitive.example/?private"}\ninvalid')
        self.assertIn("Imported", self.run_cli("import"))
        self.assertIn("Already imported", self.run_cli("import"))
        result = self.totals()
        self.assertEqual(result, {"snapshots": 1, "provisional": dict(
            rows=4, parsed=3, unsupported=1, rejected=1, duplicates=1, pending=1)})
        self.assertIn("pending=1", self.run_cli("report"))
        db = (self.store / "luc.sqlite").read_bytes()
        for value in (b"sensitive", b"hidden", b"fixture-only", b"synthetic1",
                      (self.store / "local.key").read_bytes()):
            self.assertNotIn(value, db.lower())
        for field, value in (("authorized", False), ("authorization_ref", "other"),
                             ("retrieved_on", "2024-01-01"), ("url_field", "URL"),
                             ("format", "unknown"), ("eligible", True)):
            old = self.claims.copy()
            self.claims[field] = value
            self.run_cli("import", 1)
            self.claims = old
        self.source.write_bytes(self.source.read_bytes() + b" ")
        self.run_cli("import", 1)
        self.assertEqual(self.totals(), result)

    def test_dispatch(self):
        xml = (b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
               b'<url><loc>https://a.example/</loc></url></urlset>')
        capture = b'{"url":"https://a.example/","timestamp":"20250101000000","status":200}'
        for index, (fmt, data) in enumerate((
            ("csv", b"url\nhttps://a.example/"), ("json", b"[" + capture + b"]"),
            ("jsonl", capture), ("tranco", b"23,a.example"), ("xml", xml),
            ("xml.gz", gzip.compress(xml)), ("cc-jsonl", capture),
            ("cdxj", b"key 20250101000000 " + capture),
        )):
            self.claims.update(format=fmt, dataset_id=f"Set{index}")
            if index >= 3:
                self.claims.pop("url_field", None)
            self.source.write_bytes(data)
            self.assertIn("pending=1", self.run_cli("import"), fmt)
        totals = self.totals()["provisional"]
        self.assertEqual(totals["pending"], 8)
        self.assertEqual(totals["rank_min"], 23)
