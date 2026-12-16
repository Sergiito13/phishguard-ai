import sqlite3
import tempfile
import unittest
from pathlib import Path

from legitimate_url_collector.persistence import transaction


class LedgerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        with transaction(self.root, initialize=True):
            pass

    def test_interrupt_retry_conflict_and_lock(self):
        data = {"counts": {"pending": 2}}
        with self.assertRaises(KeyboardInterrupt), transaction(self.root) as db:
            db.save(b"id", data)
            raise KeyboardInterrupt
        with transaction(self.root) as db:
            self.assertEqual(list(db.reports()), [])
            self.assertTrue(db.save(b"id", data))
            with self.assertRaises(sqlite3.OperationalError), transaction(self.root):
                pass
        with transaction(self.root) as db:
            self.assertFalse(db.save(b"id", data))
            with self.assertRaises(ValueError):
                db.save(b"id", {})
            db.db.execute("UPDATE imports SET manifest=x'00'")
        with self.assertRaises(ValueError), transaction(self.root) as db:
            list(db.reports())

    def test_foreign_db_untouched(self):
        path = self.root / "luc.sqlite"
        path.unlink()
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE unrelated(a)")
        db.close()
        before = path.read_bytes()
        with self.assertRaises(ValueError), transaction(self.root):
            pass
        self.assertEqual(path.read_bytes(), before)
