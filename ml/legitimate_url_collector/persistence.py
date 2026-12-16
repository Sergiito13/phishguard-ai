"""Private, local aggregate ledger. The directory is a trusted boundary."""
import hmac
import json
import os
import secrets
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path

APP = 0x4C554331
VERSION = 1
CHECKOUT = Path(__file__).resolve().parents[2]
SCHEMA = (
    "CREATE TABLE owner (id INTEGER PRIMARY KEY CHECK(id=1), proof BLOB NOT NULL)",
    "CREATE TABLE imports (source BLOB PRIMARY KEY NOT NULL, owner INTEGER NOT NULL "
    "REFERENCES owner(id), manifest BLOB NOT NULL, seal BLOB NOT NULL)",
)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def tag(key, purpose, value):
    return hmac.digest(key, purpose + b"\0" + value, "sha256")


def _reserved(name):
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(name)
    return Path(name).is_reserved()


def checked(path, *, directory=False, private=False):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts or str(path).startswith(("//", "\\")):
        raise ValueError
    if os.name == "nt":
        if any(":" in p or p.endswith((" ", ".")) or _reserved(p)
               for p in path.parts[1:]):
            raise ValueError
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
            raise ValueError
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError
    if private and os.name != "nt" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError
    return path.resolve(strict=True)


def storage(path):
    root = checked(path, directory=True, private=True)
    if root.is_relative_to(CHECKOUT) or any((p / ".git").exists() for p in (root, *root.parents)):
        raise ValueError
    return root


def _create(path, data):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY |
                           getattr(os, "O_BINARY", 0), 0o600), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class Ledger:
    def __init__(self, db, key):
        self.db = db
        self._key = key

    def identity(self, purpose, data):
        return tag(self._key, purpose, data)

    def save(self, source, manifest):
        body = encode(manifest)
        seal = self.identity(b"manifest", source + body)
        old = self.db.execute("SELECT manifest,seal FROM imports WHERE source=?", (source,)).fetchone()
        if old is None:
            self.db.execute("INSERT INTO imports VALUES (?,1,?,?)", (source, body, seal))
        elif old != (body, seal):
            raise ValueError("conflicting snapshot")
        return old is None

    def reports(self):
        for source, body, seal in self.db.execute("SELECT source,manifest,seal FROM imports"):
            if not hmac.compare_digest(self.identity(b"manifest", source + body), seal):
                raise ValueError
            yield json.loads(body)["counts"]


@contextmanager
def transaction(path, *, initialize=False):
    root = storage(path)
    secret, file = root / "local.key", root / "luc.sqlite"
    if initialize:
        if any(root.iterdir()):
            raise ValueError
        _create(secret, secrets.token_bytes(32))
        _create(file, b"")
    for item in root.iterdir():
        if item.name not in ("local.key", "luc.sqlite", "luc.sqlite-journal"):
            raise ValueError
        checked(item, private=True)
    with checked(secret, private=True).open("rb") as stream:
        key = stream.read(33)
    if len(key) != 32:
        raise ValueError
    with checked(file, private=True).open("rb") as stream:
        header = stream.read(100)
    if not initialize and (header[:16] != b"SQLite format 3\0" or header[18:20] != b"\1\1"
                           or header[68:72] != APP.to_bytes(4, "big")):
        raise ValueError
    proof = tag(key, b"owner", b"v1")
    with closing(sqlite3.connect(file, timeout=1, isolation_level=None)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        try:
            if initialize:
                db.execute(f"PRAGMA application_id={APP}")
                db.execute(f"PRAGMA user_version={VERSION}")
                for statement in SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO owner VALUES (1,?)", (proof,))
            schema = tuple(row[0] for row in db.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY rowid"))
            if (schema != SCHEMA or db.execute("PRAGMA user_version").fetchone() != (VERSION,)
                    or db.execute("SELECT * FROM owner").fetchall() != [(1, proof)]
                    or db.execute("PRAGMA foreign_key_check").fetchone()):
                raise ValueError
            yield Ledger(db, key)
            db.commit()
        except BaseException:
            db.rollback()
            raise
