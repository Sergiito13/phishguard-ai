"""Synthetic offline tests for V18.1; no access to real user datasets or TEST."""
from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("expand_v18_review_queue", SRC / "expand_v18_review_queue.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
v18 = m.v18


def norm(url):
    if not isinstance(url, str) or not url.startswith("https://"):
        return None
    if "/" not in url[len("https://"):]:
        return (url, False, False)
    return (url, True, False)


def group(url):
    return "domain:" + url.split("/")[2]


def row(host, n=1, **change):
    item = {"url": f"https://{host}/docs/{n}", "group_key": f"domain:{host}",
            "source_id": m.SOURCE_ID, "claimed_label": None, "label_status": "unverified",
            "has_path": 1, "license": "Source license reviewed and declared"}
    item.update(change)
    return item


def candidate(host, n=0):
    url = f"https://{host}/doc/{n}"
    return {"candidate_id": v18.digest(url), "url": url, "group_key": f"domain:{host}",
            "candidate_source": "old", "source_reference": "https://example.org",
            "source_license": "Reviewed source license", "source_claim": "",
            "source_label_status": "unverified"}


def blank_review(r):
    return {"candidate_id": r["candidate_id"],
            **{name: "" for name in v18.REVIEW_FIELDS if name != "candidate_id"}}


@pytest.fixture(autouse=True)
def stub_reserved(monkeypatch):
    fake = types.ModuleType("experiment_v13_external_enrichment")
    fake.RESERVED_GROUPS = {"domain:angular.dev", "domain:reserved.example"}
    monkeypatch.setitem(sys.modules, "experiment_v13_external_enrichment", fake)


@pytest.fixture
def base_files(tmp_path, monkeypatch):
    base = tmp_path / "v18"
    base.mkdir()
    queue = [candidate("old.example", 0), candidate("old.example", 1)]
    reviews = [blank_review(x) for x in queue]
    meta = {"kind": "v18_human_review_queue_not_verified_truth", "schema_version": 1,
            "queue_fingerprint": v18.queue_fingerprint(queue)}
    for path, content, fieldnames in [(base / "review_queue.csv", queue, v18.QUEUE_FIELDS),
                                      (base / "reviews.csv", reviews, v18.REVIEW_FIELDS)]:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer=csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(content)
    (base / "queue_manifest.json").write_text(json.dumps(meta))
    monkeypatch.setattr(v18, "V18", base)
    monkeypatch.setattr(v18, "QUEUE", base / "review_queue.csv")
    monkeypatch.setattr(v18, "REVIEWS", base / "reviews.csv")
    monkeypatch.setattr(v18, "MANIFEST", base / "queue_manifest.json")
    monkeypatch.setattr(m, "NEW_QUEUE", base / "review_queue_v18_1.csv")
    monkeypatch.setattr(m, "NEW_REVIEWS", base / "reviews_v18_1.csv")
    monkeypatch.setattr(m, "NEW_MANIFEST", base / "queue_manifest_v18_1.json")
    monkeypatch.setattr(m, "NEW_EXPORT", base / "human_reviewed_training_v18_1.csv.gz")
    return base, queue, reviews, meta


def addendum_meta(queue, base):
    return {"kind": "phishguard_v18_1_unlabeled_commoncrawl_addendum", "schema_version": 1,
            "base_queue_fingerprint": v18.queue_fingerprint(base),
            "queue_fingerprint": v18.queue_fingerprint(queue)}


def create_db(path, rows):
    db=sqlite3.connect(path)
    db.execute("""CREATE TABLE candidates (
        url_hash TEXT PRIMARY KEY, url TEXT, group_key TEXT, first_source_id TEXT,
        claimed_label INTEGER, label_status TEXT, has_path INTEGER, has_query INTEGER,
        observed_at TEXT, license TEXT)""")
    for idx, r in enumerate(rows):
        db.execute("INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (f"hash{idx:03d}", r["url"], r["group_key"], r["source_id"],
                    r["claimed_label"], r["label_status"], r["has_path"], 0,
                    "2026-11-25", r["license"]))
    db.commit(); db.close()


def test_select_addendum_only_fresh_groups():
    old = [candidate("old.example")]
    rows = [row("old.example"), row("blocked.example"), row("reserved.example"),
            row("fresh1.example"), row("fresh2.example")]
    result, totals = m.select_addendum(rows, {"domain:blocked.example"}, old, norm, group)
    assert len(result)==2
    assert {r["group_key"] for r in result} == {"domain:fresh1.example", "domain:fresh2.example"}
    assert totals["protected_or_existing_group"] == 3
    assert all(r["source_claim"] == "" and r["source_label_status"] == "unverified" for r in result)


def test_one_url_per_new_group_deterministic():
    old = [candidate("old.example")]
    rows = [row("first.example", 1), row("first.example", 2), row("second.example", 1)]
    a, _ = m.select_addendum(rows, {"domain:blocked"}, old, norm, group)
    b, _ = m.select_addendum(list(reversed(rows)), {"domain:blocked"}, old, norm, group)
    assert a == b
    assert len(a) == 2
    assert len({r["group_key"] for r in a}) == 2


def test_source_claim_or_bad_provenance_rejected():
    old = [candidate("old.example")]
    for changed in [{"claimed_label": 0}, {"label_status": "source_claimed_verified"},
                    {"source_id": "phish_src"}]:
        with pytest.raises(ValueError, match="unlabeled"):
            m.select_addendum([row("fresh.example", **changed)], {"domain:block"}, old, norm, group)


def test_no_license_refused():
    with pytest.raises(ValueError, match="usage-rights"):
        m.select_addendum([row("fresh.example", license="")], {"domain:block"},
                          [candidate("old.example")], norm, group)


def test_bad_group_and_pathless_excluded():
    rows = [row("fresh.example", group_key="domain:fake.example"),
            row("nopath.example", url="https://nopath.example", has_path=0)]
    result, counts = m.select_addendum(rows, {"domain:blocked"}, [candidate("old.example")], norm, group)
    assert result == []
    assert counts["invalid_group"] == 1
    assert counts["invalid_or_pathless"] == 1


def test_capacity_enforced():
    with pytest.raises(ValueError, match="capacity"):
        m.select_addendum([row("fresh.example")], {"domain:blocked"}, [candidate("old.example")], norm, group,
                          max_new=v18.MAX_TOTAL)


def test_read_only_sqlite_and_manifest(tmp_path):
    db=tmp_path / "test.sqlite"
    create_db(db, [row("fresh.example")])
    before = db.read_bytes()
    manifest=tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"kind": "phishguard_large_scale_v10a_candidate_staging",
                                    "status": "unverified_candidate_staging_only"}))
    assert m.read_v10_rows(db, manifest)[0]["url"] == "https://fresh.example/docs/1"
    assert db.read_bytes() == before


def test_read_sqlite_wrong_source_fails(tmp_path):
    db=tmp_path / "test.sqlite"
    create_db(db, [row("fresh.example", source_id="unknown")])
    manifest=tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"kind": "phishguard_large_scale_v10a_candidate_staging",
                                    "status": "unverified_candidate_staging_only"}))
    with pytest.raises(ValueError, match="source IDs"):
        m.read_v10_rows(db, manifest)


def test_read_sqlite_schema_wrong_fails(tmp_path):
    db=tmp_path / "test.sqlite"
    conn=sqlite3.connect(db); conn.execute("CREATE TABLE candidates(url TEXT)"); conn.close()
    with pytest.raises(ValueError, match="missing expected columns"):
        m.connect_readonly(db)


def test_read_sqlite_missing_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        m.connect_readonly(tmp_path / "notfound.sqlite")


def test_preserve_old_review_files_when_addendum_created(base_files):
    root, old, _, original_meta = base_files
    existing = {p.name: p.read_bytes() for p in (v18.QUEUE, v18.REVIEWS, v18.MANIFEST)}
    new = [candidate("fresh.example")]
    meta=addendum_meta(new, old)
    m.write_addendum(new, meta, old, original_meta, target_queue=m.NEW_QUEUE,
                     target_reviews=m.NEW_REVIEWS, target_manifest=m.NEW_MANIFEST)
    assert all((root / k).read_bytes() == v for k, v in existing.items())
    assert m.NEW_QUEUE.exists() and m.NEW_REVIEWS.exists() and m.NEW_MANIFEST.exists()
    loaded = v18.load_exact_csv(m.NEW_REVIEWS, v18.REVIEW_FIELDS)
    assert loaded[0]["decision"] == ""


def test_never_overwrite_review_addendum(base_files):
    _, old, _, original_meta = base_files
    new=[candidate("fresh.example")]; meta=addendum_meta(new, old)
    m.write_addendum(new, meta, old, original_meta, target_queue=m.NEW_QUEUE,
                     target_reviews=m.NEW_REVIEWS, target_manifest=m.NEW_MANIFEST)
    m.NEW_REVIEWS.write_text("Important human review content")
    with pytest.raises(FileExistsError):
        m.write_addendum(new, meta, old, original_meta, target_queue=m.NEW_QUEUE,
                         target_reviews=m.NEW_REVIEWS, target_manifest=m.NEW_MANIFEST)
    assert m.NEW_REVIEWS.read_text() == "Important human review content"


def test_addendum_rejects_repeated_group(base_files):
    _, old, _, original_meta = base_files
    new=[candidate("old.example", 100)]
    with pytest.raises(ValueError, match="fresh groups"):
        m.write_addendum(new, addendum_meta(new, old), old, original_meta,
                         target_queue=m.NEW_QUEUE, target_reviews=m.NEW_REVIEWS,
                         target_manifest=m.NEW_MANIFEST)


def test_audit_combines_original_and_new(base_files):
    root, old, _, original_meta = base_files
    new=[candidate("fresh.example")]; meta=addendum_meta(new, old)
    m.write_addendum(new, meta, old, original_meta, target_queue=m.NEW_QUEUE,
                     target_reviews=m.NEW_REVIEWS, target_manifest=m.NEW_MANIFEST)
    queue, reviews, ctx=m.load_combined()
    assert len(queue)==3 and len(reviews)==3
    assert ctx=={"base_count":2,"new_count":1,"base_groups":1,"new_groups":1}
    _, summary=v18.join_reviews(queue, reviews, v18.queue_fingerprint(queue))
    assert summary["approved_total"]==0
    assert not summary["export_ready"]


def test_audit_detects_changed_base_queue(base_files):
    _, old, _, original_meta = base_files
    new=[candidate("fresh.example")]
    m.write_addendum(new, addendum_meta(new, old), old, original_meta,
                     target_queue=m.NEW_QUEUE, target_reviews=m.NEW_REVIEWS,
                     target_manifest=m.NEW_MANIFEST)
    content=v18.QUEUE.read_text().replace("old.example", "bad.example")
    v18.QUEUE.write_text(content)
    with pytest.raises(ValueError, match="immutable fingerprint"):
        m.load_combined()


def test_audit_detects_changed_extension(base_files):
    _, old, _, original_meta=base_files
    new=[candidate("fresh.example")]
    m.write_addendum(new, addendum_meta(new, old), old, original_meta,
                     target_queue=m.NEW_QUEUE, target_reviews=m.NEW_REVIEWS,
                     target_manifest=m.NEW_MANIFEST)
    m.NEW_QUEUE.write_text(m.NEW_QUEUE.read_text().replace("fresh.example","bad.example"))
    with pytest.raises(ValueError, match="modified"):
        m.load_combined()


def test_empty_reviewed_export_refused(base_files):
    _, old, _, original_meta=base_files
    new=[candidate("fresh.example")]
    m.write_addendum(new, addendum_meta(new, old), old, original_meta,
                     target_queue=m.NEW_QUEUE, target_reviews=m.NEW_REVIEWS,
                     target_manifest=m.NEW_MANIFEST)
    with pytest.raises(ValueError, match="Not enough"):
        m.run_review(export=True)
    assert not m.NEW_EXPORT.exists()


def test_no_public_url_in_summary(base_files, capsys):
    _, old, _, original_meta=base_files
    new=[candidate("private.example")]
    m.write_addendum(new, addendum_meta(new, old), old, original_meta,
                     target_queue=m.NEW_QUEUE, target_reviews=m.NEW_REVIEWS,
                     target_manifest=m.NEW_MANIFEST)
    m.run_review(export=False)
    output=capsys.readouterr().out
    assert "private.example" not in output
    assert '"approved_total": 0' in output


def test_prepare_end_to_end_synthetic_no_changes_to_old(base_files, tmp_path, monkeypatch):
    root, old, _, original_meta = base_files
    data_root=tmp_path / "data"
    data_root.mkdir()
    db_path=data_root / "v10_staging.sqlite"
    create_db(db_path, [row("fresh1.example"), row("fresh2.example"),
                        row("protected.example"), row("old.example")])
    manifest_path=data_root / "v10_manifest.json"
    manifest_path.write_text(json.dumps({
        "kind": "phishguard_large_scale_v10a_candidate_staging",
        "status": "unverified_candidate_staging_only"}))
    inventory=data_root / "domain_groups.csv"
    inventory.write_text("group_key\ndomain:protected.example\n", encoding="utf-8")
    v13=data_root / "v13.csv"
    v13.write_text("url,group_key\nhttps://v13.example/x,domain:v13.example\n", encoding="utf-8")
    v17=data_root / "Mapping_File.xlsx"
    v17.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(m, "V10", db_path)
    monkeypatch.setattr(m, "V10_MANIFEST", manifest_path)
    monkeypatch.setattr(v18, "INVENTORY", inventory)
    monkeypatch.setattr(v18, "V13_DATA", v13)
    monkeypatch.setattr(v18, "V17_MAPPING", v17)
    monkeypatch.setattr(v18, "read_v17_groups", lambda path, normalizer, grouper: {"domain:v17.example"})
    fake = types.ModuleType("stage_large_scale_corpus_v10")
    fake.normalize_url=norm
    fake.default_grouper=group
    fake.load_group_inventory=lambda path: {"domain:protected.example"}
    monkeypatch.setitem(sys.modules, "stage_large_scale_corpus_v10", fake)
    originals={p.name:p.read_bytes() for p in (v18.QUEUE, v18.REVIEWS, v18.MANIFEST)}
    m.run_prepare()
    result=v18.load_exact_csv(m.NEW_QUEUE, v18.QUEUE_FIELDS)
    assert len(result)==2
    assert {r["group_key"] for r in result} == {"domain:fresh1.example", "domain:fresh2.example"}
    assert all(r["source_claim"] == "" for r in result)
    assert all((root / k).read_bytes() == v for k,v in originals.items())
    m.run_review(export=False)
    with pytest.raises(FileExistsError):
        m.run_prepare()
