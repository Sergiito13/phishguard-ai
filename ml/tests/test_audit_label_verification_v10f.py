"""Synthetic offline tests for PhishGuard V10F. Never access external URLs."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "src" / "audit_label_verification_v10f.py"
spec = importlib.util.spec_from_file_location("audit_label_verification_v10f", CODE)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
NOW = datetime(2026, 12, 8, 23, 0, tzinfo=timezone.utc)
H1 = "1" * 64
H2 = "2" * 64
H3 = "3" * 64


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "candidates"
    root.mkdir()
    monkeypatch.setattr(m, "LOCAL", root)
    monkeypatch.setattr(m, "REPORTS", tmp_path / "reports")
    d = root / "v10d.sqlite"
    e = root / "v10e.sqlite"
    with sqlite3.connect(d) as db:
        db.executescript("""
            CREATE TABLE urls(url_hash TEXT PRIMARY KEY,group_key TEXT NOT NULL);
            CREATE TABLE group_diagnostics(group_key TEXT PRIMARY KEY,has_phishing_claim INT,has_benign_claim INT);
        """)
        db.executemany("INSERT INTO urls VALUES (?,?)", [(H1,"group1"),(H2,"group2"),(H3,"group3")])
        db.executemany("INSERT INTO group_diagnostics VALUES (?,?,?)", [("group1",1,0),("group2",0,0),("group3",0,0)])
    with sqlite3.connect(e) as db:
        db.executescript("""
            CREATE TABLE decisions(url_hash TEXT PRIMARY KEY,group_key TEXT,category TEXT,claimed_phishing INT,claimed_benign INT);
            CREATE TABLE audit_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        """)
        db.executemany("INSERT INTO decisions VALUES (?,?,?,?,?)", [
            (H1,"group1","provider_phishing_claim_review",1,0),
            (H2,"group2","unlabeled_review",0,0),
            (H3,"group3","unlabeled_review",0,0),
        ])
        db.execute("INSERT INTO audit_meta VALUES (?,?)", ("input_database_sha256",m.file_sha(d)))
    return root,d,e


def evidence_row(url_hash, label="1", *, host="source-one.example", reviewer="analyst_1",
                 kind="independent_report", ind="yes", observed="2026-12-06T12:00:00Z",
                 reviewed="2026-12-07T12:00:00Z", notes="Evidence assessment documented"):
    return {"url_hash":url_hash,"asserted_label":label,"evidence_kind":kind,
            "evidence_reference":f"https://{host}/report/7","reviewer_id":reviewer,
            "reviewed_at":reviewed,"evidence_observed_at":observed,
            "independent_from_source":ind,"review_notes":notes}


def write_evidence(world, rows, name="attestations.csv"):
    file = world[0] / name
    with file.open("w", encoding="utf-8", newline="") as handle:
        w=csv.DictWriter(handle, fieldnames=m.EVIDENCE_FIELDS)
        w.writeheader();w.writerows(rows)
    return file


def check(world, evidence=None, name="v10f.sqlite", **opts):
    return m.audit(world[1],world[2],world[0]/name,evidence,report_dir=m.REPORTS,now=NOW,**opts)


def test_empty_evidence_no_verification(world):
    overview,paths=check(world)
    assert overview["candidate_urls"]==3
    assert overview["candidate_groups"]==3
    assert overview["awaiting_evidence"]==3
    assert overview["training_eligible"]==0
    assert overview["independently_verified_labels"]==0
    assert len(paths)==4


def test_source_db_unchanged(world):
    before=[m.file_sha(world[1]),m.file_sha(world[2])]
    check(world)
    assert before==[m.file_sha(world[1]),m.file_sha(world[2])]


def test_single_attestation_not_approved(world):
    overview,_=check(world,write_evidence(world,[evidence_row(H1)]))
    assert overview["corroborated_needs_adjudication"]==0
    assert overview["training_eligible"]==0
    with sqlite3.connect(world[0]/"v10f.sqlite") as db:
        assert db.execute("SELECT review_status FROM review_decisions WHERE url_hash=?",(H1,)).fetchone()[0]=="one_attestation"


def test_two_independent_corroborating_claims_are_review_ready_only(world):
    ev=write_evidence(world,[evidence_row(H1),evidence_row(H1,host="source-two.example",reviewer="analyst_2")])
    overview,_=check(world,ev)
    assert overview["corroborated_needs_adjudication"]==1
    assert overview["training_eligible"]==0
    with sqlite3.connect(world[0]/"v10f.sqlite") as db:
        assert db.execute("SELECT independently_verified,training_eligible FROM review_decisions WHERE url_hash=?",(H1,)).fetchone()==(0,0)


def test_two_same_host_not_independent(world):
    ev=write_evidence(world,[evidence_row(H2,"0"),evidence_row(H2,"0",reviewer="analyst_2")])
    overview,_=check(world,ev)
    assert overview["corroborated_needs_adjudication"]==0
    assert read_status(world,H2)=="insufficient_independence"


def test_two_same_reviewer_not_independent(world):
    ev=write_evidence(world,[evidence_row(H2,"0"),evidence_row(H2,"0",host="source-two.example")])
    check(world,ev)
    assert read_status(world,H2)=="insufficient_independence"


def test_two_manual_reviews_not_corroboration(world):
    ev=write_evidence(world,[evidence_row(H2,"0",kind="manual_analyst_review"),
                             evidence_row(H2,"0",kind="manual_analyst_review",host="source-two.example",reviewer="analyst_2")])
    check(world,ev)
    assert read_status(world,H2)=="insufficient_independence"


def test_conflict_between_attestations_quarantined(world):
    ev=write_evidence(world,[evidence_row(H2,"0"),evidence_row(H2,"1",host="source-two.example",reviewer="analyst_2")])
    overview,_=check(world,ev)
    assert overview["quarantined"]==1
    assert read_status(world,H2)=="contradictory_evidence_quarantine"


def test_conflict_with_phish_claim_quarantined(world):
    ev=write_evidence(world,[evidence_row(H1,"0")])
    check(world,ev)
    assert read_status(world,H1)=="source_conflict_quarantine"


def test_stale_evidence_not_accepted(world):
    ev=write_evidence(world,[evidence_row(H2,"0",observed="2024-12-06T12:00:00Z")])
    check(world,ev)
    assert read_status(world,H2)=="stale_evidence"


def test_unknown_hash_rejected_count(world):
    ev=write_evidence(world,[evidence_row("a"*64)])
    overview,_=check(world,ev)
    assert overview["evidence_rows"]==1
    assert overview["evidence_attestations"]==0


def test_bad_reference_rejected(world):
    ev=write_evidence(world,[evidence_row(H2,host="source-one.example@evil")])
    # URL is still valid in this construction; test direct evidence_host instead.
    assert m.evidence_host("http://malware.example/report") is None
    assert m.evidence_host("https://alice:pwd@malware.example/report") is None
    assert m.evidence_host("https://malware.example:8080/report") is None
    assert m.evidence_host("https://malware.example/path") == "malware.example"


def test_timestamp_parsing():
    assert m.utc_timestamp("2026-12-01") is None
    assert m.utc_timestamp("bad") is None
    assert m.utc_timestamp("2026-12-01T10:00:00Z").tzinfo == timezone.utc


def test_bad_review_timing_rejected(world):
    ev=write_evidence(world,[evidence_row(H2,"0",observed="2026-12-08T22:00:00Z",reviewed="2026-12-07T00:00:00Z")])
    _,paths=check(world,ev)
    with paths[2].open() as fh:
        reasons={r["reason"]:int(r["rows"]) for r in csv.DictReader(fh)}
    assert reasons["invalid_attestation"]==1


def test_duplicate_attestation_stored_once(world):
    a=evidence_row(H2,"0")
    ev=write_evidence(world,[a,a])
    overview,_=check(world,ev)
    assert overview["evidence_attestations"]==1


def test_wrong_v10d_sha_rejected(world):
    with sqlite3.connect(world[2]) as db:
        db.execute("UPDATE audit_meta SET value=?",("bad",))
    with pytest.raises(ValueError,match="do not match"):
        check(world)
    assert not (world[0]/"v10f.sqlite").exists()


def test_v10e_hash_mismatch_rejected(world):
    with sqlite3.connect(world[2]) as db:
        db.execute("UPDATE decisions SET group_key='changed' WHERE url_hash=?",(H2,))
    with pytest.raises(ValueError,match="hashes/groups"):
        check(world)


def test_no_overwrite(world):
    check(world)
    with pytest.raises(FileExistsError):
        check(world)


def test_template_created_only_once(world):
    path=world[0]/"template.csv"
    m.make_template(path)
    assert path.read_text().startswith("url_hash,asserted_label")
    with pytest.raises(ValueError):
        m.make_template(path)


def test_block_external_evidence(world,tmp_path):
    file=tmp_path/"outside.csv"
    file.write_text("x")
    with pytest.raises(ValueError,match="inside"):
        check(world,file)


def test_block_external_db(world,tmp_path):
    with pytest.raises(ValueError,match="inside"):
        m.audit(world[1],world[2],tmp_path/"outside.sqlite",report_dir=m.REPORTS,now=NOW)


def test_no_urls_in_reports(world):
    ev=write_evidence(world,[evidence_row(H2,"0")])
    _,paths=check(world,ev)
    for p in paths:
        content=p.read_text()
        assert "source-one.example" not in content
        assert H2 not in content
        assert "reviewer_id" not in content
        assert "group2" not in content


def test_no_corpus_split_files_accessed(world):
    # The fixture has neither split files nor train files; successful audit proves
    # no dependency on those resources.
    overview,_=check(world)
    assert overview["candidate_urls"]==3


def test_input_without_fields_rejected_and_no_partial(world):
    bad=world[0]/"bad.csv"
    bad.write_text("url_hash,label\n"+H1+",1\n")
    with pytest.raises(ValueError,match="exactly"):
        check(world,bad)
    assert not (world[0]/"v10f.sqlite.partial").exists()


def test_future_evidence_rejected(world):
    ev=write_evidence(world,[evidence_row(H2,"0",observed="2026-12-09T12:00:00Z",reviewed="2026-12-09T12:00:00Z")])
    overview,_=check(world,ev)
    assert overview["evidence_attestations"]==0


def read_status(world, url_hash):
    with sqlite3.connect(world[0]/"v10f.sqlite") as db:
        return db.execute("SELECT review_status FROM review_decisions WHERE url_hash=?",(url_hash,)).fetchone()[0]


def test_attestation_with_declared_not_independent_cannot_corroborate(world):
    ev=write_evidence(world,[evidence_row(H2,"0",ind="no"),
                             evidence_row(H2,"0",host="source-two.example",reviewer="analyst_2",ind="no")])
    check(world,ev)
    assert read_status(world,H2)=="insufficient_independence"


def test_group_contradiction_quarantines_all(world):
    # Put two unknown-label candidates in the same group; their reviewed labels conflict.
    with sqlite3.connect(world[1]) as db:
        db.execute("UPDATE urls SET group_key='group2' WHERE url_hash=?",(H3,))
    with sqlite3.connect(world[2]) as db:
        db.execute("UPDATE decisions SET group_key='group2' WHERE url_hash=?",(H3,))
        db.execute("UPDATE audit_meta SET value=? WHERE key='input_database_sha256'",(m.file_sha(world[1]),))
    ev=write_evidence(world,[evidence_row(H2,"0"),evidence_row(H3,"1",host="other.example")])
    overview,_=check(world,ev)
    assert overview["candidate_groups"]==2
    assert overview["quarantined"]==2
    assert read_status(world,H2)=="group_conflict_quarantine"
    assert read_status(world,H3)=="group_conflict_quarantine"


def test_csv_gzip_supported(world):
    import gzip
    path=world[0]/"compressed.csv.gz"
    with gzip.open(path,"wt",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=m.EVIDENCE_FIELDS)
        writer.writeheader();writer.writerow(evidence_row(H2,"0"))
    overview,_=check(world,path)
    assert overview["evidence_attestations"]==1


def test_invalid_reviewer_rejected(world):
    ev=write_evidence(world,[evidence_row(H2,"0",reviewer="invalid spaces")])
    overview,_=check(world,ev)
    assert overview["evidence_attestations"]==0


def test_no_raw_urls_ever_in_v10f_database(world):
    ev=write_evidence(world,[evidence_row(H2,"0")])
    check(world,ev)
    with sqlite3.connect(world[0]/"v10f.sqlite") as db:
        tables=[row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            fields={row[1] for row in db.execute(f"PRAGMA table_info({table})")}
            assert "url" not in fields
    assert "http://" not in (world[0]/"v10f.sqlite").read_bytes().decode("utf-8",errors="ignore")


def test_review_notes_required(world):
    ev=write_evidence(world,[evidence_row(H2,"0",notes="")])
    overview,_=check(world,ev)
    assert overview["evidence_attestations"]==0


def test_partial_db_exists_blocks_overwrite(world):
    (world[0]/"v10f.sqlite.partial").write_text("not a db")
    with pytest.raises(FileExistsError,match="Partial"):
        check(world)
