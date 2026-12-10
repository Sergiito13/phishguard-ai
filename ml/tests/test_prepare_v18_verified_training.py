"""Synthetic, offline V18 tests; never touch user TEST or local candidate data."""
import csv
import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "src" / "prepare_v18_verified_training.py"
spec = importlib.util.spec_from_file_location("pg_v18_review", CODE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def norm(url):
    if not url.startswith("https://"):
        return None
    if "/" not in url[len("https://"):]:
        return (url, False, False)
    return (url, True, False)


def group(url):
    return "domain:" + url.split("/")[2]


def source(host, n=5, claim=""):
    return [dict(url=f"https://{host}/docs/item/{i}", label=claim,
                 source_id="official_docs", source_reference=f"https://{host}/sitemap.xml",
                 license="Documented site content access rights", label_status="unverified")
            for i in range(n)]


def make_review(candidate_id, decision="", reviewer="", kind="", note=""):
    return {"candidate_id": candidate_id, "decision": decision, "reviewer": reviewer,
            "review_date": str(date.today()) if decision else "", "evidence_kind": kind,
            "evidence_reference": "https://research.example.org/evidence/123" if decision else "",
            "evidence_note": note}


def test_select_path_only_and_protected():
    rows = source("public.example", 4) + source("reserved.example", 3)
    rows.append(dict(source("public.example")[0], url="https://public.example"))
    selected, counts = m.select_queue([("first", rows)], {"domain:reserved.example"}, norm, group)
    assert len(selected) == 4
    assert counts["protected_group"] == 3
    assert counts["invalid_or_pathless"] == 1
    assert all(r["source_claim"] == "" for r in selected)


def test_deterministic_queue():
    a = source("a.example", 7) + source("b.example", 6)
    q1, _ = m.select_queue([("set", a)], {"domain:blocked.example"}, norm, group, 3, 5)
    q2, _ = m.select_queue([("set", list(reversed(a)))], {"domain:blocked.example"}, norm, group, 3, 5)
    assert q1 == q2
    assert len(q1) == 5
    assert len({r["group_key"] for r in q1}) == 2


def test_round_robin_domain_cap():
    data = source("a.example", 20) + source("b.example", 20)
    selected, _ = m.select_queue([("x", data)], {"domain:protected"}, norm, group, 3, 20)
    assert len(selected) == 6
    assert sum(r["group_key"] == "domain:a.example" for r in selected) == 3


def test_conflicting_input_claims_rejected():
    a = source("a.example", 1, claim="0")
    b = source("a.example", 1, claim="1")
    with pytest.raises(ValueError, match="Conflicting"):
        m.select_queue([("a", a), ("b", b)], {"domain:protected"}, norm, group)


def test_unverified_source_claim_is_not_approval():
    q, _ = m.select_queue([("source", source("a.example", 1, claim="1"))],
                          {"domain:protected"}, norm, group)
    assert q[0]["source_claim"] == "1"
    assert "label" not in q[0]


def test_wrong_source_status_rejected():
    row = source("a.example", 1)[0]
    row["label_status"] = "verified"
    with pytest.raises(ValueError, match="Invalid/incorrectly trusted"):
        m.select_queue([("source", [row])], {"domain:protected"}, norm, group)


def test_empty_protected_inventory_rejected():
    with pytest.raises(ValueError, match="protected"):
        m.select_queue([("s", source("a.example"))], set(), norm, group)


def test_queue_tamper_detected():
    q, _ = m.select_queue([("s", source("a.example", 2))], {"domain:p"}, norm, group)
    fp = m.queue_fingerprint(q)
    q[0]["url"] += "-modified"
    with pytest.raises(ValueError, match="Immutable queue"):
        m.join_reviews(q, [make_review(r["candidate_id"]) for r in q], fp)


def test_unreviewed_does_not_create_labels():
    q, _ = m.select_queue([("s", source("a.example", 2))], {"domain:p"}, norm, group)
    approvals, stats = m.join_reviews(q, [make_review(r["candidate_id"]) for r in q], m.queue_fingerprint(q))
    assert approvals == []
    assert stats["reviews"] == {"unreviewed": 2}
    assert stats["approved_total"] == 0
    assert not stats["export_ready"]


def test_reject_review_requires_reviewer():
    row = make_review("a", "reject")
    with pytest.raises(ValueError, match="identify a reviewer"):
        m.validate_review(row)


def test_approved_review_needs_evidence():
    row = make_review("a", "benign", "analyst", "first_party_content", "too short")
    with pytest.raises(ValueError, match="evidence note"):
        m.validate_review(row)


def test_benign_approved_with_documented_evidence():
    row = make_review("a", "benign", "analyst", "first_party_content",
                      "Verified from the first-party content and dated archive manually")
    assert m.validate_review(row) == "benign"


def test_phishing_requires_suitable_evidence_kind():
    row = make_review("a", "phishing", "analyst", "first_party_content",
                      "Checked claim against independent reported abuse evidence")
    with pytest.raises(ValueError, match="inconsistent"):
        m.validate_review(row)


def test_approval_is_documented_not_independent_truth():
    q, _ = m.select_queue([("s", source("a.example", 2))], {"domain:p"}, norm, group)
    reviews = [make_review(q[0]["candidate_id"], "benign", "analyst", "first_party_content",
                           "Read the official page, assessed ownership and content manually"),
               make_review(q[1]["candidate_id"])]
    approved, stats = m.join_reviews(q, reviews, m.queue_fingerprint(q))
    assert len(approved) == 1
    assert approved[0]["label"] == "0"
    assert approved[0]["label_status"] == "documented_manual_review_not_independently_verified"
    assert stats["approved_total"] == 1
    assert stats["labels_independently_verified"] is False
    assert not stats["export_ready"]


def test_class_conflict_in_one_group_refused():
    q, _ = m.select_queue([("s", source("a.example", 2))], {"domain:p"}, norm, group)
    reviews = [make_review(q[0]["candidate_id"], "benign", "analyst", "first_party_content",
                           "Checked benign evidence and site ownership from first-party source"),
               make_review(q[1]["candidate_id"], "phishing", "analyst", "corroborated_abuse_report",
                           "Confirmed report matches the exact URL and archived incident")]
    with pytest.raises(ValueError, match="Conflicting manually"):
        m.join_reviews(q, reviews, m.queue_fingerprint(q))


def test_unknown_review_id_rejected():
    q, _ = m.select_queue([("s", source("a.example", 1))], {"domain:p"}, norm, group)
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        m.join_reviews(q, [make_review("unknown")], m.queue_fingerprint(q))


def test_duplicate_review_id_rejected():
    q, _ = m.select_queue([("s", source("a.example", 1))], {"domain:p"}, norm, group)
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        m.join_reviews(q, [make_review(q[0]["candidate_id"])] * 2, m.queue_fingerprint(q))


def test_review_file_schema_strict(tmp_path):
    path = tmp_path / "reviews.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "bad_field"])
        writer.writeheader(); writer.writerow({"candidate_id": "a", "bad_field": "b"})
    with pytest.raises(ValueError, match="Unexpected"):
        m.load_exact_csv(path, m.REVIEW_FIELDS)


def test_atomic_csv_refuses_overwrite(tmp_path):
    path = tmp_path / "queue.csv"
    m.atomic_csv(path, [{"candidate_id": "x"}], ("candidate_id",))
    with pytest.raises(FileExistsError):
        m.atomic_csv(path, [{"candidate_id": "new"}], ("candidate_id",))
    assert "x" in path.read_text()
    assert "new" not in path.read_text()


def test_adequate_diverse_evidence_gate_true(monkeypatch):
    monkeypatch.setattr(m, "MIN_APPROVED", 20)
    monkeypatch.setattr(m, "MIN_EACH_CLASS", 10)
    monkeypatch.setattr(m, "MIN_GROUPS_EACH", 5)
    monkeypatch.setattr(m, "MIN_TOTAL_GROUPS", 10)
    inputs = [("s", source(f"site{i}.example", 2)) for i in range(10)]
    q, _ = m.select_queue(inputs, {"domain:protected"}, norm, group)
    reviews = []
    for r in q:
        i = int(r["group_key"].split("site")[1].split(".")[0])
        label = "benign" if i < 5 else "phishing"
        kind = "first_party_content" if label == "benign" else "corroborated_abuse_report"
        reviews.append(make_review(r["candidate_id"], label, "analyst", kind,
                                   "Evidence was separately checked and documented using the source record"))
    _, stats = m.join_reviews(q, reviews, m.queue_fingerprint(q))
    assert stats["export_ready"]
    assert stats["approved_distinct_groups"] == 10


def test_missing_source_license_blocks_approval():
    row = source("a.example", 1)[0]
    row["license"] = ""
    q, _ = m.select_queue([("s", [row])], {"domain:protected"}, norm, group)
    reviews = [make_review(q[0]["candidate_id"], "benign", "analyst", "first_party_content",
                           "Verified this legitimate service and content in the first-party website")]
    with pytest.raises(ValueError, match="usage-rights"):
        m.join_reviews(q, reviews, m.queue_fingerprint(q))


def test_missing_evidence_reference_rejected():
    row = make_review("a", "benign", "analyst", "first_party_content",
                      "Checked current official content and reviewed its provenance")
    row["evidence_reference"] = ""
    with pytest.raises(ValueError, match="Evidence reference"):
        m.validate_review(row)


def test_no_url_exported_in_summary():
    q, _ = m.select_queue([("s", source("private.example", 2))], {"domain:p"}, norm, group)
    _, summary = m.join_reviews(q, [make_review(row["candidate_id"]) for row in q], m.queue_fingerprint(q))
    assert "private.example" not in json.dumps(summary)


def test_prepare_and_audit_end_to_end_synthetic(tmp_path, monkeypatch):
    import gzip
    import sys
    import types
    root = tmp_path / "ml" / "data" / "candidate_sources"
    firstparty = root / "v11b"
    firstparty.mkdir(parents=True)
    target = root / "v18"
    inventory = tmp_path / "ml" / "data" / "processed" / "domain_groups.csv"
    inventory.parent.mkdir(parents=True)
    inventory.write_text("url,group_key\nhttps://blocked.example/,domain:blocked.example\n", encoding="utf-8")
    v13 = root / "v13" / "claims.csv.gz"
    v13.parent.mkdir(parents=True)
    with gzip.open(v13, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["url", "group_key"])
        writer.writeheader(); writer.writerow({"url": "https://used.example/p", "group_key": "domain:used.example"})
    mapping = root / "v17" / "Mapping_File.xlsx"
    mapping.parent.mkdir(parents=True)
    mapping.write_bytes(b"mock-only-not-a-real-xlsx")
    for fname, cohort in m.FIRSTPARTY_FILES.items():
        with gzip.open(firstparty / fname, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["url", "label", "label_status", "license", "source_id", "source_reference"])
            writer.writeheader()
            for i in range(3):
                writer.writerow(dict(url=f"https://{cohort}.example/doc/{fname[:15]}-{i}", label="", label_status="unverified",
                                     license="Reviewed first-party source content rights", source_id=f"site_{cohort}",
                                     source_reference=f"https://{cohort}.example/sitemap.xml"))
    stub = types.ModuleType("stage_large_scale_corpus_v10")
    stub.normalize_url = norm
    stub.default_grouper = group
    stub.load_group_inventory = m.read_group_column
    monkeypatch.setitem(sys.modules, "stage_large_scale_corpus_v10", stub)
    monkeypatch.setattr(m, "FIRSTPARTY", firstparty)
    monkeypatch.setattr(m, "V18", target)
    monkeypatch.setattr(m, "INBOX", target / "inbox")
    monkeypatch.setattr(m, "QUEUE", target / "review_queue.csv")
    monkeypatch.setattr(m, "REVIEWS", target / "reviews.csv")
    monkeypatch.setattr(m, "MANIFEST", target / "queue_manifest.json")
    monkeypatch.setattr(m, "EXPORT", target / "human_reviewed_training.csv.gz")
    monkeypatch.setattr(m, "INVENTORY", inventory)
    monkeypatch.setattr(m, "V13_DATA", v13)
    monkeypatch.setattr(m, "V17_MAPPING", mapping)
    monkeypatch.setattr(m, "LOCAL", root)
    monkeypatch.setattr(m, "read_v17_groups", lambda _path, _norm, _group: {"domain:v17.example"})
    m.run_prepare()
    assert m.QUEUE.exists() and m.REVIEWS.exists() and m.MANIFEST.exists()
    rows = m.load_exact_csv(m.QUEUE, m.QUEUE_FIELDS)
    assert len(rows) == 24  # six groups, with multiple pydantic source files
    assert len(m.load_exact_csv(m.REVIEWS, m.REVIEW_FIELDS)) == 24
    assert all(not row["source_claim"] for row in rows)
    assert m.queue_fingerprint(rows) == json.loads(m.MANIFEST.read_text())["queue_fingerprint"]
    m.run_review(export=False)
    with pytest.raises(ValueError, match="Insufficient"):
        m.run_review(export=True)
    assert not m.EXPORT.exists()
    with pytest.raises(FileExistsError):
        m.run_prepare()
