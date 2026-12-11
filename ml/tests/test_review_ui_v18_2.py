"""Synthetic offline tests for the V18.2 loopback review UI.

Never access the real V18 queue, original TEST, models, or candidate URLs.
"""
from __future__ import annotations

import csv
import http.client
import importlib.util
import json
import re
import sys
import threading
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("review_ui_v18_2", SRC / "review_ui_v18_2.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def setup_local(tmp_path, monkeypatch):
    data = tmp_path / "v18"
    data.mkdir()
    v = m.v18
    ext = m.v181
    queue_base = []
    queue_new = []
    for i in range(2):
        url = f"https://legit{i}.example/docs/page"
        queue_base.append(dict(candidate_id=v.digest(url), url=url,
                               group_key=f"domain:legit{i}.example", candidate_source="official_sitemap",
                               source_reference="https://source.example/sitemap.xml",
                               source_license="Licensed educational review sample",
                               source_claim="", source_label_status="unverified"))
    for i in range(3):
        url = f"https://claimed{i}.example/suspicious/path?x=1"
        queue_new.append(dict(candidate_id=v.digest(url), url=url,
                              group_key=f"domain:claimed{i}.example", candidate_source="cc_2026_47",
                              source_reference="https://commoncrawl.org/url-index",
                              source_license="Review usage permitted for this synthetic example",
                              source_claim="", source_label_status="unverified"))
    q0, q1 = data / "review_queue.csv", data / "review_queue_v18_1.csv"
    r0, r1 = data / "reviews.csv", data / "reviews_v18_1.csv"
    a0, a1 = data / "queue_manifest.json", data / "queue_manifest_v18_1.json"
    write_csv(q0, queue_base, v.QUEUE_FIELDS)
    write_csv(q1, queue_new, v.QUEUE_FIELDS)
    write_csv(r0, [{k: (q["candidate_id"] if k == "candidate_id" else "")
                    for k in v.REVIEW_FIELDS} for q in queue_base], v.REVIEW_FIELDS)
    write_csv(r1, [{k: (q["candidate_id"] if k == "candidate_id" else "")
                    for k in v.REVIEW_FIELDS} for q in queue_new], v.REVIEW_FIELDS)
    a0.write_text(json.dumps({"kind": "v18_human_review_queue_not_verified_truth", "schema_version": 1,
                             "queue_fingerprint": v.queue_fingerprint(queue_base)}))
    a1.write_text(json.dumps({"kind": "phishguard_v18_1_unlabeled_commoncrawl_addendum", "schema_version": 1,
                             "base_queue_fingerprint": v.queue_fingerprint(queue_base),
                             "queue_fingerprint": v.queue_fingerprint(queue_new)}))
    for attr, path in {"V18": data, "QUEUE": q0, "REVIEWS": r0, "MANIFEST": a0}.items():
        monkeypatch.setattr(v, attr, path)
    for attr, path in {"NEW_QUEUE": q1, "NEW_REVIEWS": r1, "NEW_MANIFEST": a1}.items():
        monkeypatch.setattr(ext, attr, path)
    return m.ReviewStore(), (q0, q1, r0, r1, a0, a1)


def get_record(store, status="all", batch="all", search="", offset=0):
    return store.items(status=status, batch=batch, search=search, offset=offset)["items"][0]


def payload(r, decision="benign", reviewer="researcher",
            kind="first_party_content", note="Manually checked official website ownership and archived content."):
    return dict(candidate_id=r["candidate_id"], expected_version=r["expected_version"],
                decision=decision, reviewer=reviewer, review_date="2026-12-10",
                evidence_kind=kind, evidence_reference="https://evidence.example/archived/123",
                evidence_note=note)


def test_five_items_two_batches_and_pending(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    s = store.stats()
    assert s["queue_size"] == 5
    assert s["reviews"] == {"unreviewed": 5}
    assert s["approved_total"] == 0
    assert s["labels_independently_verified"] is False
    assert store.items(status="all", batch="v18", search="", offset=0)["total"] == 2
    assert store.items(status="all", batch="v18.1", search="", offset=0)["total"] == 3


def test_no_raw_urls_in_stats(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    assert "claimed0.example" not in json.dumps(store.stats())


def test_filter_by_url_and_status(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    r = store.items(status="all", batch="all", search="claimed1", offset=0)
    assert r["total"] == 1 and "claimed1" in r["items"][0]["url"]
    assert store.items(status="phishing", batch="all", search="", offset=0)["total"] == 0


def test_save_original_review_creates_backup(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    before = paths[2].read_bytes()
    out = store.save(payload(r))
    assert out["status"] == "saved" and out["review"]["decision"] == "benign"
    assert paths[2].read_bytes() != before
    assert paths[3].read_text().count("\n") == 4
    backups = list((tmp_path / "v18" / "review_backups").glob("reviews.csv.*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == before
    assert store.stats()["approved_by_class"] == {"0": 1, "1": 0}


def test_save_addendum_review_keeps_base_untouched(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    before = paths[2].read_bytes()
    r = get_record(store, batch="v18.1")
    store.save(payload(r, decision="phishing", kind="corroborated_abuse_report",
                       note="A corroborated abuse report was inspected manually for the exact URL."))
    assert paths[2].read_bytes() == before
    assert store.stats()["approved_by_class"] == {"0": 0, "1": 1}
    assert len(list((tmp_path / "v18" / "review_backups").glob("reviews_v18_1.csv.*.bak"))) == 1


def test_stale_review_refused(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    store.save(payload(r))
    saved = paths[2].read_bytes()
    with pytest.raises(m.ReviewConflict, match="changed"):
        store.save(payload(r, decision="reject"))
    assert paths[2].read_bytes() == saved


def test_validation_rejects_missing_evidence_and_does_not_write(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    before = paths[2].read_bytes()
    row = payload(r)
    row["evidence_note"] = "short"
    with pytest.raises(ValueError, match="evidence note"):
        store.save(row)
    assert paths[2].read_bytes() == before
    assert not (tmp_path / "v18" / "review_backups").exists()


def test_reject_can_be_saved_without_invented_label(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    data = payload(r, decision="reject", reviewer="analyst")
    data.update(review_date="", evidence_kind="", evidence_reference="", evidence_note="")
    store.save(data)
    assert store.stats()["reviews"] == {"reject": 1, "unreviewed": 4}
    assert store.stats()["approved_total"] == 0


def test_clear_requires_blank_evidence(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    bad = payload(r, decision="")
    with pytest.raises(ValueError, match="Clearing"):
        store.save(bad)
    good = {key: "" for key in m.v18.REVIEW_FIELDS}
    good["candidate_id"] = r["candidate_id"]
    good["expected_version"] = r["expected_version"]
    assert store.save(good)["status"] == "unchanged"


def test_clear_existing_review_and_preserve_backups(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    store.save(payload(r))
    now = get_record(store)
    blank = {key: "" for key in m.v18.REVIEW_FIELDS}
    blank["candidate_id"] = now["candidate_id"]
    blank["expected_version"] = now["expected_version"]
    assert store.save(blank)["status"] == "saved"
    assert store.stats()["approved_total"] == 0
    assert len(list((tmp_path / "v18" / "review_backups").glob("reviews.csv.*.bak"))) == 2


def test_group_label_conflict_refused(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    q = m.v18.load_exact_csv(paths[0], m.v18.QUEUE_FIELDS)
    q[1]["group_key"] = q[0]["group_key"]
    # A queue conflict is detected before any label change, by immutable fingerprint.
    write_csv(paths[0], q, m.v18.QUEUE_FIELDS)
    with pytest.raises(ValueError, match="fingerprint"):
        store.load()


def test_tampered_addendum_queue_refused(tmp_path, monkeypatch):
    store, paths = setup_local(tmp_path, monkeypatch)
    q = m.v18.load_exact_csv(paths[1], m.v18.QUEUE_FIELDS)
    q[0]["url"] += "-modified"
    write_csv(paths[1], q, m.v18.QUEUE_FIELDS)
    with pytest.raises(ValueError, match="modified"):
        store.load()


def test_query_parameter_invalid(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    for params in [dict(status="unknown", batch="all", search="", offset=0),
                   dict(status="all", batch="x", search="", offset=0),
                   dict(status="all", batch="all", search="a" * 161, offset=0),
                   dict(status="all", batch="all", search="", offset=-1)]:
        with pytest.raises(ValueError):
            store.items(**params)


def test_disallowed_payload_fields(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    r = get_record(store)
    d = payload(r)
    d["training_label"] = "0"
    with pytest.raises(ValueError, match="Unexpected"):
        store.save(d)


def test_html_no_external_assets_or_candidate_names():
    page = m.html_page("a" * 64, "b" * 32).decode("utf-8")
    assert "nonce=\"" + ("b" * 32) + "\"" in page
    assert "https://claimed0.example" not in page
    assert "textContent" in page and "innerHTML" not in page
    assert "window.open(" not in page and "href=\"http" not in page


def test_unrestricted_binding_rejected():
    with pytest.raises(ValueError, match="127.0.0.1"):
        m.ReviewServer(("0.0.0.0", 0))


@pytest.fixture
def server(tmp_path, monkeypatch):
    store, _ = setup_local(tmp_path, monkeypatch)
    server = m.ReviewServer(("127.0.0.1", 0), store)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def request(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    h = {"Host": f"127.0.0.1:{server.server_port}", **(headers or {})}
    data = json.dumps(body) if body is not None else None
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=data, headers=h)
        res = conn.getresponse()
        return res.status, dict(res.getheaders()), res.read()
    finally:
        conn.close()


def test_http_local_page_and_csrf_protected(server):
    code, h, body = request(server, "GET", "/")
    assert code == 200 and b"PhishGuard" in body
    assert "default-src 'none'" in h["Content-Security-Policy"]
    assert h["Cache-Control"] == "no-store"
    assert server.token.encode() in body
    code, _, _ = request(server, "GET", "/api/stats")
    assert code == 403
    code, _, data = request(server, "GET", "/api/stats", headers={"X-PhishGuard-Token":server.token})
    assert code == 200 and json.loads(data)["queue_size"] == 5


def test_http_rejects_wrong_host_and_post_origin(server):
    code, _, _ = request(server, "GET", "/", headers={"Host":"attacker.invalid"})
    assert code == 403
    auth = {"X-PhishGuard-Token": server.token}
    code, _, _ = request(server, "POST", "/api/review", body={}, headers=auth)
    assert code == 403
    code, _, _ = request(server, "POST", "/api/review", body={}, headers={**auth, "Origin":"https://attacker.invalid"})
    assert code == 403
    code, _, _ = request(server, "OPTIONS", "/api/review", headers={**auth,"Origin":"https://attacker.invalid"})
    assert code == 403


def test_http_save_full_round_trip(server):
    auth = {"X-PhishGuard-Token": server.token}
    code, _, raw = request(server,"GET","/api/items?batch=v18",headers=auth)
    assert code == 200
    r = json.loads(raw)["items"][0]
    h={**auth,"Origin":f"http://127.0.0.1:{server.server_port}"}
    code, _, raw = request(server, "POST", "/api/review", body=payload(r), headers=h)
    assert code == 200 and json.loads(raw)["status"] == "saved"
    code, _, raw = request(server, "POST", "/api/review", body=payload(r), headers=h)
    assert code == 409
    code, _, raw = request(server,"GET","/api/stats",headers=auth)
    assert json.loads(raw)["approved_total"] == 1
