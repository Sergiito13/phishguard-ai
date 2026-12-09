"""Offline unit tests for V13. No external files or actual ML training required."""
import importlib.util
import json
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "src" / "experiment_v13_external_enrichment.py"
spec = importlib.util.spec_from_file_location("experiment_v13_external_enrichment", FILE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def norm(url):
    if not isinstance(url, str) or not url.startswith("https://"):
        return None
    if "/" not in url[len("https://"):]:
        return url, False, False
    return url, True, False


def group(url):
    return "domain:" + url.split("/")[2]


def corpus(n=45):
    rows = []
    for i in range(n):
        for label, category in ((0, "ben"), (1, "phish")):
            for k in range(2):
                rows.append({"text": f"https://{category}-{i}.example.net/path/{k}", "label": label})
    return rows


def prepare(rows=None, inventory=None):
    return m.select_candidates(corpus() if rows is None else rows,
                               {"domain:protected.example"} if inventory is None else inventory, norm, group)


def test_selects_labeled_claims_from_many_groups():
    rows, counts = prepare()
    assert len(rows) == 180
    assert counts["accepted_benign_with_path"] == 90
    assert counts["accepted_phish_with_path"] == 90
    assert counts["benign_groups"] == counts["phish_groups"] == 45
    assert all(r["label_status"] == "source_provided_unverified" for r in rows)
    assert counts["training_eligible_verified"] == 0


def test_deterministic_for_different_record_orders():
    source = corpus()
    first, _ = prepare(source)
    second, _ = prepare(list(reversed(source)))
    assert first == second


def test_duplicates_are_removed():
    source = corpus()
    rows, count = prepare(source + source[:2])
    assert len(rows) == 180
    assert count["duplicate_url"] == 2


def test_source_label_accepts_only_explicit_class_mapping():
    assert m.source_label(0) == 0
    assert m.source_label(1) == 1
    assert m.source_label("0") == 0
    assert m.source_label("1") == 1
    for other in ("benign", "phishing", "2", -1, None, False, True, 0.1):
        assert m.source_label(other) is None


def test_unschemed_links_not_assumed_https():
    source = corpus()
    source.append({"text": "unverifiable.example.org/path", "label": 0})
    rows, count = prepare(source)
    assert len(rows) == 180
    assert count["invalid_or_unschemed_url"] == 1


def test_root_paths_not_inserted():
    source = corpus()
    source.append({"text": "https://root-only.example.net", "label": 0})
    rows, counts = prepare(source)
    assert counts["without_path"] == 1
    assert len(rows) == 180


def test_protected_group_excluded():
    source = corpus()
    source.append({"text": "https://protected.example/path", "label": 0})
    rows, counts = prepare(source)
    assert counts["protected_or_reserved_group"] == 1
    assert len(rows) == 180


def test_v11b_reserved_group_excluded():
    source = corpus()
    source.append({"text": "https://astro.build/new", "label": 0})
    rows, counts = prepare(source)
    assert counts["protected_or_reserved_group"] == 1
    assert len(rows) == 180


def test_mixed_label_groups_blocked():
    source = corpus()
    source.extend([{"text": "https://ben-0.example.net/other/one", "label": 1}])
    rows, counts = prepare(source)
    assert counts["mixed_label_groups_excluded"] == 1
    assert all(r["group_key"] != "domain:ben-0.example.net" for r in rows)


def test_duplicate_conflicting_labels_blocked():
    source = corpus()
    source.append({"text": "https://ben-0.example.net/path/0", "label": 1})
    rows, counts = prepare(source)
    assert counts["conflicting_url_claim"] == 1
    assert all(r["group_key"] != "domain:ben-0.example.net" for r in rows)


def test_group_cap_is_respected():
    source = corpus()
    for k in range(40):
        source.append({"text": f"https://ben-0.example.net/doc/{k}", "label": 0})
    rows, _ = prepare(source)
    assert sum(r["group_key"] == "domain:ben-0.example.net" for r in rows) <= m.CAP_PER_GROUP


def test_empty_protected_inventory_is_refused():
    with pytest.raises(ValueError, match="Protected group inventory"):
        prepare(inventory=set())


def test_not_enough_diverse_groups_is_refused():
    with pytest.raises(ValueError, match="Insufficient"):
        prepare(corpus(3))


def test_read_raw_requires_sha256_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    source = tmp_path / "urls.json"
    source.write_text(json.dumps(corpus()), encoding="utf-8")
    rows, digest = m.read_raw(source, m.sha256_file(source))
    assert len(rows) == len(corpus()) and digest == m.sha256_file(source)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        m.read_raw(source, "0" * 64)


def test_read_raw_rejects_non_array(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    source = tmp_path / "urls.json"
    source.write_text('{"text":"x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        m.read_raw(source, m.sha256_file(source))


def test_read_raw_rejects_outside_directory(tmp_path, monkeypatch):
    approved = tmp_path / "approved"
    approved.mkdir()
    monkeypatch.setattr(m, "LOCAL", approved)
    source = tmp_path / "urls.json"
    source.write_text(json.dumps(corpus()), encoding="utf-8")
    with pytest.raises(ValueError, match="within ignored"):
        m.read_raw(source, m.sha256_file(source))


def baseline():
    return {"url_phish_path_fpr": 0.80, "macro_fpr": 0.15, "macro_recall": 0.80,
            "macro_f1": 0.75, "worst_source_recall": 0.62, "worst_source_fpr": 0.28}


def test_gates_approve_real_fpr_improvement_only_with_recall_preserved():
    candidate = baseline()
    candidate["url_phish_path_fpr"] = 0.72
    candidate["macro_fpr"] = 0.14
    assert all(m.gates(baseline(), candidate).values())


def test_gates_reject_false_positive_worsening():
    candidate = baseline()
    candidate["url_phish_path_fpr"] = 0.85
    assert not m.gates(baseline(), candidate)["url_phish_path_fpr_improved_3pp"]


def test_gates_reject_recall_collapse_despite_fpr_improvement():
    candidate = baseline()
    candidate["url_phish_path_fpr"] = 0.40
    candidate["macro_fpr"] = 0.10
    candidate["macro_recall"] = 0.75
    assert not all(m.gates(baseline(), candidate).values())


def test_gates_require_path_support():
    candidate = baseline()
    candidate["url_phish_path_fpr"] = None
    assert m.gates(baseline(), candidate)["url_phish_path_fpr_improved_3pp"] is False


def test_atomic_local_candidates_roundtrip(tmp_path):
    path = tmp_path / "claims.csv.gz"
    records = [{"url": "https://example.net/docs/x", "label": 0, "label_status": m.LABEL_STATUS,
                "group_key": "domain:example.net", "source_id": m.SOURCE_ID}]
    m.atomic_write_csv_gz(path, records)
    import csv, gzip
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == [{**records[0], "label": "0"}]
    assert not path.with_name(path.name + ".partial").exists()


def test_weight_share_is_conservative():
    assert m.WEIGHT_SHARE == 0.01
    assert m.MAX_BENIGN + m.MAX_PHISH <= 15_000


def test_summary_requires_all_four_sources_per_arm():
    records = [{"arm": "control_27", "source": "url_phish", "f1": .5, "fpr": .5,
                "recall": .5, "benign_path_count": 100, "benign_path_fpr": .6}]
    with pytest.raises(ValueError, match="four unique"):
        m.summarize(records)


def test_local_prepared_hash_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    csv_path = tmp_path / "prepared.csv.gz"
    audit_path = tmp_path / "audit.json"
    rows = [{"url": "https://example.net/docs/x", "label": 0, "label_status": m.LABEL_STATUS,
             "group_key": "domain:example.net", "source_id": m.SOURCE_ID}]
    m.atomic_write_csv_gz(csv_path, rows)
    audit = {"kind": "v13_source_claimed_urls_selection", "source_file_sha256": m.PINNED_SHA256,
             "label_status": m.LABEL_STATUS, "source_labels_verified": False,
             "prepared_file_sha256": m.sha256_file(csv_path), "accepted_total": 1}
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    actual_rows, actual_audit = m.load_prepared(csv_path, audit_path)
    assert actual_rows[0]["label"] == "0" and actual_audit["accepted_total"] == 1
    audit["prepared_file_sha256"] = "0" * 64
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        m.load_prepared(csv_path, audit_path)


def test_summary_macro_and_denominator_support():
    records = []
    for arm, shift in (("control_27", 0), ("enriched_27", -0.05)):
        for source in ("legitphish", "phiusiil", "phishbd", "url_phish"):
            records.append({"arm": arm, "source": source, "f1": .8, "fpr": .15 + shift,
                            "recall": .82, "benign_path_count": 149 if source == "legitphish" else
                            (16000 if source == "url_phish" else 0),
                            "benign_path_fpr": .6 + shift if source in ("legitphish", "url_phish") else None})
    summaries, decisions = m.summarize(records)
    assert len(summaries) == 2
    assert summaries[0]["macro_path_fpr_eligible_only"] == pytest.approx(.6)
    assert summaries[1]["macro_path_fpr_eligible_only"] == pytest.approx(.55)
    assert all(decisions.values())
    assert summaries[1]["passes_exploratory_gates"] is True


def test_manifest_decisions_are_json_serializable_with_numpy_path_scalar():
    import numpy as np
    records = []
    for arm, path_fpr in (("control_27", np.float64(0.80)),
                           ("enriched_27", np.float64(0.50))):
        for source in ("legitphish", "phiusiil", "phishbd", "url_phish"):
            records.append({"arm": arm, "source": source,
                            "f1": 0.75, "fpr": 0.15, "recall": 0.80,
                            "benign_path_count": 149 if source == "legitphish" else
                            (16000 if source == "url_phish" else 0),
                            "benign_path_fpr": path_fpr if source in ("legitphish", "url_phish") else None})
    _, decisions = m.summarize(records)
    assert all(type(value) is bool for value in decisions.values())
    assert json.loads(json.dumps({"decision_gates": decisions}))["decision_gates"] == decisions
