"""Synthetic-only tests for unverified candidate diversity audit."""
from __future__ import annotations

import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_candidate_source_diversity as mod  # noqa: E402


def row(path="/en/guides/auth/", *, domain="docs.sample.test",
        group="domain:sample.test", source="sample", locale_status="unverified"):
    return {
        "url": "https://" + domain + path,
        "source_id": source,
        "source_reference": "https://example.test/permission",
        "license": "MIT",
        "collected_at": "2026-11-29",
        "group_key": group,
        "review_status": locale_status,
    }


def make_csv(folder: Path, rows: list[dict], *, columns=None) -> Path:
    file = folder / "review_queue.csv"
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return file


def test_astro_pilot_analogue_14_locales_one_domain():
    langs = ["ar", "de", "es", "en", "fr", "ja", "it", "hi", "ko", "pl", "ru", "pt-br", "zh-cn", "zh-tw"]
    rows = [row(f"/{lang}/guides/part-{i}/") for i, lang in enumerate(langs)]
    report = mod.analyze_rows(rows)
    assert report["candidate_rows"] == 14
    assert report["unique_domain_groups"] == 1
    assert report["unique_sources"] == 1
    assert report["locale_buckets"] == 14
    assert report["largest_domain_group_share_pct"] == 100.0
    assert report["unverified_rows"] == 14
    assert report["model_training_performed"] is False


def test_parallel_locales_are_potential_duplicates_not_verified_labels():
    report = mod.analyze_rows([
        row("/en/guides/auth/"), row("/es/guides/auth/"), row("/fr/guides/auth/"),
        row("/en/guides/build/"),
    ])
    assert report["unique_locale_neutral_paths"] == 2
    assert report["potential_multilingual_path_families"] == 1
    assert report["rows_in_potential_multilingual_families"] == 3
    assert report["label_verification_performed"] is False


def test_multiple_sources_same_domain_do_not_count_as_multiple_groups():
    report = mod.analyze_rows([
        row("/en/docs/a/", source="first"),
        row("/en/docs/b/", source="second", domain="api.sample.test"),
        row("/en/docs/c/", source="third", group="domain:another.test", domain="another.test"),
    ])
    assert report["unique_sources"] == 3
    assert report["unique_domain_groups"] == 2
    assert report["largest_domain_group_rows"] == 2
    assert report["largest_domain_group_share_pct"] == 66.67


def test_exact_duplicate_detected():
    r = row()
    report = mod.analyze_rows([r, r.copy()])
    assert report["unique_urls"] == 1
    assert report["duplicate_url_rows"] == 1


def test_bare_nonlocale_path_bucket():
    report = mod.analyze_rows([row("/guides/start/")])
    assert report["locale_distribution"] == {"_other": 1}
    assert report["path_depth_distribution"] == {"2": 1}


def test_case_and_dash_locale():
    assert mod.locale_and_path("https://example.test/PT-BR/guides/setup/")[0] == "pt-br"
    assert mod.locale_and_path("https://example.test/blog/update/")[0] == "_other"


def test_invalid_urls_rejected():
    for value in ["http://docs.sample.test/en/page", "https://docs.sample.test/", "https://docs.sample.test/en?q=x", "https://u:p@docs.sample.test/en/page"]:
        with pytest.raises(ValueError):
            mod.locale_and_path(value)


def test_unverified_required():
    with pytest.raises(ValueError, match="unverified"):
        mod.analyze_rows([row(locale_status="approved")])


def test_missing_group_rejected():
    with pytest.raises(ValueError):
        mod.analyze_rows([row(group="")])


def test_missing_rows_rejected():
    with pytest.raises(ValueError):
        mod.analyze_rows([])


def test_input_restricted_to_local_candidate_area(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "review_queue.csv"
    make_csv(tmp_path, [row()])
    with pytest.raises(ValueError, match="inside"):
        mod.load_review_queue(outside, allowed_root=allowed)


def test_csv_load_and_no_urls_in_stdout(tmp_path, monkeypatch):
    review = make_csv(tmp_path, [row(), row("/es/guides/auth/")])
    loaded = mod.load_review_queue(review, allowed_root=tmp_path)
    assert len(loaded) == 2
    # Mimic CLI's allowed directory for a local synthetic dataset.
    monkeypatch.setattr(mod, "LOCAL_DIRECTORY", tmp_path)
    out = io.StringIO()
    with redirect_stdout(out):
        mod.main(["--input", str(review)])
    result = out.getvalue()
    assert "sample.test" not in result
    assert "https://" not in result
    assert "guides/auth" not in result
    assert '"candidate_rows": 2' in result
    assert '"unique_domain_groups": 1' in result


def test_reject_label_column(tmp_path):
    values = [dict(row(), label="0")]
    review = make_csv(tmp_path, values)
    with pytest.raises(ValueError, match="labels"):
        mod.load_review_queue(review, allowed_root=tmp_path)


def test_reject_duplicate_column_header(tmp_path):
    review = tmp_path / "review_queue.csv"
    review.write_text(
        "url,source_id,source_reference,license,collected_at,group_key,review_status,url\n"
        "https://example.test/en/a,example,https://example.test/ref,MIT,2026-11-29,domain:example.test,unverified,https://example.test/en/a\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_review_queue(review, allowed_root=tmp_path)


def test_reject_empty_csv(tmp_path):
    review = tmp_path / "review_queue.csv"
    review.write_text(",".join(sorted(mod.REQUIRED_COLUMNS)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no candidates"):
        mod.load_review_queue(review, allowed_root=tmp_path)


def test_no_write_no_train_no_reserved_splits():
    source = Path(mod.__file__).read_text(encoding="utf-8")
    for forbidden in ["model.fit(", "train.csv", "validation.csv", "test.csv", "requests.get(", ".to_csv("]:
        assert forbidden not in source
