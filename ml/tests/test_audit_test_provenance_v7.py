"""Tests for the V7 metadata-only TEST provenance audit."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit_test_provenance_v7 import (
    CSV_NAME,
    JSON_NAME,
    make_manifest,
    source_references,
    test_file_metadata as inspect_test_metadata,
    write_reports,
)


@pytest.fixture
def project(tmp_path):
    test = tmp_path / "ml" / "data" / "splits" / "test.csv"
    test.parent.mkdir(parents=True)
    test.write_text("url,label\nhttps://secret.example,1\n", encoding="utf-8")
    code = tmp_path / "ml" / "src" / "one.py"
    code.parent.mkdir(parents=True)
    code.write_text('TEST_FILE = "ml/data/splits/test.csv"\n' +
                    'from other import TEST_FILE\n' +
                    'INERT = "hello"\n', encoding="utf-8")
    return tmp_path


def test_finds_original_test_without_v2_or_v3(project):
    result = inspect_test_metadata(project)
    assert result["original_test"]["present"] is True
    assert result["v2_test"]["present"] is False
    assert result["v3_test"]["present"] is False
    assert result["original_test"]["size_bytes"] > 0


def test_uses_only_metadata_on_test_files(project, monkeypatch):
    old_open = Path.open
    def guarded_open(self, *args, **kwargs):
        if self.name == "test.csv" and "splits" in self.parts:
            raise AssertionError("TEST data must not be opened")
        return old_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    datasets = inspect_test_metadata(project)
    refs = source_references(project)
    assert datasets["original_test"]["present"]
    assert refs


def test_index_source_file_and_line_without_source_snippets(project):
    result = source_references(project)
    assert {r["line_number"] for r in result} == {1, 2}
    assert set(result[0]) == {"code_file", "line_number", "symbol"}
    assert all(r["code_file"] == "ml/src/one.py" for r in result)
    assert "secret.example" not in str(result)


def test_manifest_claims_no_independence_without_evidence(project):
    ds = inspect_test_metadata(project)
    refs = source_references(project)
    report = make_manifest(project, ds, refs)
    assert report["original_test_present"]
    assert report["test_bytes_opened"] is False
    assert report["data_independence_verified"] is False
    assert report["history_examined"] is False


def test_output_contains_no_private_urls_or_labels(project):
    ds = inspect_test_metadata(project)
    refs = source_references(project)
    manifest = make_manifest(project, ds, refs)
    csv_file, json_file = write_reports(project, project / "ml" / "reports", refs, manifest)
    assert csv_file.name == CSV_NAME
    assert json_file.name == JSON_NAME
    assert "secret.example" not in csv_file.read_text()
    assert "secret.example" not in json_file.read_text()
    assert "label," not in csv_file.read_text()


def test_block_report_overwrite_test_path(project, monkeypatch):
    ds = inspect_test_metadata(project)
    refs = source_references(project)
    manifest = make_manifest(project, ds, refs)
    monkeypatch.setattr("audit_test_provenance_v7.CSV_NAME", "test.csv")
    with pytest.raises(ValueError, match="overwrite TEST"):
        write_reports(project, project / "ml" / "data" / "splits", refs, manifest)


def test_refuses_unsafe_manifest(project):
    ds = inspect_test_metadata(project)
    refs = source_references(project)
    manifest = make_manifest(project, ds, refs)
    manifest["test_labels_read"] = True
    with pytest.raises(ValueError, match="Unsafe manifest"):
        write_reports(project, project / "ml" / "reports", refs, manifest)


def test_refuses_symlinked_test(project):
    t = project / "ml" / "data" / "splits" / "test.csv"
    t.unlink()
    external = project / "outside.csv"
    external.write_text("secret")
    try:
        t.symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not supported")
    with pytest.raises(ValueError, match="symlink"):
        inspect_test_metadata(project)


def test_empty_code_refs_valid(project):
    (project / "ml" / "src" / "one.py").unlink()
    refs = source_references(project)
    assert refs == []
    manifest = make_manifest(project, inspect_test_metadata(project), refs)
    assert manifest["code_reference_count"] == 0


def test_excludes_other_folders(project):
    other = project / "ml" / "data" / "raw" / "potential.py"
    other.parent.mkdir(parents=True)
    other.write_text('TEST_FILE="test.csv"\n')
    refs = source_references(project)
    assert not any("raw" in r["code_file"] for r in refs)


def test_rejects_unsafe_code_reference_path(project):
    ds = inspect_test_metadata(project)
    with pytest.raises(ValueError, match="Unsafe code reference"):
        make_manifest(project, ds, [{"code_file": "../secret.py", "line_number": 1,
                                    "symbol": "TEST_FILE"}])


def test_refuses_nonfile_test_path(project):
    test = project / "ml" / "data" / "splits" / "test.csv"
    test.unlink()
    test.mkdir()
    with pytest.raises(ValueError, match="non-file TEST"):
        inspect_test_metadata(project)
