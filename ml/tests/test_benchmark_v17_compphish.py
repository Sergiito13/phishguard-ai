"""Offline unit tests for V17 using toy XLSX, no real dataset or model."""
import importlib.util
import zipfile
from pathlib import Path
import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "benchmark_v17_compphish.py"
spec = importlib.util.spec_from_file_location("benchmark_v17_compphish", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def create_xlsx(path, header=("Serial_Number", "URL", "Label"), data=None, formula=False):
    data = data if data is not None else [(1, "https://example.org/article", 0), (2, "https://fake.co/login", 1)]
    rows = [header, *data]
    xml = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
    for i, row in enumerate(rows, start=1):
        xml.append(f'<row r="{i}">')
        for col, value in zip("ABC", row):
            if isinstance(value, str):
                xml.append(f'<c r="{col}{i}" t="inlineStr"><is><t>{value}</t></is></c>')
            else:
                xml.append(f'<c r="{col}{i}"><v>{value}</v></c>')
        if formula and i == 2:
            xml.append(f'<c r="D{i}"><f>SUM(1,2)</f><v>3</v></c>')
        xml.append('</row>')
    xml.append('</sheetData></worksheet>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", "".join(xml))

def test_colidx():
    assert m.colidx("A1") == 0
    assert m.colidx("AA23") == 26
    with pytest.raises(ValueError):
        m.colidx("A0")

def test_read_mapping_inline(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    path = tmp_path / "Mapping_File.xlsx"
    create_xlsx(path)
    assert m.read_mapping(path) == [
        {"url": "https://example.org/article", "label": "0"},
        {"url": "https://fake.co/login", "label": "1"}]

def test_reject_formulas(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    path = tmp_path / "Mapping_File.xlsx"
    create_xlsx(path, formula=True)
    with pytest.raises(ValueError, match="Formula"):
        m.read_mapping(path)

def test_reject_missing_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    path = tmp_path / "Mapping_File.xlsx"
    create_xlsx(path, header=("Serial_Number", "Host", "Truth"))
    with pytest.raises(ValueError, match="URL and Label"):
        m.read_mapping(path)

def test_reject_external_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "LOCAL", tmp_path / "allowed")
    outside = tmp_path / "Mapping_File.xlsx"
    create_xlsx(outside)
    with pytest.raises(ValueError):
        m.read_mapping(outside)

def test_metrics_counts():
    s = m.metrics([0, 0, 1, 1], [.8, .2, .9, .4], [True, False, True, True])
    assert (s["tp"], s["tn"], s["fp"], s["fn"]) == (1, 1, 1, 1)
    assert s["fpr"] == .5 and s["recall"] == .5 and s["f1"] == .5
    assert s["benign_path_n"] == 1 and s["benign_path_fpr"] is None

def test_invalid_scores():
    with pytest.raises(ValueError):
        m.metrics([0, 1], [.5, np.nan], [True, False])

def norm(url):
    return url, "/" in url.removeprefix("https://").removeprefix("http://"), False

def grouper(url):
    return "domain:" + url.split("/")[2]

def test_source_selection_group_isolation():
    rows = []
    for label, top in [(0, "safe"), (1, "phish")]:
        for d in range(52):
            rows.append({"url": f"https://{top}{d}.example/a", "label": str(label)})
    rows += [{"url": "https://protected.example/a", "label": "0"},
             {"url": "https://added.example/b", "label": "1"},
             {"url": "not-a-full-url", "label": "1"},
             {"url": "https://safe0.example/a", "label": "0"}]
    filtered, stats = m.select(rows, {"domain:protected.example"},
                               {"domain:added.example"}, norm, grouper)
    assert len(filtered) == 104
    assert stats["protected_or_unresolved"] == 2
    assert stats["no_scheme"] == 1
    assert stats["duplicate"] == 1
    assert stats["class_0_groups"] == 52 and stats["class_1_groups"] == 52

def test_too_few_independent_domains():
    with pytest.raises(ValueError, match="Too few"):
        m.select([{"url": "https://a.example/x", "label": "0"}],
                 {"domain:protected.example"}, {"domain:added.example"}, norm, grouper)
