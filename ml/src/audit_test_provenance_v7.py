"""PhishGuard AI V7 — read-only inventory of TEST provenance and source references.

This phase is deliberately *not* an independent benchmark evaluation. It checks
where the original held-out TEST exists and which project source lines mention
test-related symbols, without opening, parsing, hashing, sampling or training on
TEST data. It cannot prove historical non-use or independent label quality.

Only code text under ml/src and backend/app is inspected. Output is aggregate
metadata and source references; no URL, domain, label, or test data are exported.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ML_DIR.parent
REPORT_DIR = ML_DIR / "reports"

ORIGINAL_TEST = Path("ml/data/splits/test.csv")
EXPECTED_TEST_V2 = Path("ml/data/splits/v2/test.csv")
EXPECTED_TEST_V3 = Path("ml/data/splits/v3/test.csv")

DATASETS = {
    "original_test": ORIGINAL_TEST,
    "v2_test": EXPECTED_TEST_V2,
    "v3_test": EXPECTED_TEST_V3,
}
CODE_ROOTS = (Path("ml/src"), Path("backend/app"))
REFERENCE_PATTERN = re.compile(r"\bTEST_FILE\b|\bTEST_PATH\b|\btest\.csv\b|\burl_test\.csv\b", re.I)
CSV_NAME = "test_provenance_v7_code_references.csv"
JSON_NAME = "test_provenance_v7_manifest.json"


def test_file_metadata(project_root: Path) -> dict:
    """Use filesystem metadata only. Never open or hash dataset bytes."""
    results = {}
    for key, relative in DATASETS.items():
        target = project_root / relative
        if target.is_symlink():
            raise ValueError(f"Refusing dataset symlink: {relative.as_posix()}")
        if target.exists() and not target.is_file():
            raise ValueError(f"Unexpected non-file TEST path: {relative.as_posix()}")
        entry = {"relative_path": relative.as_posix(), "present": target.is_file()}
        if entry["present"]:
            entry["size_bytes"] = target.stat().st_size
        results[key] = entry
    return results


def source_references(project_root: Path) -> list[dict]:
    """Index TEST mentions in tracked-code locations without inspecting datasets."""
    found = []
    for relative_root in CODE_ROOTS:
        code_root = project_root / relative_root
        if not code_root.is_dir():
            continue
        for source in sorted(code_root.rglob("*.py")):
            if source.is_symlink():
                raise ValueError("Refusing symlinked source code")
            if not source.is_file():
                continue
            relative = source.relative_to(project_root).as_posix()
            with source.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for number, line in enumerate(handle, 1):
                    for token in sorted(set(m.group(0) for m in REFERENCE_PATTERN.finditer(line))):
                        found.append({"code_file": relative, "line_number": number,
                                      "symbol": token})
    return found


def make_manifest(project_root: Path, datasets: dict, references: list[dict]) -> dict:
    expected = set(DATASETS)
    if set(datasets) != expected:
        raise ValueError("Incomplete TEST inventory")
    for row in references:
        if set(row) != {"code_file", "line_number", "symbol"}:
            raise ValueError("Invalid source reference fields")
        if Path(row["code_file"]).is_absolute() or ".." in Path(row["code_file"]).parts:
            raise ValueError("Unsafe code reference")
    manifest = {
        "kind": "phishguard_test_provenance_v7_static_audit",
        "original_test_present": bool(datasets["original_test"]["present"]),
        "dataset_inventory": datasets,
        "code_reference_count": len(references),
        "code_files_with_references": len({r["code_file"] for r in references}),
        "code_locations_scanned": [p.as_posix() for p in CODE_ROOTS],
        "test_bytes_opened": False,
        "test_hash_computed": False,
        "test_labels_read": False,
        "test_predictions_computed": False,
        "training_performed": False,
        "production_modified": False,
        "external_requests": False,
        "history_examined": False,
        "data_independence_verified": False,
        "assessment": (
            "A TEST file's presence and static code references do not establish that it "
            "was never used during prior experiments, that its groups are isolated, or "
            "that its labels are reliable. Inspect repository history and the original "
            "split protocol before freezing a final model candidate."
        ),
        "follow_up": (
            "Preserve the original ml/data/splits/test.csv unchanged. "
            "Check code references and historical executions. "
            "Use TRAIN and previously-used VALIDATION for further development; "
            "do not use TEST metrics for tuning."
        ),
    }
    return manifest


def write_reports(project_root: Path, directory: Path, references: list[dict], manifest: dict) -> tuple[Path, Path]:
    if manifest.get("test_bytes_opened") is not False or manifest.get("test_labels_read") is not False:
        raise ValueError("Unsafe manifest: TEST was accessed")
    if manifest.get("production_modified") is not False or manifest.get("training_performed") is not False:
        raise ValueError("Unsafe manifest: side effects")
    csv_path = directory / CSV_NAME
    json_path = directory / JSON_NAME
    protected = { (project_root / p).resolve() for p in DATASETS.values() }
    if csv_path.resolve() in protected or json_path.resolve() in protected:
        raise ValueError("Cannot overwrite TEST data")
    if csv_path.resolve() == json_path.resolve():
        raise ValueError("Duplicate report output")
    if set(manifest.get("dataset_inventory", {})) != set(DATASETS):
        raise ValueError("Missing TEST inventory")
    directory.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["code_file", "line_number", "symbol"])
        writer.writeheader()
        writer.writerows(references)
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def run() -> None:
    print("PHISHGUARD AI — V7 TEST PROVENANCE / STATIC REFERENCE AUDIT")
    print("Metadata only: TEST is not opened, hashed, scored or modified.\n")
    datasets = test_file_metadata(PROJECT_DIR)
    references = source_references(PROJECT_DIR)
    manifest = make_manifest(PROJECT_DIR, datasets, references)
    paths = write_reports(PROJECT_DIR, REPORT_DIR, references, manifest)
    for key, entry in datasets.items():
        print(f"{key:15} present={entry['present']} path={entry['relative_path']}")
    print(f"Code references: {len(references)} across {manifest['code_files_with_references']} files")
    print("Static references are clues, not proof of historical TEST usage.")
    print("TEST independence/label reliability: NOT YET VERIFIED")
    print("Reports:", *[str(p) for p in paths], sep="\n  ")


if __name__ == "__main__":
    run()
