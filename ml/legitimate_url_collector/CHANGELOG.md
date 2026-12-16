# Changelog

## 0.8.1 - Functional preview

- Verified a clean offline Windows installation across all eight supported local input formats, including replay and rejection of unauthorized input.
- No third-party runtime dependencies, external acquisition, raw URL export, or TRAIN integration.
- Added deterministic balanced-pilot selection and aggregate-only coverage reporting. The representative real-corpus pilot and independent review remain open for 1.0.
- Reject inconsistent ready-for-review records with no known group in aggregate pilot reports.
- Documented the CNCF metadata preflight and its coverage limitations.

## 0.8.0 - LUC-011 diversity reporting

- Added a bounded, identifier-free aggregate reviewer for private pilot hosts.
- Aligned diversity counts to the 12 target sectors and documented the DOAB feasibility preflight.
- Documented developer verification, representative pilot limits and the isolated CI workflow.

## 0.7.0 - LUC-011 technical checkpoint

- Documented the [LUC-011 offline checkpoint](docs/pilot-validation.md). The external wrapper found 2 existing examples ready for human review. No new admissions, training or production changes.

## 0.6.0 - LUC-008 through LUC-010

- Added local sealed SQLite manifests with atomic replay and recovery.
- Connected all local readers to provisional CLI import, reporting and aggregate JSON export.
- Added whole-import budgets, failure and privacy checks, a synthetic benchmark and an unrun CI proposal.

## 0.4.0 - LUC-005 through LUC-007

- Added conservative observation keys, bounded deduplication and a pinned offline grouping interface.
- Added purpose-specific evidence review and aggregate receipt verification with a trusted per-record checker interface. Real integration remains unverified.
- Validate and ignore optional sitemap changefreq and priority fields.

## 0.2.0 - LUC-002 through LUC-004

- Added bounded CDXJ and JSONL historical capture parsing with unverified HTTP outcomes.
- Added atomic UTF-8 sitemap and single-member gzip parsing with strict namespace checks.
- Added explicit-field CSV, JSON array and JSONL readers, shared source claims and typed rejection codes.
- Extended synthetic regression coverage and staged package imports. Tranco and CLI behavior remain unchanged.

## 0.1.1 - LUC-001

- Added streaming local Tranco domain observations, explicit authorization claims, bounded parsing, structured rejects and counts.
- Added synthetic reader tests and staged import verification.

## 0.1.0 - LUC-000

- Added standalone Python packaging and module and console entry points.
- Added help, version reporting, synthetic smoke tests and design notes.
