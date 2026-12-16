# Roadmap

0.8.0 implements LUC-000 through LUC-010 offline and provides descriptive diversity reporting for LUC-011. The [LUC-011 standalone check](docs/pilot-validation.md) covers 2 existing examples. The representative pilot remains open.

| Phase | Scope |
| --- | --- |
| 000 | Foundation, packaging, help, version and smoke tests |
| 001 | Tranco domain inventory from an authorized local snapshot |
| 002 | Offline authorized Common Crawl historical exports |
| 003 | Previously acquired local XML and gzip sitemaps |
| 004 | Streaming CSV and JSONL plus bounded JSON arrays |
| 005 | URL and domain keys, domain grouping and deduplication |
| 006 | Applicable rights and evidence checks |
| 007 | Reuse PhishGuard admission via versioned aggregate receipts covering 13 protected inventories |
| 008 | SQLite persistence, transactions and recovery |
| 009 | CLI workflows, reports and explicit export |
| 010 | Hardening, resource limits and failure tests |
| 011 | Acquire and review diverse, explicitly authorized public data for a representative pilot |
| 012 | Review pilot results, activate and run cross-platform CI, and independently review trusted integration for rollout before deciding on 1.0 |
