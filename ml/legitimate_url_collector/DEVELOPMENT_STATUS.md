# Development status

LUC-001 (0.1.1) adds the local Tranco domain reader, immutable source claims and streaming outcomes and counts. Tests cover synthetic reserved examples, malformed records, bounded reads, diagnostic privacy and the LUC-000 CLI. The staged package test imports the reader and console target without building or installing a wheel.

The CLI remains help/version only. Other adapters, rights verification, admission, persistence, reports and export remain pending. Version 0.2.0 is reserved for the completed source adapter set.
