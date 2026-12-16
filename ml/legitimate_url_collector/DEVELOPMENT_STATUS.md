# Development status

Version 0.4.0 covers LUC-000 through LUC-007. The module and console entry points provide help and version only. The Python API reads Tranco domains, Common Crawl historical exports, local XML or gzip sitemaps and generic CSV, JSON arrays or JSONL.

The standard-library suite uses synthetic data and checks staged imports without installing or building a wheel. See README.md for accepted profiles, byte limits and failure handling.

Processing, independent evidence review and the receipt boundary have synthetic coverage only. No calibrated suffix provider or protected inventory checker is bundled. No real inventory integration has been verified. No reader verifies entitlement, establishes legitimacy, admits observations, persists data or exports a release. Whole-import limits for streaming files and digest checks are future work.
