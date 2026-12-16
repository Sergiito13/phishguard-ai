# Decisions

## Independent lineage

LUC starts from the develop line as a standalone project. Experimental V21.4.1 references `eba5cb6` and `fddf2c4` are historical context only. Do not merge them. The reported 195-test baseline belongs to that earlier work and was neither inspected nor rerun here.

## One package directory

Mapping the package name to the project root lets Python discover it directly from `ml`. Setuptools packages only the named module tree. Both entry points call the same function. The runtime has no third-party dependencies.

## Admission boundary

Reuse shared PhishGuard admission through a narrow optional adapter when available. Assume no experimental V21 implementation in develop. Keep private reference data outside Git and the collector. Without verified evidence, admission stays closed.

## LUC-005 through LUC-007

Keep exact observation identity separate from canonical identity. Require a host-supplied offline provider calibrated against PhishGuard tldextract 5.4.0 with private suffixes enabled. Matching version and fingerprint are configuration checks only. LUC neither detects the installed version nor establishes equivalence. There is no suffix heuristic.

V21.4.1 review requires exact publication, identified operator, legitimate function, independent lineage, privacy and affirmative current rights. Reviewers establish those facts outside the readers. Each permission is independent. A receipt authenticates aggregate coverage only. Separate trusted row decisions are mandatory and no automatic verified label exists.

## LUC-001 input policy

Preserve physical order and every duplicate rank or domain. Later grouping requires its own policy. Report one rejection per line in this precedence order.

1. Reject payloads over 1024 bytes excluding LF or CRLF. Drain the remainder in bounded reads.
2. Reject empty or ASCII whitespace-only lines.
3. Require exactly one comma. No CSV quoting, escaping or multiline fields.
4. Require canonical unsigned decimal ranks 1 through 1,000,000 for this snapshot profile. Reject leading zeros and surrounding whitespace.
5. Lowercase ASCII domains without trimming. Require 2 or more labels of 1–63 letters, digits or hyphens, no leading or trailing hyphens, at most 253 bytes total and an alphabetic final label. Reject trailing dots. Reject both Unicode and xn-- labels until an IDNA policy is selected. This checks syntax only and performs no DNS or public suffix lookup.

The caller supplies stable IDs. The reader rejects common moving aliases (latest, current, today, default) but cannot authenticate a snapshot offline.

## LUC-008 through LUC-010

Store a sealed aggregate per artifact. Avoid a persistent per-row index because the current workflow has no authorized row-level output. Use keyed canonical identities for bounded in-memory deduplication. Charge unkeyable rows individually so malformed data cannot bypass the distinct budget. Preserve rank extrema only where the reader provides rank.

Use whole-snapshot retry under a single SQLite write lock. This trades concurrent availability for simple recovery and keeps incomplete counts invisible. Require identical replay for a given dataset ID. Keep the local integrity key independent of any future admission verifier.

Keep operational output to fixed messages and numeric aggregates. The CLI accepts no plugin, checker, receipt, eligibility field or output path. Handle redirected output as private data.
