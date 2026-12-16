# Architecture

## Foundation

`__init__.py` exposes the version. `__main__.py` delegates to `cli.main`, also the installed console target. Argument errors omit user input. The following design applies to future phases.

## Local input and provenance

Select a streaming reader by declared format. Each reader consumes a local stream and yields observations with immutable provenance. Record the exact source, snapshot, artifact digest, record position and applicable rights evidence, including permitted use and expiry. Preserve all source links when keys deduplicate. A domain observation cannot establish an observed URL.

Bound input bytes, expanded bytes, compression ratio, record count, record size and XML depth. Enforce limits during streaming. Reject unsafe XML declarations, DTDs, entity expansion and external resolution. Never follow sitemap links. Fail the import on malformed or truncated input or exceeded limits.

## Eligibility and admission

Keep original observations separate from versioned URL keys and domain groups. Require compatible PhishGuard grouping rules before comparison. Presence alone never proves legitimacy. Check rights for the intended use and require affirmative legitimacy evidence.

Use closed statuses. Observations start pending. Only verified checks may admit them. Explicit denials reject them. Missing or uncertain evidence blocks them. Reject unknown status values.

A narrow optional adapter requests a versioned aggregate admission receipt from shared PhishGuard logic. Verify its authenticity, supported schema and policy, exact batch digest, domain grouping version, current evidence and complete coverage of all 13 protected inventories. Require an unambiguous pass for the entire bound batch. Missing, stale, inconsistent or partial results block release. Never infer individual passes from mixed totals or copy private reference inventories into Git.

## Storage and release

Commit SQLite batches with their checkpoints atomically. Roll back interrupted work and resume idempotently only against the same source digest and processing versions. Keep raw sensitive URLs out of logs, errors and reports. Use counts and opaque record identifiers. Export only on explicit request after rechecking current rights and admission evidence for the exact output. Publish completed output atomically.
