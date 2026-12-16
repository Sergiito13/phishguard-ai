# Architecture

## Foundation

`__init__.py` exposes the version. `__main__.py` delegates to `cli.main`, also the installed console target. Argument errors omit user input. LUC-001 through LUC-004 supply local readers. operations.py binds declarations to readers. persistence.py owns the private SQLite ledger. No live checker is connected.

## Local input and provenance

The Tranco reader in tranco.py yields shared generic Row values from inventory.py. Each pairs immutable source claims and a physical line number with a parsed observation or a rejection code. Malformed lines yield rejects and reading continues. Stream failures abort iteration. Keep partial results out of release workflows. The optional count_rows consumer retains only counters.

The shared local.py controls bind each new reader to a declared format and opaque dataset and purpose references. Lines stream independently. Arrays and sitemap documents are bounded in memory. Document failures raise InputError before any rows escape. Row.line identifies an ordinal for those two formats. See README.md for limits.

One import holds a BEGIN IMMEDIATE transaction through bounded consumption, EOF, sealing and commit. Streaming readers retain one row at a time plus an in-memory set of keyed canonical identities. Array and XML readers keep their existing document bounds. Gzip uses absolute compressed and expanded caps without a ratio heuristic. No links are followed. A fatal error rolls back. SQLite rollback journals recover interrupted writes. Concurrent writers and reports wait up to one second for the lock before failing.

The CLI cannot supply independent evidence, authenticated coverage or a bound row checker. It stops at State.PENDING and never constructs synthetic admission requests. Domains remain domains. A future release workflow needs separately authorized row provenance and fresh rights and admission checks.

## Eligibility and admission

Keep original observations separate from versioned URL keys and domain groups. Require compatible PhishGuard grouping rules before comparison. Presence alone never proves legitimacy. Check rights for the intended use and require affirmative legitimacy evidence.

Use closed statuses. Observations start pending. Only verified checks may admit them. Explicit denials reject them. Missing or uncertain evidence blocks them. Reject unknown status values.

The trusted host supplies a pre-existing aggregate receipt and an independent synchronous record checker. Verify its authenticity, supported schema and policy, exact batch digest, domain grouping version, current evidence and complete coverage of all 13 protected inventories. Require an unambiguous pass for the entire bound batch. Missing, stale, inconsistent or partial results block release. Never infer individual passes from mixed totals or copy private reference inventories into Git.

### Trusted boundary for LUC-007

The host owns the verification key, current UTC clock, reviewer inputs and live SHA-256 bindings for protected, candidates, protocol, grouping and rights. Compute these independently in the trusted local cross context. Never copy expected bindings from a receipt. The candidates binding covers the entire batch. The rights binding must cover the current evidence and purpose. The grouping fingerprint must identify the calibrated policy, suffix data and configuration.

admission.assess accepts UTF-8 bytes up to 16 KiB. It rejects duplicate keys, requires the closed v21.2.5-receipt-v1 schema and checks lowercase hex HMAC-SHA256 with constant-time comparison over sorted compact ASCII JSON without mac. Times require UTC seconds (Z), age zero through 24 hours inclusive. All 13 entries must exist. Blocked or unknown coverage prevents checking. Group quarantine permits a collision exclusion. A clear result requires the trusted per-record checker to attest every exact scope using quarantine, in the same bound decision. This is not exact-key coverage.

Only the trusted host may inject the checker. It must authenticate the record result against its own current inventory, validate membership and the complete Request, and return Decision with that same request and two explicit booleans. Request binds the opaque ID, exact UTF-8 SHA-256, canonical and group hashes, evidence snapshot hash, purpose, all live bindings and receipt MAC. The snapshot hashes sorted compact ASCII JSON of dataclass fields with ISO datetime strings. No raw rows cross this boundary. A callback echoing the request without checking it provides no authentication. Never accept a callback from a source or deserialize a claimed decision as trusted. Missing integration stays pending. READY means ready for human review only.

## Storage and recovery

Schema 1 uses the LUC1 application ID, an owner proof, foreign keys and one manifest per keyed dataset ID. The protocol binds provisional processing v1 and the receipt schema identifier. Bump the protocol when counting semantics change. The manifest contains format, protocol, byte length, keyed digest of the consumed bytes (compressed for gzip), keyed binding of all parsed declaration fields and aggregate decisions. Domain-separated HMAC-SHA256 tags use a random 32-byte local key outside SQLite. The seal covers the source token and deterministic manifest JSON. Reports verify seals before returning totals. No raw fields, row hashes, paths, dates, claims, receipts or protected inventory values are persisted in the ledger.

This detects mismatched replay and changed manifests. It cannot verify the historical origin, authorization, truth or completeness of a snapshot, reconstruct per-row lineage, detect deleted manifests or prevent rollback of a whole store. A party controlling the key can forge entries. Counts are readable and small groups may be sensitive. The store is neither encrypted nor a remote trust anchor.

Use a dedicated preprotected directory. Absolute regular-file and component checks reject links, Windows reparse points, UNC paths and non-fixed Windows drives. The application rejects unrelated SQLite headers and unexpected schema or directory entries. These checks assume trusted directories and stable files. They cannot detect every remote mount or defend against concurrent filesystem replacement by a privileged or same-user actor. No automatic migration or repair is performed.
