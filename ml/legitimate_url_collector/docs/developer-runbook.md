# LUC-011 developer runbook

## Synthetic verification

From ml with Python 3.11 or newer, run the focused tests and then discovery.

```sh
python -B -E -S -m unittest discover -s legitimate_url_collector/tests -p test_pilot.py -v
python -B -E -S -m unittest legitimate_url_collector.tests.test_pilot_contract -v
python -B -E -S -m unittest discover -s legitimate_url_collector/tests -v
```

Use synthetic fixtures only. No installation, network, real receipt or inventory is needed.
Check that reversing rows preserves counts and that conflicts and overflow return no partial summary.

The LUC-012 synthetic JSONL-to-summary test verifies contract integration only.
READY means human review only. The test establishes neither rollout sign-off
nor eligibility of actual data.

## Interfaces and boundaries

The 0.8.1 CLI remains provisional. Its processing v1 and SQLite schema 1 have no
pilot fields. Source declarations cannot supply trusted evidence, a checker or an
admission result. See [architecture](../ARCHITECTURE.md).

Only the private offline host calls `pilot.summarize(records, limit=10000)` after
review. Pass one coherent batch and purpose as in-memory `PilotRecord` values.
Use opaque 64-character lowercase hex source and group tokens, a canonical
SHA-256 digest in the same format, a reviewed Category and the existing evidence.State.
Use `None` for an unknown group only with `State.PENDING` or `State.EXCLUDED`.
Use `Category.UNKNOWN` for uncertain sectors.
Token shape cannot establish provenance. Keep the host's mappings private.

Consistent with `admission.assess`, every `State.READY` row requires a known
group. A single violation raises `ValueError("invalid pilot batch")` even in
a one-row batch. No partial summary is returned. A report grants no admission.

Choose the fixed sector key by the reviewed route's primary function.

| Key | Scope |
| --- | --- |
| `entertainment` | Music, games and other leisure content |
| `video` | Video playback and streaming |
| `news` | Journalism and current affairs |
| `sports` | Teams, competitions and scores |
| `ecommerce` | Product listings and online shopping |
| `technology` | Hardware and software product information |
| `education` | Courses, learning materials and academic resources |
| `technical_documentation` | Technical manuals, implementation guides and API references |
| `travel` | Destinations, transport and accommodation |
| `restaurants` | Dining, menus and table reservations |
| `digital_services` | Online tools and hosted applications |
| `government` | Official public information and civic services |
| `unknown` | Unclear, conflicting or unmatched functions |

`Summary.to_dict()` returns JSON-ready aggregate counts. The category and state
maps use string enum values and include zero counts. The export omits source
tokens, canonical digests, group tokens and individual records.

The limit applies to all rows including repeats and must be an integer from 1
through 100,000. Count distinct sources across every row. Count unknown group
rows including repeats, excluding them from group totals and the largest group.
Count each canonical target once for state, category and group size. Mixed
categories become unknown even if one dominates. Conflicting states or groups
(including known versus unknown) invalidate the batch. Resolve upstream and
rerun the whole batch. Never select a favorable subset.

Coverage is descriptive. It establishes neither statistical representativeness
nor admission. Keep even small aggregate cells private pending disclosure review.
The reviewer reads no files, infers no labels and grants no permissions.

## Reuse an existing receipt privately

1. Keep the existing v21.2.5-receipt-v1 bytes, key, bindings, checker and row
   evidence inside the trusted host. Never put them in CLI arguments, source
   files, logs, tickets, test fixtures or reports. Never sign or create a receipt here.
2. Independently recompute live protected, candidates (entire batch), protocol,
   grouping and rights bindings. Check them again after the cross. Discard results
   on drift. Never derive expected values from the receipt.
3. For each record use admission.assess with the existing bytes, host key,
   live bindings, current UTC time, opaque record ID, observation, evidence,
   evaluation or training purpose and independent synchronous checker. Reuse
   requires valid authentication, matching bindings, age 0 through 24 hours
   and complete supported coverage across all 13 inventories on every assessment.
   Missing, stale, blocked or inconsistent coverage prevents release.
4. The checker must independently verify membership and the complete bound
   Request, including exact, canonical, group, purpose and evidence bindings.
   Group quarantine can exclude a collision. It provides no exact-key coverage.
   A clear decision needs explicit verification of every required quarantine
   scope in that same decision. Never infer individual passes from aggregate totals.
   Preserve pending and excluded outcomes. READY only queues human review.

## Before permission or release

Verify authorization before access. Independently establish exact publication,
operator, legitimate function, lineage, privacy and current affirmative rights
for each intended purpose. Check access, private evaluation, private training,
redistribution and model publication separately. Recheck expirations and scope
before reuse. Neither counts nor a receipt can override these checks.

Review missing sectors, unknown groups, repeat rates, source breadth and group
concentration against the sampling plan. Independently validate canonical and
offline private suffix grouping parity, the trusted checker and disclosure
controls. Require an authorized diverse pilot, independent rollout review and
successful Windows and Ubuntu CI before a release decision. The [checkpoint](pilot-validation.md)
covers only two existing examples. The wider pilot remains open.
