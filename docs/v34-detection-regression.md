# V34 — Offline detection regression laboratory

This is an operator-only tool for a **separate, explicitly approved regression
bank**. It compares observed classification behavior without training,
recalibrating, changing the threshold, publishing endpoints, visiting URLs or
opening E0/protected TEST. It complements V33's performance measurements.

## Current availability (1 January 2027)

**No eligible new evaluation bank is available.** The original TEST had a
one-shot V15 evaluation; its recorded SHA-256 and completion lock must not be
reused. The V17 CompPhish exploratory mapping has source-claimed labels and
unresolved shared-source lineage; it is not an independent benchmark.
V26's prospective independent pilot remains embargoed until 16 January 2027
UTC (see V22.2 independent evaluation design). That date alone does not grant
access, validate labels or prove independence. No protected files were opened
for V34. The historical aggregate V15 manifest/report and V17 manifest use
different protocols and are **not comparable V34 baselines**.

The original TRAIN and VALIDATION files are development-only, not evaluation
data; use their known exact SHA-256 values from the tracked V16 manifest
(`ml/reports/v16_saved20_path_enrichment_441b0b44b81e_manifest.json`). Their
local bytes matched both recorded digests on 1 January. This gate establishes
separation from those exact development splits, not independence from all
other historical development, operator or feed lineage.

## Operator commands

From backend, using the existing trusted serving runtime:

    python -B detection_regression.py smoke

This runs the real integrity-pinned serving predictor on three fixed reserved
example URL strings without labels. It reports successful contract operations,
**not accuracy**, and does not display any verdicts or scores.

Once a distinct, permitted evaluation bank has been frozen and independently
adjudicated by its custodian, prepare a separate private, UTF-8 CSV with exactly
two columns: `url,label` (0 legitimate, 1 phishing). No source line, score or
label is reproduced in the report. Do not copy private data into the repository.
The bank must contain both classes and have 2–10,000 rows, at most 16 MiB;
URLs must be structurally valid with a resolved group, unique exact strings,
at most 2,048 characters and no control characters. DNS/HTTP are never used.

The private manifest must contain exactly these fields:

    schema_version: 1
    role: approved-regression
    bank_sha256: <64 lowercase hex characters, computed before scoring>
    rows: <actual number>
    provenance: <source and split description, including observation and label provenance>
    approval_ref: <operator/custodian's actual authorization reference>
    label_evidence: <independent adjudication and evidence record reference>
    observed_from: <YYYY-MM-DD, UTC>
    observed_through: <YYYY-MM-DD, UTC>
    development_inventory_complete: true

Save as a JSON object with the correct types. These provenance declarations
are an operator responsibility, not self-verifying evidence. The CLI rejects
dates before 16 January or in the future, malformed/missing declarations,
protected filename patterns and known TEST/V17/development digests. A renamed
or transformed protected dataset is also prohibited by policy: this program
cannot recognize every derivation. Do not run any unidentified or reused bank.

Explicitly pass the approved private paths and exact original TRAIN/VALIDATION:

    python -B detection_regression.py run --manifest path/to/manifest.json --bank path/to/regression.csv --train path/to/train.csv --validation path/to/validation.csv

The tool checks manifest and bank hash/count, recomputes group identity using
the same existing offline public suffix extractor, refuses unresolved groups
and duplicate URL strings, and streams both development splits with bounded size,
exact pinned hashes, row counts, and URL/group disjointness. It does not retain
the large development inventory in RAM. It loads only the pinned serving model
after these checks and verifies training and validation sample counts; no
substitution or deserialization of an arbitrary model is allowed. Each label is
compared with the unmodified serving predictor's actual threshold decision
(`phishing_score >= .5` is applied before score rounding in that predictor).

The operator must separately verify source permissions, label quality, temporal
independence and all other development/lineage inventories. Exact URL/group
disjointness against TRAIN and VALIDATION does not prove broader independence.
Rows are scored sequentially, with one native thread; no background execution.

## Report and comparison

The JSON contains only fixed schema fields, SHA-256 identities (bank, manifest,
model, original TRAIN, original VALIDATION, dependencies), threshold, protocol
and aggregate classification counts/denominators. It has overall, root
(empty or slash path) and non-root-path slices, not arbitrary sensitive
categories. TP/TN/FP/FN are exact counts. Metrics use the appropriate denominator
(precision: predicted positive; recall/FNR: positive; FPR: negative);
each is null below 20 observations, including zero support. Small slices
are descriptive, never proof of generalization or production readiness.

Save successful output to a private file deliberately, then compare:

    python -B detection_regression.py compare baseline.json current.json

Both reports must be strict bounded valid V34 JSON (32 KiB maximum), have the
same bank/manifest/model/development hashes, threshold, protocol and dependency
fingerprint, and identical sample/label denominators per slice. The comparison
returns observed changes in percentage points and both denominators. A decrease
of 2 pp or more in precision/recall, or increase of 2 pp or more in FPR/FNR,
is an advisory degradation flag, not a significance test or CI gate. If either
metric lacks support, its change/flag are null. No incompatible historical
report is coerced into a baseline. No output file is created automatically,
and malformed inputs/errors never echo paths, URLs, source details or row data.

## Verification

    python -B -m pytest -p no:cacheprovider -q tests/test_v34_detection_regression.py

Tests explicitly use fabricated labeled fixtures and a frozen future UTC date
for admissible workflow checks, never real evaluation rows. They exercise
manifest rejection, digest/row/group overlap checks, fixed count/denominator
logic, compatible and incompatible comparisons and invalid CLI redaction.

Local validation on 1 January 2027: the actual trusted ordinary model loaded
with its expected digest, 376,898 training samples and 86,578 validation
samples. Three of three unlabeled reserved-string contract calls completed.
No label-based performance metrics were computed. The backend suite passed
165 tests; after adding one additional protective-path guard, its focused
final V34 suite passed 12 tests. No network or data/model writes were made.
