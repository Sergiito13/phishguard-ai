# V35 — Offline group-sensitivity diagnostic

V35 adds an **operator-only one-case diagnostic**, separate from the serving
API and from V34's future evaluation protocol. It helps triage a suspected
false positive but cannot establish that a case is a false positive without
independent adjudication. It changes no model, threshold, features, training,
datasets, production service, frontend, CI configuration or dependencies.

## Use

Run from `backend`, using the existing trusted serving Python runtime:

    python -B detection_explainability.py smoke

This executes three fixed, unlabeled, reserved example strings with the
ordinary, integrity-pinned serving package. It reports completion counts,
**not accuracy**, individual verdicts or scores.

For an explicitly permitted individual case, pass exactly one UTF-8 URL
of at most 2,048 characters through stdin (optional final LF/CRLF):

    python -B detection_explainability.py inspect --approved-case

For example, a **synthetic** case in PowerShell:

    'https://example.net/sample' | python -B detection_explainability.py inspect --approved-case

For a private real case, use a private one-line input stream; do not put the
URL in command arguments, shell history, repository files or shared logs.
The program does not save input or output. The acknowledgement is an
operator attestation, not a credential or authentication mechanism. Run
only on an authorized local operator machine, never expose as a service.
Input is bounded to 8,194 UTF-8 bytes including a possible final newline;
multiple records, credentials, whitespace/control characters, malformed
UTF-8 and structurally invalid URLs fail closed. Use an individual case with
a separately permitted source, never TRAIN/VALIDATION/TEST/E0, protected
V17, V26 or another evaluation bank or any derivation thereof. This CLI
cannot infer a single string's provenance or validate human labels.
V26 remains embargoed (earliest 16 January 2027); V34 has no eligible bank.

## What the report means

The original verdict is computed by the unchanged serving predictor and the
existing model integrity pin (no alternate artifact or unsafe unpickling).
The diagnostic extracts the pinned model's actual features using the same
offline extractor. It partitions them into three broad groups:

- **structure** — overall arrangement and dimensions of URL components.
- **composition** — character composition and distribution.
- **representation** — protocol/address representation.

For each group, hold the other vector entries fixed and substitute that
group from each of three fixed synthetic reserved-string reference vectors.
These are not training examples, learned distributions or suggested URLs.
Only one original serving prediction and ten vector evaluations are needed
per case. Native thread counts are limited to one in the operator process.

The qualitative, **absolute** sensitivity labels are:

- `limited`: none of the reference substitutions shows a material score-space change.
- `reference_dependent`: only some substitutions show a material change.
- `consistent_sensitivity`: all substitutions show a material change.

The internal descriptive materiality band is fixed by the protocol; it is
not the serving decision threshold, probability, significance or confidence.
The report includes neither direction, score differences, individual feature
values, alternative verdicts, a ranking, URL/hash of the URL nor suggestions
for changing a URL. Mixed vector inputs may be out of distribution or
unrealizable. Groups interact; effects are nonadditive. Limited sensitivity
does not establish that a group is irrelevant, including where reference
values match the original. This is neither a causal attribution nor an
explanation of the actual model's reasoning in terms of security evidence.
The model is lexical only, experimental and uncalibrated. A not-flagged
verdict does not prove safety. False positives still need independent review;
do not use this diagnostic to tune URLs, declare accuracy, or alter thresholds.

JSON reports contain a fixed protocol, pinned model SHA-256, uncalibrated
flag, serving verdict, three qualitative labels and a fixed interpretation
note. No URL, credentials, paths, feature values or exact scores are emitted.
Unexpected argument/input/model failures return a single fixed message and
exit status 2; third-party text from the isolated CLI is suppressed.
Treat reports as private despite data minimization. No HTTP, DNS, datasets,
retraining, background work or network service is needed.

## Verify

    python -B -m pytest -p no:cacheprovider -q tests/test_v35_detection_explainability.py

Tests cover exact group partition, size/format rejection, redaction including
unexpected errors, grouped sensitivity/reference dependence on synthetic
vectors, bad numerical output, one extraction per vector, offline smoke
and actual pinned-model serving verdict consistency on an unlabeled example.
No historical or protected bank is opened or scored.
