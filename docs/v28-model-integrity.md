# V28 — serving model integrity

Scope: serving reliability, not a model change. The normal tracked `ml/models/hgb_baseline.joblib` is distinct from the private historical E0 estimator. Neither artifact, threshold, features, training data, V26, nor deployment configuration changed.

## Reviewed trust pin

The routine package already present on `develop` at `c62afcd035e1dcbba67b2d4a316e78aa169abf36` was verified without unpickling:

- Git blob `e65ff61b60169df37ebc1c8ba4e7c4d4d241e512` matches the local tracked file.
- Size 112,422 bytes, SHA-256 `8e105680d2962f5eb6fd998a857126404e5831fae5f2c885bf8cced9fbc1a608`. The compressed metadata was examined without executing the serialized model; version `0.1.0-experimental` and sklearn `1.9.1` match the existing serving metadata and locked CI runtime.
- The versioned immutable manifest in `backend/app/services/model_integrity.py` pins these exact bytes, model/schema version, dependency version, 20 feature names in order, estimator class, cutoff and calibration flag. No automatic pin generation or environment override. A future artifact/compatible runtime change requires a separately reviewed manifest update, not merely replacing a file. The serving check deliberately refuses an sklearn version other than the verified `1.9.1`; there is no claimed cross-version pickle compatibility.

## Reliability behavior

At ASGI startup, the preflight verifies manifest schema, feature order, package distribution version, bounded file size and SHA-256 without deserialization. A failure is logged generically. `/api/v1/health` remains a liveness endpoint (200 while the API is alive), **not model readiness**. The preflight does not certify internal fitted-model metadata; that is checked before any cold load may enter the cache or make a prediction.

The lazy verified loader checks the same immutable manifest again and passes only the exact verified byte buffer to `joblib.load`, preventing file replacement between the check and deserialization. It checks the imported runtime version, rejects sklearn compatibility warnings, verifies package name/version, complete feature list/order, threshold and calibration, estimator type and predict method, numeric class order `[0,1]`, feature count and any declared estimator feature names. Invalid, missing, truncated, corrupt, or incompatible packages fail closed with the existing generic **503** `Machine Learning model is unavailable.` No score or verdict is emitted, no private paths, URL or parse exception details are logged. Valid but malformed URL requests still use V27 validation. The V27 successful cold-load lock and cache remain; failures are not cached, so restoring the exact pinned file permits recovery. An already-loaded verified in-memory model is not replaced on disk changes; subsequent cold loads recheck it. No hot swap or continual disk scanning.

This digest is an integrity pin relative to trusted source code, not a cryptographic signature, provenance proof of live production, protection when both manifest and code are compromised, an arbitrary-pickle sandbox, or an accuracy guarantee. Existing CLI research loader semantics are unchanged and are not the serving path. The historical opt-in V24 private E0 wrapper lab is separate and must use its recorded historical revision; its different bytes are not authorized by this serving pin. Do not copy E0 into the routine slot or edit this pin to bypass the gate.

## Validation — Windows local

Four initial synthetic regressions failed on the previous API: arbitrary bytes reached the intercepted deserializer, wrong version and a string calibration flag produced 200, and incompatible feature order returned 422 instead of model-unavailable 503. All corrected.

- **102/102 backend tests**, including 29 new V28 cases and the earlier V24/V27 contracts. Verified fixture, bad metadata/estimator shape/class order, schema/runtime mismatch, corruption/missing/truncation/extension, version warning, exact buffer substitution, no deserializer for unverified bytes, failure privacy, startup/liveness, recovery and no failed cache entry. CI includes an explicit preflight test for the tracked pin that does not deserialize it.
- **19/19 cross-client tests** from real offline FastAPI response envelopes to React and an existing extension source checkout. The integrity rejection remains a generic 503, not a verdict.
- One separately authorized metadata-only load of the reviewed public package after explicit SHA/Git verification: actual `0.1.0-experimental`, sklearn `1.9.1`, 20 features in order, estimator type and class order match. No inference/prediction. This individual local measurement was 1.378 ms preflight, 817.01 ms verified load (includes runtime/import work) and 176.92 MiB process lifetime peak working set. Not a production performance benchmark. File hash and blob remained unchanged afterwards.
- No model data, private artifacts, secrets or production configuration changes. Full project CI still required on the published exact head before integration.

Run from `backend` in the existing matching Python environment: `python -B -m pytest -p no:cacheprovider -q tests`. From repository root, set `PHISHGUARD_PYTHON` to local Python executable and optional `PHISHGUARD_EXTENSION_DIR` to an authorized extension checkout, then `node --test frontend/tests/v24-cross-client-contract.test.mjs`. The normal suite uses synthetic known fixtures plus a no-deserialization pin check; no network or new training is required.
