# Offline defensive contract tests

These regression tests add no production code. They exercise the ASGI analysis interface with a synthetic model and the real web analysis module with a stubbed fetch, using only inert fixtures. They check a 503 recovery, failure responses without classification, and preservation of valid responses. The health endpoint establishes liveness, not model readiness. An in-process timeout test does not measure network latency; real browser, network and model validation are outside this change.

Run backend tests from `backend` with `python -B -m pytest -p no:cacheprovider -q tests`. Run web contracts from the repository root with `node --test frontend/tests/v22-defensive-contract.test.mjs` (Node 22+ with TypeScript stripping available). Run the data-independent separation fixture with `python -I -B ml/tests/test_v22_independent_evaluation_fixture.py`.
