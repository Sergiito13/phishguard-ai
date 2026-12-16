# LUC-012 release readiness

**Hold at 0.8.1.** Each stage requires all earlier gates. Record the candidate
commit, run links, test results and dated reviewer decisions before advancing.
Keep evidence aggregate-only. No stage authorizes data use or deployment.

| Stage | Required evidence | Status |
| --- | --- | --- |
| 0.9.0 | Review an authorized, diverse pilot against the [pilot sampling plan](pilot-sampling-plan.md). Record sector gaps, source breadth, repeats, unknown groups and concentration. Verify candidate tests, installed CLI and cross-platform CI. | Open. The [two examples and CNCF aggregate](pilot-validation.md) do not establish representativeness. |
| 1.0.0-rc.1 | Freeze the candidate. Independently review trusted host integration, grouping parity, rights, checker coverage and disclosure controls. Repeat tests, installed roundtrip and Ubuntu/Windows CI on that commit. | Open. Independent rollout review and candidate verification remain outstanding. |
| 1.0.0 stable | Resolve review findings, repeat affected checks after changes and obtain a recorded independent go/no-go decision on the final candidate. Integrate only validated LUC changes into develop and tag the verified LUC release under the existing authorization. | Blocked pending prior gates and final sign-off. |

The standalone CLI reports provisional counts only. Supported unique observations
remain pending. Only the trusted host can assess individual records with independent
evidence, current rights, authenticated coverage of all 13 inventories and a bound
checker. READY queues human review. See the [host runbook](developer-runbook.md).

## Evidence at the 0.8.1 checkpoint

Local HEAD was `1ecec216`. The [active LUC-only workflow](../../../.github/workflows/luc-ci.yml)
passed on the docs-only GitHub mirror `40ead268` in
[push 49770200433](https://github.com/Sergiito13/phishguard-ai/actions/runs/49770200433)
and [PR 49770209806](https://github.com/Sergiito13/phishguard-ai/actions/runs/49770209806).
The 65 passing local tests and offline Windows installed-wheel roundtrip were
verified on the preceding 0.8.1 code. They do not establish a separate installation
of `40ead268` or validate a future candidate.

## Reproduce the offline installed CLI check

Use Python 3.11+ with pip, setuptools >=64 and wheel already available locally.
From a clean disposable copy of the package directory, run
`python -m pip wheel --no-index --no-deps --no-build-isolation -w dist .`.
In a fresh virtual environment install the resulting wheel with
`python -m pip install --no-index --no-deps <wheel-path>`.

Leave the source tree, clear PYTHONPATH and invoke the environment's
`legitimate-url-collector` executable. Check `--help` and `--version` against
the candidate. For a full roundtrip the ledger requires a private empty store
outside all checkouts. If unavailable, record the roundtrip as unverified.
Use only the [synthetic README example](../README.md#local-workflow), replacing
`python -m legitimate_url_collector` with the installed command. Run init,
import, identical import, report and export. Expect zero exit codes, one row,
one pending and zero rejects in both summaries after replay.
