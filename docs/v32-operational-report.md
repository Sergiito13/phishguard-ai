# V32 - offline operational snapshot report

V32 is an operator-only, standard-library Python CLI for the aggregate JSON
objects produced by [V31](v31-operational-metrics.md). It does not import the
service, load the model, send requests, add an HTTP endpoint, install
dependencies, change runtime counting or store results. It reads one or two
explicit local files, each limited to 64 KiB, and prints JSON to stdout.
There is no background job, persistence, network service or model retraining.

## Run locally

From the repository's backend directory, with existing Python 3.12:

    python -B -E -S operational_report.py snapshot.json

The input must contain exactly one UTF-8 V31 JSON object (schema version 1),
not the complete Uvicorn log. If using the opt-in aggregate log, save only
the JSON object after the fixed `PhishGuard metrics: ` message prefix into
a local file. Alternatively an operator already running inside the actual
service process can serialize `operational_snapshot()`. Do not copy access
logs, URLs, request bodies or raw exceptions. Importing the service in an
unrelated process would not inspect a live server.

The output includes each of the three fixed route families:

- Terminal observation count, all 11 distinct V31 outcomes (including
  validation, 503, other 5xx, exceptions, cancellations and disconnects)
  and the 12 fixed latency-bin counts.
- Mean and maximum ASGI elapsed milliseconds where available; p50 and p95
  as nearest-rank **intervals**, not interpolated or exact latency values.
  For example, `{"lower_exclusive": 1, "upper_inclusive": 5}` means
  1 < latency <= 5 ms. The first interval has null lower bound (0 <=
  latency <= 1 ms); the last has null upper bound (latency > 5000 ms).
  No observations or saturated counters mean the derived values are null.
- Capacity counters, configured limit, current and peak active work,
  whether current active equals the limit, rejection count and observed
  worker mean elapsed time. The capacity rejection counter can include
  rejected submissions after closure; it is not proof every rejection was
  due to a full pool. Capacity and ASGI outcomes have different counting
  boundaries. Do not equate 503 with capacity rejection.
- The last model integrity/readiness state (not an assertion that the
  service or prediction is currently healthy). Health/readiness HTTP
  outcomes are separate cumulative observations.

## Compare

Files are evaluated independently by default:

    python -B -E -S operational_report.py earlier.json later.json

No rates or differences are inferred from unrelated snapshots. Explicitly
assert continuity only if you know the files are ordered observations of
the **same process**, with no restart or worker change between them:

    python -B -E -S operational_report.py --same-process earlier.json later.json

A comparison reports increments in outcome/bin/Future counters, mean and
percentile intervals of the new terminal observations, before/after active
capacity gauges, and the two observed readiness states. It deliberately
does not calculate an interval maximum or peak from cumulative maxima.
A transition from unavailable to loaded_verified indicates a later observed
state, not proven sustained recovery; there may be intervening changes.
Zero additional failures means only zero observed increases, not proof of
recovery, uptime or SLA. No time-based request rate is
calculated because V31 does not carry an observation timestamp.

Regressed cumulative values (including per-outcome/bin counts, cumulative
maxima, peak, cap flag, or changed capacity limit) suppress the entire
comparison as counter_regression_or_reset. Lack of regression does not
prove continuity: V31 has no process identity. Saturated route counters
and possibly capped capacity counters suppress their own deltas and
derived latency values; capped totals are retained only as observed fields.
Different subsystems are sampled independently; the report does not treat
them as an atomic measurement or add their counts together.

## Safety and verification

Unsupported schema versions, unexpected fields, wrong types, duplicate
keys, malformed/oversize JSON, impossible counts or inconsistent uncapped
latencies are refused with exit status 2 and a generic message that does
not reproduce record contents or the supplied path. No partial report is
printed if any input is rejected. Successful reports contain only
whitelisted aggregate fields, fixed labels and diagnostic limitations.
No input file is altered or copied automatically. Use local files only;
redirect stdout to a local destination only if you explicitly need a copy.

Tests use synthetic data and exercise the real CLI with the standard
library only, including a snapshot produced by the actual V31 snapshot
function without serving requests or loading a model:

    python -B -m pytest -p no:cacheprovider -q tests/test_v32_operational_report.py

No inference about model quality, URL verdicts, network reachability,
historical uptime or deployment performance is made.

### Local synthetic CLI example

Two synthetic snapshots were written to temporary files and passed to the
actual CLI using `--same-process`. The first had one analyze 503 with
mean 3 ms, p50/p95 interval (1, 5] ms, active work 1/1, one recorded
capacity rejection and last readiness unavailable. The comparison reported
one additional analyze 2xx, zero additional 503/worker rejections,
mean 7 ms, p50/p95 interval (5, 10] ms, interval maximum null, one worker
completion with mean 6 ms, active work 1 -> 0 and last readiness
unavailable -> loaded_verified. The temporary files contained only
synthetic aggregate fields and were removed after the CLI ran. These
are sample inputs and observed report outputs, not real API measurements.
