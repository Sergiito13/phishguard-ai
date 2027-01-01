"""Read bounded V31 process-local snapshots offline; no service imports or I/O beyond explicit files and stdout."""
import json
import sys
from pathlib import Path

MAX_COUNTER = (1 << 63) - 1
MAX_BYTES = 64 * 1024
ROUTES = ("analyze", "health", "readiness")
OUTCOMES = ("2xx", "413", "422", "4xx_other", "503", "5xx_other", "other",
            "cancelled", "disconnected", "incomplete", "exception")
BOUNDS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)
CAPACITY_COUNTERS = ("admitted", "completed", "failed", "saturated",
                     "cancelled_before_start", "latency_ns_total", "latency_ns_max")
READY_STATES = ("unknown", "unavailable", "preflight_verified", "loaded_verified")


class InvalidSnapshot(ValueError):
    """Fixed diagnostic only; never includes input values or filenames."""


def require(condition):
    if not condition:
        raise InvalidSnapshot()


def keys(value, expected):
    require(type(value) is dict and value.keys() == set(expected))


def counter(value):
    require(type(value) is int and 0 <= value <= MAX_COUNTER)


def validate(snapshot):
    keys(snapshot, ("schema_version", "scope", "latency_upper_bounds_ms",
                    "routes", "capacity", "readiness"))
    require(type(snapshot["schema_version"]) is int and snapshot["schema_version"] == 1)
    require(snapshot["scope"] == "process_local")
    bounds = snapshot["latency_upper_bounds_ms"]
    require(type(bounds) is list and all(type(b) is int for b in bounds)
            and tuple(bounds) == BOUNDS)
    require(snapshot["readiness"] in READY_STATES)
    keys(snapshot["routes"], ROUTES)
    for name in ROUTES:
        row = snapshot["routes"][name]
        keys(row, ("observations", "outcomes", "latency_buckets", "latency_ns_total",
                   "latency_ns_max", "counters_saturated"))
        keys(row["outcomes"], OUTCOMES)
        bins = row["latency_buckets"]
        require(type(bins) is list and len(bins) == len(BOUNDS) + 1)
        for value in (row["observations"], row["latency_ns_total"], row["latency_ns_max"],
                      *row["outcomes"].values(), *bins):
            counter(value)
        require(type(row["counters_saturated"]) is bool)
        require(min(MAX_COUNTER, sum(bins)) == row["observations"]
                == min(MAX_COUNTER, sum(row["outcomes"].values())))
        require(row["latency_ns_max"] <= row["latency_ns_total"])
        if not row["counters_saturated"]:
            require(sum(bins) == row["observations"] == sum(row["outcomes"].values()))
            require(row["latency_ns_total"] <= row["observations"] * row["latency_ns_max"])
            require(row["observations"] != 0 or row["latency_ns_max"] == 0)
            validate_latency(bins, row["latency_ns_total"], row["latency_ns_max"])
    cap = snapshot["capacity"]
    keys(cap, ("limit", "active", "peak_active", *CAPACITY_COUNTERS))
    for value in cap.values():
        counter(value)
    require(0 <= cap["active"] <= cap["peak_active"] <= cap["limit"] and cap["limit"] > 0)
    require(cap["completed"] <= cap["admitted"] and cap["latency_ns_max"] <= cap["latency_ns_total"])
    require(cap["failed"] <= cap["completed"] and cap["cancelled_before_start"] <= cap["completed"])
    if not capacity_capped(cap):
        require(cap["admitted"] - cap["completed"] == cap["active"])
        require(cap["failed"] + cap["cancelled_before_start"] <= cap["completed"])
        require(cap["latency_ns_total"] <= cap["completed"] * cap["latency_ns_max"])
    return snapshot


def validate_latency(bins, total_ns, maximum_ns):
    """Check that the total and observed maximum are possible for the fixed bins."""
    occupied = [index for index, count in enumerate(bins) if count]
    if not occupied:
        require(total_ns == maximum_ns == 0)
        return
    minimum_total = maximum_total = 0
    lower_bound = 0
    for index in occupied:
        lower = BOUNDS[index - 1] * 1_000_000 + 1 if index else 0
        upper = min(BOUNDS[index] * 1_000_000, maximum_ns) if index < len(BOUNDS) else maximum_ns
        require(lower <= upper)
        minimum_total += lower * bins[index]
        maximum_total += upper * bins[index]
        lower_bound = lower
    highest = occupied[-1]
    require(highest == len(BOUNDS) or maximum_ns <= BOUNDS[highest] * 1_000_000)
    require(minimum_total + maximum_ns - lower_bound <= total_ns <= maximum_total)


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def invalid_constant(_):
    raise InvalidSnapshot()


def read_snapshot(path):
    # Reject pipes/devices; read one byte beyond the limit to detect truncation.
    require(path.is_file())
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES)
    return validate(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=reject_duplicates,
                               parse_constant=invalid_constant))


def percentile_interval(buckets, percentile):
    total = sum(buckets)
    if not total:
        return None
    target = (percentile * total + 99) // 100
    cumulative = 0
    for index, count in enumerate(buckets):
        cumulative += count
        if cumulative >= target:
            return {"lower_exclusive": BOUNDS[index - 1] if index else None,
                    "upper_inclusive": BOUNDS[index] if index < len(BOUNDS) else None}
    raise InvalidSnapshot()


def route_report(row, *, interval=False):
    capped = row["counters_saturated"]
    count = row["observations"]
    return {
        "observations": count,
        "outcomes": row["outcomes"],
        "counters_saturated": capped,
        "mean_ms": row["latency_ns_total"] / count / 1e6 if count and not capped else None,
        "maximum_ms": (row["latency_ns_max"] / 1e6 if count and not capped and not interval
                       else None),
        "p50_ms_interval": percentile_interval(row["latency_buckets"], 50) if not capped else None,
        "p95_ms_interval": percentile_interval(row["latency_buckets"], 95) if not capped else None,
        "latency_buckets": row["latency_buckets"],
    }


def capacity_capped(cap):
    # Capacity has no explicit saturation flag; a capped value is ambiguous.
    return any(cap[key] == MAX_COUNTER for key in CAPACITY_COUNTERS)


def capacity_report(cap):
    capped = capacity_capped(cap)
    return {**cap, "at_limit": cap["active"] == cap["limit"],
            "possibly_capped": capped,
            "worker_mean_ms": (cap["latency_ns_total"] / cap["completed"] / 1e6
                               if cap["completed"] and not capped else None)}


def snapshot_report(snapshot):
    return {"routes": {name: route_report(snapshot["routes"][name]) for name in ROUTES},
            "capacity": capacity_report(snapshot["capacity"]),
            "readiness": snapshot["readiness"]}


def regressed(before, after):
    cap1, cap2 = before["capacity"], after["capacity"]
    if cap1["limit"] != cap2["limit"] or any(
        cap2[k] < cap1[k] for k in ("peak_active", *CAPACITY_COUNTERS)
    ):
        return True
    for name in ROUTES:
        first, second = before["routes"][name], after["routes"][name]
        if first["counters_saturated"] and not second["counters_saturated"]:
            return True
        if any(second[k] < first[k] for k in ("observations", "latency_ns_total", "latency_ns_max")):
            return True
        if any(second["outcomes"][k] < first["outcomes"][k] for k in OUTCOMES):
            return True
        if any(b < a for a, b in zip(first["latency_buckets"], second["latency_buckets"])):
            return True
    return False


def compare(before, after):
    if regressed(before, after):
        return {"status": "counter_regression_or_reset"}
    routes = {}
    for name in ROUTES:
        first, second = before["routes"][name], after["routes"][name]
        if first["counters_saturated"] or second["counters_saturated"]:
            routes[name] = {"status": "saturated"}
            continue
        row = {
            "observations": second["observations"] - first["observations"],
            "outcomes": {k: second["outcomes"][k] - first["outcomes"][k] for k in OUTCOMES},
            "latency_ns_total": second["latency_ns_total"] - first["latency_ns_total"],
            "latency_buckets": [b-a for a, b in zip(first["latency_buckets"], second["latency_buckets"])],
            "latency_ns_max": None, "counters_saturated": False,
        }
        routes[name] = route_report(row, interval=True)
    cap1, cap2 = before["capacity"], after["capacity"]
    if capacity_capped(cap1) or capacity_capped(cap2):
        capacity = {"status": "saturated"}
    else:
        capacity = {key: cap2[key] - cap1[key] for key in CAPACITY_COUNTERS
                    if key != "latency_ns_max"}
        capacity["active_before"] = cap1["active"]
        capacity["active_after"] = cap2["active"]
        capacity["at_limit_after"] = cap2["active"] == cap2["limit"]
        capacity["worker_mean_ms"] = (capacity["latency_ns_total"] / capacity["completed"] / 1e6
                                      if capacity["completed"] else None)
    return {"status": "operator_asserted_same_process", "routes": routes,
            "capacity": capacity, "readiness_transition": [before["readiness"], after["readiness"]]}


def build_report(snapshots, same_process):
    comparison = {"status": "not_requested"}
    if len(snapshots) == 2:
        comparison = compare(*snapshots) if same_process else {"status": "independent_snapshots"}
    return {
        "report_schema_version": 1, "scope": "process_local",
        "latency_upper_bounds_ms": BOUNDS,
        "limitations": [
            "ASGI terminal observations, not end-to-end client latency or network delivery.",
            "Capacity counts Futures separately; HTTP 503 does not imply capacity rejection.",
            "Readiness is last model integrity state, not a current probe or prediction guarantee.",
            "Components are sampled independently; no uptime, SLA, or model accuracy inference.",
            "V31 has no process identity; even monotonic counters cannot prove continuity.",
            "Percentiles are nearest-rank bucket intervals, not exact values; null means unavailable or open bound.",
        ],
        "snapshots": [snapshot_report(s) for s in snapshots], "comparison": comparison,
    }


USAGE = "Usage: python -B -E -S operational_report.py [--same-process] FIRST.json [SECOND.json]"


def main(args):
    if args in (["--help"], ["-h"]):
        print(USAGE)
        return 0
    same_process = bool(args and args[0] == "--same-process")
    paths = args[1:] if same_process else args
    if len(paths) not in (1, 2) or (same_process and len(paths) != 2) or any(
        p.startswith("-") for p in paths
    ):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        snapshots = [read_snapshot(Path(path)) for path in paths]
        report = build_report(snapshots, same_process)
    except (OSError, ValueError, TypeError, RecursionError):
        print("Invalid or unreadable V31 snapshot.", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
