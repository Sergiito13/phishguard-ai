"""In-memory pilot diagnostics only. No statistical representativeness or admission."""
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import Enum

from .evidence import State
from .processing import is_digest


class Category(Enum):
    ENTERTAINMENT = "entertainment"
    VIDEO = "video"
    NEWS = "news"
    SPORTS = "sports"
    ECOMMERCE = "ecommerce"
    TECHNOLOGY = "technology"
    EDUCATION = "education"
    TECHNICAL_DOCUMENTATION = "technical_documentation"
    TRAVEL = "travel"
    RESTAURANTS = "restaurants"
    DIGITAL_SERVICES = "digital_services"
    GOVERNMENT = "government"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True, repr=False)
class PilotRecord:
    source: str
    category: Category
    canonical_digest: str
    group: str | None
    state: State


@dataclass(frozen=True, slots=True)
class Summary:
    rows: int
    unique_canonical: int
    duplicate_rows: int
    distinct_sources: int
    distinct_groups: int
    unknown_group_rows: int
    by_category: dict[Category, int]
    by_state: dict[State, int]
    max_unique_per_group: int

    def to_dict(self) -> dict[str, int | dict[str, int]]:
        """Return JSON-native aggregate counts only."""
        return {
            "rows": self.rows,
            "unique_canonical": self.unique_canonical,
            "duplicate_rows": self.duplicate_rows,
            "distinct_sources": self.distinct_sources,
            "distinct_groups": self.distinct_groups,
            "unknown_group_rows": self.unknown_group_rows,
            "by_category": {key.value: count for key, count in self.by_category.items()},
            "by_state": {key.value: count for key, count in self.by_state.items()},
            "max_unique_per_group": self.max_unique_per_group,
        }


def _batch(records: Iterable[PilotRecord], limit: int):
    if type(limit) is not int or not 1 <= limit <= 100_000:
        raise ValueError("invalid pilot limit")

    sources: set[str] = set()
    targets: dict[str, tuple[str | None, State, Category]] = {}
    rows = unknown = 0
    for rows, record in enumerate(records, 1):
        if (rows > limit or type(record) is not PilotRecord
                or not is_digest(record.source) or not is_digest(record.canonical_digest)
                or (record.group is not None and not is_digest(record.group))
                or (record.group is None and record.state is State.READY)
                or type(record.category) is not Category or type(record.state) is not State):
            raise ValueError("invalid pilot batch")

        sources.add(record.source)
        unknown += record.group is None
        key = record.canonical_digest
        category = record.category
        if key in targets:
            group, state, previous = targets[key]
            if group != record.group or state is not record.state:
                raise ValueError("invalid pilot batch")
            if previous is not category:
                category = Category.UNKNOWN
        targets[key] = record.group, record.state, category
    return rows, len(sources), unknown, targets


def summarize(records: Iterable[PilotRecord], *, limit: int = 10_000) -> Summary:
    """Count all source tokens and unknown-group rows, deduplicating other breakdowns."""
    rows, source_count, unknown, targets = _batch(records, limit)
    groups: Counter[str] = Counter()
    categories = dict.fromkeys(Category, 0)
    states = dict.fromkeys(State, 0)
    for group, state, category in targets.values():
        if group is not None:
            groups[group] += 1
        categories[category] += 1
        states[state] += 1
    return Summary(rows, len(targets), rows - len(targets), source_count, len(groups),
                   unknown, categories, states, max(groups.values(), default=0))


@dataclass(frozen=True, slots=True, repr=False)
class Candidate:
    """Frozen origin lineage digest, non-root path flag and manual review decision."""
    record: PilotRecord
    lineage: str
    internal: bool
    approved: bool = False


@dataclass(frozen=True, slots=True)
class Balance:
    selected: int
    by_category: dict[Category, int]
    shortfalls: dict[Category, int]
    total_shortfall: int
    empty_strata: int
    filled_strata: int
    distinct_lineages: int
    lineage_shortfall: int
    largest_lineage: int
    excess_over_half: int
    internal: int
    internal_shortfall: int
    largest_lineage_share: float | None
    internal_share: float | None

    def to_dict(self):
        result = asdict(self)
        for field in ("by_category", "shortfalls"):
            result[field] = {key.value: count for key, count in result[field].items()}
        return result


def balanced_pass(candidates: Iterable[Candidate], *, limit: int = 10_000) -> Balance:
    """Validate the full frame. Later repeats cannot confer approval on the first row."""
    first: dict[str, Candidate] = {}

    def records():
        for item in candidates:
            if (type(item) is not Candidate or type(item.record) is not PilotRecord
                    or not is_digest(item.lineage) or type(item.internal) is not bool
                    or type(item.approved) is not bool):
                raise ValueError("invalid pilot batch")
            yield item.record
            # The batch validator has now checked the canonical key.
            first.setdefault(item.record.canonical_digest, item)

    _, _, _, targets = _batch(records(), limit)
    pools = {category: [] for category in Category if category is not Category.UNKNOWN}
    for key, (group, state, category) in targets.items():
        item = first[key]
        if item.approved and state is State.READY and group is not None and category in pools:
            pools[category].append(item)

    counts = dict.fromkeys(pools, 0)
    used = set()
    lineages: Counter[str] = Counter()
    internal = 0
    for _ in range(3):
        for category, pool in pools.items():
            eligible = (item for item in pool
                        if item.record.group not in used and lineages[item.lineage] < 18)
            # min keeps the earliest frozen row on ties.
            pick = min(eligible, key=lambda x: (lineages[x.lineage], not x.internal), default=None)
            if pick is not None:
                used.add(pick.record.group)
                counts[category] += 1
                lineages[pick.lineage] += 1
                internal += pick.internal

    n = len(used)
    largest = max(lineages.values(), default=0)
    gaps = {category: 3 - count for category, count in counts.items()}
    return Balance(
        selected=n, by_category=counts, shortfalls=gaps, total_shortfall=sum(gaps.values()),
        empty_strata=sum(c == 0 for c in counts.values()),
        filled_strata=sum(c == 3 for c in counts.values()),
        distinct_lineages=len(lineages), lineage_shortfall=max(0, 4 - len(lineages)),
        largest_lineage=largest, excess_over_half=max(0, largest - n // 2),
        internal=internal, internal_shortfall=max(0, (2 * n + 2) // 3 - internal),
        largest_lineage_share=largest / n if n else None,
        internal_share=internal / n if n else None,
    )
