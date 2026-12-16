"""Descriptive LUC-011 coverage only. No statistical representativeness or admission."""
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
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


def summarize(records: Iterable[PilotRecord], *, limit: int = 10_000) -> Summary:
    """Count all source tokens and unknown-group rows, deduplicating other breakdowns."""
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

    groups: Counter[str] = Counter()
    categories = dict.fromkeys(Category, 0)
    states = dict.fromkeys(State, 0)
    for group, state, category in targets.values():
        if group is not None:
            groups[group] += 1
        categories[category] += 1
        states[state] += 1
    return Summary(rows, len(targets), rows - len(targets), len(sources), len(groups),
                   unknown, categories, states, max(groups.values(), default=0))
