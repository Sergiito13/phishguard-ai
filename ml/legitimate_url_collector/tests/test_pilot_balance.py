import json
import unittest
from dataclasses import replace

from legitimate_url_collector.evidence import State
from legitimate_url_collector.pilot import Candidate, Category, PilotRecord, balanced_pass
from legitimate_url_collector.processing import digest


STRATA = [Category(name) for name in (
    "entertainment video news sports ecommerce technology education technical_documentation "
    "travel restaurants digital_services government"
).split()]


def candidate(i, sector=0, lineage=0, internal=True, group=None):
    record = PilotRecord(digest(f"source{i}"), STRATA[sector], digest(f"route{i}"),
                         digest(f"group{i if group is None else group}"), State.READY)
    return Candidate(record, digest(f"origin{lineage}"), internal, True)


class BalanceTests(unittest.TestCase):
    def test_full_frame_and_aggregate_output(self):
        rows = [candidate(i, i % 12, i % 4, i < 24) for i in range(36)]
        result = balanced_pass(reversed(rows))
        self.assertEqual(list(result.by_category), STRATA)
        self.assertEqual(result.by_category, dict.fromkeys(STRATA, 3))
        self.assertEqual((result.selected, result.total_shortfall, result.filled_strata,
                          result.empty_strata), (36, 0, 12, 0))
        self.assertEqual((result.distinct_lineages, result.lineage_shortfall,
                          result.largest_lineage, result.excess_over_half), (4, 0, 9, 0))
        self.assertEqual((result.internal, result.internal_shortfall), (24, 0))
        self.assertEqual(result.internal_share, 2 / 3)
        encoded = json.dumps(result.to_dict())
        for item in rows:
            row = item.record
            for token in (row.source, row.group, row.canonical_digest, item.lineage):
                self.assertNotIn(token, encoded + repr(result) + repr(item))

    def test_gates_and_undefined_shares(self):
        item = candidate(0)
        rows = [Candidate(item.record, item.lineage, True), item]
        for i, state in enumerate((State.PENDING, State.EXCLUDED), 1):
            other = candidate(i)
            rows.append(replace(other, record=replace(other.record, state=state, group=None)))
            other = candidate(i + 10)
            rows.append(replace(other, record=replace(other.record, state=state)))
        rows.append(candidate(3))
        rows.append(candidate(3, 1))
        rows.append(candidate(3))
        rows.append(replace(item, record=replace(candidate(4).record, category=Category.UNKNOWN)))
        result = balanced_pass(rows)
        self.assertEqual((result.selected, result.empty_strata, result.total_shortfall,
                          result.lineage_shortfall), (0, 12, 36, 4))
        self.assertIsNone(result.internal_share)
        self.assertIsNone(result.largest_lineage_share)

    def test_rounds_group_exclusion_and_ties(self):
        # First stratum prefers an internal path, then frozen order. Video
        # takes group 2 before entertainment can revisit it in round two.
        rows = [candidate(0, internal=False), candidate(1), candidate(2),
                candidate(3, 1, group=2), candidate(4, 2, group=1),
                candidate(5, 3, group=0)]
        result = balanced_pass(rows)
        self.assertEqual([result.by_category[c] for c in STRATA[:4]], [1, 1, 0, 1])
        self.assertEqual(result.shortfalls[STRATA[0]], 2)

    def test_first_origin_and_least_represented_before_internal(self):
        rows = [candidate(0), candidate(0, lineage=1), candidate(1, 1),
                candidate(2, 1, lineage=1, internal=False), candidate(3, 2, group=1)]
        result = balanced_pass(rows)
        self.assertEqual((result.selected, result.internal, result.distinct_lineages), (3, 2, 2))
        self.assertEqual(result.by_category[STRATA[2]], 1)

    def test_fixed_cap_and_actual_half(self):
        rows = [candidate(i, i % 12, internal=False) for i in range(36)]
        self.assertEqual(balanced_pass(rows).selected, 18)
        result = balanced_pass(rows + [candidate(40, 11, lineage=1, internal=False)])
        self.assertEqual((result.selected, result.largest_lineage, result.excess_over_half,
                          result.lineage_shortfall, result.internal_shortfall), (19, 18, 9, 2, 13))
        self.assertEqual(result.largest_lineage_share, 18 / 19)

    def test_invalid_tail_aborts_even_after_full_supply(self):
        rows = [candidate(i, i % 12, i % 4) for i in range(36)]
        item = replace(rows[0], approved=False)
        for bad in (None, item.record, replace(item, approved=1), replace(item, internal=0),
                    replace(item, lineage="private"), replace(item, record=None),
                    *(replace(item, record=replace(item.record, **change)) for change in (
                        dict(group=None), dict(group=digest("other")), dict(state=State.PENDING),
                        dict(source="private"), dict(category="news")))):
            with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
                balanced_pass([*rows, bad])
        with self.assertRaises(ValueError):
            balanced_pass(rows, limit=35)
