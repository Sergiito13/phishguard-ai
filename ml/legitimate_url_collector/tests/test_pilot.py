import json
import unittest
from dataclasses import replace
from itertools import permutations, repeat

from legitimate_url_collector.evidence import State
from legitimate_url_collector.pilot import Category, PilotRecord, summarize


BASE = PilotRecord("a" * 64, Category.EDUCATION, "b" * 64, "c" * 64, State.READY)


class PilotTests(unittest.TestCase):
    def test_exact_sector_values(self):
        self.assertEqual({key.value for key in Category}, {
            "entertainment", "video", "news", "sports", "ecommerce", "technology",
            "education", "technical_documentation", "travel", "restaurants",
            "digital_services", "government", "unknown",
        })

    def test_json_roundtrip_contains_only_counts(self):
        payload = summarize([BASE, BASE]).to_dict()
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded), payload)
        self.assertEqual(payload, {
            "rows": 2, "unique_canonical": 1, "duplicate_rows": 1,
            "distinct_sources": 1, "distinct_groups": 1, "unknown_group_rows": 0,
            "by_category": {key.value: int(key is Category.EDUCATION) for key in Category},
            "by_state": {"ready_for_review": 1, "pending": 0, "excluded": 0},
            "max_unique_per_group": 1,
        })
        for token in (BASE.source, BASE.canonical_digest, BASE.group):
            self.assertNotIn(token, encoded)

    def test_empty_and_closed_counts(self):
        result = summarize(iter(()))
        self.assertEqual(len(Category), 13)
        self.assertEqual(result.by_category, dict.fromkeys(Category, 0))
        self.assertEqual(result.by_state, dict.fromkeys(State, 0))
        self.assertEqual(result.rows, 0)
        self.assertEqual(result.max_unique_per_group, 0)

    def test_sources_and_unknown_rows_include_repeats(self):
        second = replace(BASE, canonical_digest="d" * 64, state=State.PENDING)
        third = replace(BASE, canonical_digest="e" * 64, group=None, state=State.EXCLUDED)
        fourth = replace(BASE, canonical_digest="1" * 64, group="2" * 64)
        rows = [BASE, replace(BASE, source="f" * 64), second, third, third, fourth]
        result = summarize(iter(rows))
        self.assertEqual(result, summarize(reversed(rows)))
        self.assertEqual((result.rows, result.unique_canonical, result.duplicate_rows), (6, 4, 2))
        self.assertEqual((result.distinct_sources, result.distinct_groups), (2, 2))
        self.assertEqual((result.unknown_group_rows, result.max_unique_per_group), (2, 2))
        self.assertEqual(result.by_category[Category.EDUCATION], 4)
        self.assertEqual(result.by_state, {State.READY: 2, State.PENDING: 1, State.EXCLUDED: 1})
        self.assertEqual(summarize([third]).max_unique_per_group, 0)

    def test_mixed_categories_never_promote(self):
        for other in (Category.TECHNICAL_DOCUMENTATION, Category.UNKNOWN):
            rows = [BASE, replace(BASE, category=other), replace(BASE, source="f" * 64)]
            expected = summarize(rows)
            self.assertEqual(expected.by_category[Category.UNKNOWN], 1)
            self.assertEqual(sum(expected.by_category.values()), 1)
            for order in permutations(rows):
                self.assertEqual(summarize(order), expected)

    def test_ready_without_group_rejects_entire_batch(self):
        invalid = replace(BASE, canonical_digest="d" * 64, group=None)
        for rows in ([invalid], [BASE, invalid], [invalid, BASE]):
            with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
                summarize(iter(rows))

    def test_known_ready_and_unknown_pending_or_excluded(self):
        result = summarize([
            BASE,
            replace(BASE, canonical_digest="d" * 64, group=None, state=State.PENDING),
            replace(BASE, canonical_digest="e" * 64, group=None, state=State.EXCLUDED),
        ])
        self.assertEqual(result.by_state, {State.READY: 1, State.PENDING: 1, State.EXCLUDED: 1})
        self.assertEqual((result.rows, result.unknown_group_rows, result.distinct_groups), (3, 2, 1))

    def test_conflicts_abort_both_orders(self):
        pending = replace(BASE, state=State.PENDING)
        for order in permutations([pending, replace(pending, group=None)]):
            with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
                summarize(order)
        for other in (replace(BASE, group="d" * 64),
                      replace(BASE, state=State.PENDING)):
            for order in permutations([BASE, other]):
                with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
                    summarize(order)

    def test_bounds_and_early_abort(self):
        for limit in (True, False, 1.0, "1", None, 0, -1, 100_001):
            with self.assertRaises(ValueError):
                summarize([], limit=limit)
        self.assertEqual(summarize(repeat(BASE, 10_000)).rows, 10_000)
        with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
            summarize(repeat(BASE, 10_001))
        self.assertEqual(summarize([BASE], limit=100_000).rows, 1)
        stream = iter([BASE] * 3)
        with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
            summarize(stream, limit=1)
        self.assertIs(next(stream), BASE)

    def test_private_and_strict(self):
        class Text(str):
            pass

        raw = "https://synthetic.invalid/path"
        invalid = [None, {}, (BASE,), replace(BASE, category="education"),
                   replace(BASE, state=State.READY.value), replace(BASE, source=None)]
        for field in ("source", "canonical_digest", "group"):
            for value in (raw, "synthetic.invalid", True, b"a" * 64, "A" * 64,
                          "a" * 63, "a" * 65, "g" * 64, Text("a" * 64)):
                invalid.append(replace(BASE, **{field: value}))
        for item in invalid:
            with self.assertRaisesRegex(ValueError, "^invalid pilot batch$"):
                summarize([BASE, item])
        for token in (BASE.source, BASE.canonical_digest, BASE.group):
            self.assertNotIn(token, repr(BASE))
            self.assertNotIn(token, repr(summarize([BASE])))
