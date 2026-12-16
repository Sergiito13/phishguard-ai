import unittest
from dataclasses import replace, FrozenInstanceError
from datetime import datetime, timedelta, timezone

from legitimate_url_collector.evidence import Evidence, Finding, Permissions, Purpose, State, review

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
YES = Finding("opaque_42", NOW, NOW + timedelta(days=1), True)
KEY = "a"*64
FULL = Evidence(KEY, YES, YES, YES, YES, YES, Permissions(YES, YES))


class EvidenceTests(unittest.TestCase):
    def test_scopes(self):
        for purpose in Purpose:
            expected = State.READY if purpose in (Purpose.ACCESS, Purpose.EVALUATION) else State.PENDING
            self.assertIs(review(FULL, KEY, purpose, NOW).state, expected)
        for name in ("publication", "operator", "function", "independent_lineage", "privacy"):
            for value, expected in ((None, State.PENDING), (replace(YES, affirmed=False), State.EXCLUDED)):
                result = review(replace(FULL, **{name: value}), KEY, Purpose.EVALUATION, NOW)
                self.assertIs(result.state, expected)
                self.assertIn(name, result.missing + result.denied)

    def test_context(self):
        for key, now in ((KEY, YES.expires), (KEY, NOW - timedelta(seconds=1)),
                         ("b"*64, NOW), (KEY, NOW.replace(tzinfo=None))):
            self.assertIs(review(FULL, key, Purpose.EVALUATION, now).state, State.PENDING)
        with self.assertRaises(FrozenInstanceError):
            FULL.operator = None
        self.assertNotIn("opaque", repr(FULL) + repr(YES))
        for ref in ("https://secret.example", "secret\n", ""):
            with self.assertRaises(ValueError) as error:
                replace(YES, reference=ref)
            self.assertNotIn("secret", str(error.exception))
