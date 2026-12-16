"""Synthetic in-memory integration through the public collector interfaces."""
import json
import unittest
from datetime import timedelta
from io import BytesIO

from legitimate_url_collector.admission import Decision, assess
from legitimate_url_collector.evidence import Evidence, Finding, Permissions, Purpose, State, review
from legitimate_url_collector.exports import Observation, read_export
from legitimate_url_collector.local import LocalSource
from legitimate_url_collector.pilot import Category, PilotRecord, summarize
from legitimate_url_collector.processing import Provider, digest, normalize
from legitimate_url_collector.tests.test_admission import COVER, KEY, LIVE, NOW, fixture


SOURCE = LocalSource("fixture012", NOW.date(), "ref012", True, "jsonl")
HOSTS = {
    "www.alpha.example": "alpha.example",
    "docs.beta.example": "beta.example",
    "info.gamma.example": "gamma.example",
    "app.delta.example": "delta.example",
}
PROVIDER = Provider("tldextract==5.4.0/offline/private", LIVE["grouping"], HOSTS.__getitem__)
SCOPES = COVER | {"private_v19_overlay": "group_quarantine", "manual": "group_quarantine"}

# Independent synthetic inventories. The protected sibling shares only a group.
PROTECTED = {digest("https://other.beta.example/archive"): digest("beta.example")}
OPPOSITE = {digest("https://other.example/item")}
VERIFIED = {
    digest("alpha.example"): ("private_v19_overlay", "manual"),
    digest("beta.example"): ("private_v19_overlay", "manual"),
    digest("gamma.example"): ("private_v19_overlay", "manual"),
    digest("delta.example"): ("private_v19_overlay",),
}


class PilotContractTests(unittest.TestCase):
    def batch(self, coverage, expected, counts):
        receipt = fixture(coverage=coverage)
        urls = [f"https://{host.upper()}:443/item" for host in HOSTS]
        stream = BytesIO(b"".join(json.dumps({"url": url}).encode() + b"\n" for url in urls))
        records, calls = [], []
        sensitive = [SOURCE.dataset_id, SOURCE.authorization_ref, KEY.decode(), *LIVE.values()]

        def checker(request):
            collision = (request.canonical_digest in PROTECTED
                         or request.group_digest in PROTECTED.values())
            decision = Decision(request, collision, request.canonical_digest in OPPOSITE,
                                VERIFIED[request.group_digest])
            calls.append(decision)
            return decision

        rows = read_export(stream, SOURCE, url_field="url")
        for item, host, url, target in zip(rows, HOSTS, urls, expected, strict=True):
            self.assertIsInstance(item.outcome, Observation)
            row = normalize(item.outcome.url, retain=True, provider=PROVIDER,
                            expected_grouping=LIVE["grouping"])
            self.assertEqual(row.exact, digest(url))
            self.assertEqual(row.canonical, f"https://{host}/item")
            self.assertEqual(row.group, HOSTS[host])
            record_id = f"r012_{item.line}"
            finding = Finding(f"f012_{item.line}", NOW - timedelta(hours=item.line),
                              NOW + timedelta(days=item.line), True)
            missing = host == "info.gamma.example"
            proof = Evidence(row.exact, finding, finding, finding, finding, finding,
                             Permissions(finding, None if missing else finding))
            result = review(proof, row.exact, Purpose.EVALUATION, NOW)
            self.assertIs(result.state, State.PENDING if missing else State.READY)
            self.assertEqual(result.missing, (Purpose.EVALUATION.value,) if missing else ())
            state = assess(receipt, key=KEY, live=LIVE, now=NOW, record_id=record_id,
                           row=row, evidence=proof, purpose=Purpose.EVALUATION, checker=checker)
            self.assertIs(state, target)
            record = PilotRecord(digest(item.source.dataset_id), Category.EDUCATION,
                                 digest(row.canonical), digest(row.group), state)
            records.append(record)
            sensitive.extend((url, row.canonical, host, row.group, row.exact, record_id,
                              finding.reference, record.source, record.canonical_digest, record.group))

        payload = summarize(iter(records)).to_dict()
        self.assertEqual(payload, {
            "rows": 4, "unique_canonical": 4, "duplicate_rows": 0, "distinct_sources": 1,
            "distinct_groups": 4, "unknown_group_rows": 0, "max_unique_per_group": 1,
            "by_category": {c.value: 4 if c is Category.EDUCATION else 0 for c in Category},
            "by_state": counts,
        })
        encoded = json.dumps(payload)
        for call in calls:
            sensitive.extend((call.request.evidence_digest, call.request.receipt_mac))
        for token in sensitive:
            self.assertNotIn(token, encoded)
        return calls

    def test_review_only_overlap_missing_permission_and_partial_quarantine(self):
        calls = self.batch(SCOPES, [State.READY, State.EXCLUDED, State.PENDING, State.PENDING],
                           {"ready_for_review": 1, "excluded": 1, "pending": 2})
        self.assertEqual([c.collision for c in calls], [False, True, False, False])
        self.assertEqual(len({c.request.evidence_digest for c in calls}), 4)
        for call, group in zip(calls, HOSTS.values(), strict=True):
            self.assertEqual(call.request.group_digest, digest(group))
            self.assertEqual(call.request.quarantine_required, ("private_v19_overlay", "manual"))
            self.assertEqual(call.quarantine_verified, VERIFIED[digest(group)])

    def test_blocked_scope_stops_entire_batch_before_checker(self):
        calls = self.batch(SCOPES | {"train": "blocked"}, [State.PENDING] * 4,
                           {"ready_for_review": 0, "excluded": 0, "pending": 4})
        self.assertEqual(calls, [])
