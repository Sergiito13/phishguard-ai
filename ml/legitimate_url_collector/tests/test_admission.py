import hmac
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import StringIO

from legitimate_url_collector.admission import Decision, assess
from legitimate_url_collector.evidence import Evidence, Finding, Permissions, Purpose, State
from legitimate_url_collector.processing import Provider, normalize

KEY = b"synthetic-only"
NOW = datetime(2026, 1, 2, tzinfo=timezone.utc)
LIVE = {k: str(i)*64 for i, k in enumerate(
    ("protected", "candidates", "protocol", "grouping", "rights"))}
COVER = dict.fromkeys("train extension private_v19_overlay test validation v2_validation "
                      "v3_validation mapping pilot vn_test vn_val frozen manual".split(), "exact_and_group")
ROW = normalize("https://a.b.example/secret", retain=True, expected_grouping=LIVE["grouping"],
                provider=Provider("tldextract==5.4.0/offline/private", LIVE["grouping"],
                                  lambda host: "b.example"))
YES = Finding("review1", NOW - timedelta(days=2), NOW + timedelta(days=2), True)
PROOF = Evidence(ROW.exact, YES, YES, YES, YES, YES, Permissions(YES, YES, YES))


def fixture(**updates):
    body = dict(schema="v21.2.5-receipt-v1", bindings=LIVE, coverage=COVER,
                observed_at="2026-01-02T00:00:00Z")
    body.update(updates)
    canonical = json.dumps(body, separators=(",", ":"), sort_keys=True).encode()
    body["mac"] = hmac.new(KEY, canonical, "sha256").hexdigest()
    return json.dumps(body).encode()


RAW = fixture()


def clear(request):
    return Decision(request, False, False)


def check(raw=RAW, **updates):
    args = dict(key=KEY, live=LIVE, now=NOW, record_id="row1", row=ROW,
                evidence=PROOF, purpose=Purpose.EVALUATION, checker=clear)
    return assess(raw, **(args | updates))


class AdmissionTests(unittest.TestCase):
    def test_receipt(self):
        self.assertEqual(json.loads(RAW)["mac"],
                         "fabc18ef85ef087e66f3ec459172435bbb314763165e6babaed82323bfd74db1")
        self.assertIs(check(), State.READY)
        for raw in (RAW[:-1], b"\xff", RAW.replace(b"manual", b"manuel"),
                    RAW.replace(b'"mac": "', b'"mac": "f'),
                    RAW.replace(b"00:00:00", b"00:00:01"),
                    b'{"schema":"x",' + RAW[1:], fixture(extra=1), fixture(schema="old"),
                    fixture(bindings=LIVE | {"other": "f"*64}), fixture(coverage={}),
                    fixture(coverage=COVER | {"new": "exact_and_group"})):
            self.assertIs(check(raw), State.PENDING)
        for name in COVER:
            for status in ("blocked", "unknown", "group_quarantine", None):
                self.assertIs(check(fixture(coverage=COVER | {name: status})), State.PENDING)
        for name in LIVE:
            changed = LIVE | {name: "f"*64}
            self.assertIs(check(live=changed), State.PENDING)
            self.assertIs(check(fixture(bindings=changed)), State.PENDING)
        self.assertIs(check(key=b"wrong"), State.PENDING)

    def test_time(self):
        self.assertIs(check(now=NOW + timedelta(days=1)), State.READY)
        for seconds in (-1, 86401):
            self.assertIs(check(now=NOW + timedelta(seconds=seconds)), State.PENDING)
        for stamp in ("2026-01-02", "2026-01-02T00:00:00.0Z", "2026-01-02T01:00:00+01:00", "2026-01-02T00:00:00+00:00"):
            self.assertIs(check(fixture(observed_at=stamp)), State.PENDING)

    def test_record(self):
        self.assertIs(check(checker=None), State.PENDING)
        self.assertIs(check(row=replace(ROW, group=None)), State.PENDING)
        self.assertIs(check(evidence=replace(PROOF, function=None)), State.PENDING)
        for a, b in ((False, True), (True, False)):
            self.assertIs(check(checker=lambda r: Decision(r, a, b)), State.EXCLUDED)
        self.assertIs(check(checker=lambda r: Decision(r, None, False)), State.PENDING)
        saved = []
        check(checker=lambda r: saved.append(clear(r)))
        for updates in (dict(record_id="row2"), dict(row=replace(ROW, group="a.b.example")),
                        dict(evidence=replace(PROOF, operator=replace(YES, reference="review2"))),
                        dict(purpose=Purpose.TRAINING), dict(row=replace(ROW, exact="a"*64))):
            self.assertIs(check(checker=lambda r: saved[0], **updates), State.PENDING)
        for name in LIVE:
            changed = LIVE | {name: "f"*64}
            self.assertIs(check(fixture(bindings=changed), live=changed,
                                checker=lambda r: saved[0]), State.PENDING)

    def test_quarantine_requires_specific_affirmation_and_group(self):
        raw = fixture(coverage=COVER | {"private_v19_overlay": "group_quarantine"})
        self.assertIs(check(raw), State.PENDING)
        self.assertIs(check(raw, checker=lambda r: Decision(r, False, False, ("train",))), State.PENDING)
        def trusted(request):
            self.assertEqual(request.quarantine_required, ("private_v19_overlay",))
            return Decision(request, False, False, request.quarantine_required)
        self.assertIs(check(raw, checker=trusted), State.READY)
        self.assertIs(check(raw, row=replace(ROW, group="other.example"), checker=trusted), State.PENDING)
        self.assertIs(check(raw, checker=lambda r: Decision(r, True, False)), State.EXCLUDED)

    def test_no_leaks(self):
        def broken(request):
            raise RuntimeError("secret")
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            self.assertIs(check(checker=broken), State.PENDING)
        self.assertEqual(stream.getvalue(), "")
        self.assertNotIn("secret", repr(ROW) + repr(PROOF))
