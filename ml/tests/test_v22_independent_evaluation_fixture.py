"""Synthetic-only separation checks. No file or URL inputs."""
from datetime import date
import unittest

KEYS = ("exact", "group", "operator", "dataset", "lineage")
FIT = dict(zip(KEYS, ("a", "g1", "op1", "data1", "origin1")))
CAL = dict(zip(KEYS, ("b", "g2", "op1", "data1", "origin1")))
TEST = dict(zip(KEYS, ("c", "g3", "op2", "data2", "origin2")))

def check_fixture(fit, calibration, evaluation, dates):
    for cohort in (fit, calibration, evaluation):
        if not cohort or any(not isinstance(row.get(k), str) or not row[k].strip()
                             or row[k] == "unknown" for row in cohort for k in KEYS):
            raise ValueError("metadata missing")
    if len(dates)!=3 or any(type(d) is not date for w in dates for d in w):
        raise ValueError("invalid date")
    (f0,f1),(c0,c1),(e0,e1)=dates
    if not f0 <= f1 < c0 <= c1 < e0 <= e1 or (e0-c1).days <= 30:
        raise ValueError("date or embargo")
    for k in KEYS:
        if {r[k] for r in evaluation} & {r[k] for r in fit+calibration}:
            raise ValueError(f"overlap: {k}")
    for k in ("exact","group"):
        if {r[k] for r in fit} & {r[k] for r in calibration}:
            raise ValueError(f"fit/cal overlap: {k}")

class SyntheticTests(unittest.TestCase):
    dates=((date(2020,1,1),date(2020,4,30)),(date(2020,5,1),date(2020,6,30)),
           (date(2020,8,1),date(2020,9,30)))

    def test_isolated(self):
        check_fixture([FIT],[CAL],[TEST],self.dates)

    def test_each_key(self):
        for k in KEYS:
            with self.subTest(key=k):
                with self.assertRaisesRegex(ValueError, "overlap: "+k):
                    check_fixture([FIT],[CAL],[dict(TEST, **{k:FIT[k]})],self.dates)

    def test_fit_cal(self):
        for k in ("exact","group"):
            with self.subTest(key=k):
                with self.assertRaisesRegex(ValueError,"fit/cal overlap"):
                    check_fixture([FIT],[dict(CAL, **{k:FIT[k]})],[TEST],self.dates)

    def test_date_boundaries(self):
        f,c,e=self.dates
        for start in (date(2020,6,30),date(2020,7,30)):
            with self.subTest(date=start):
                with self.assertRaisesRegex(ValueError,"date or embargo"):
                    check_fixture([FIT],[CAL],[TEST],(f,c,(start,e[1])))

    def test_fail_closed_missing(self):
        for k in KEYS:
            with self.subTest(key=k):
                with self.assertRaisesRegex(ValueError,"metadata missing"):
                    check_fixture([FIT],[CAL],[dict(TEST, **{k:"unknown"})],self.dates)

if __name__=="__main__":
    unittest.main()
