import unittest

from legitimate_url_collector.processing import Provider, normalize, unique

URL = "HTTPS://A.B.Example:443//X/.././%2F%2f%3F%23"
FP = "1" * 64


class ProcessingTests(unittest.TestCase):
    def test_identity(self):
        a = normalize(URL, retain=True)
        self.assertEqual(a.original, URL)
        self.assertEqual(a.canonical, "https://a.b.example//X/.././%2F%2f%3F%23")
        self.assertIsNone(normalize(URL).original)
        self.assertNotIn("Example", repr(a))
        self.assertEqual(normalize("HTTP://A.Example:80").canonical, "http://a.example")
        self.assertEqual(normalize("https://a.example:80/").canonical, "https://a.example:80/")

    def test_block(self):
        for part in ("a.example?", "a.example#secret", "a.example/?secret", "x@a.example",
                     "a.example/\n", "localhost", "x.local", "127.0.0.1", "[::1]", "a.example:080",
                     "0x7f.1", "a.example/%00", "a.example/%zz", "a.example\\secret"):
            with self.assertRaises(ValueError) as error:
                normalize("https://" + part, retain=True)
            self.assertNotIn("secret", str(error.exception))

    def test_provider(self):
        version = "tldextract==5.4.0/offline/private"
        self.assertIsNone(normalize(URL).group)
        for v, fp, name, expected in ((version, FP, "a.b.example", "a.b.example"),
                                      ("old", FP, "b.example", None),
                                      (version, "2"*64, "b.example", None),
                                      (version, FP, "bad.example", None),
                                      (version, FP, None, None)):
            provider = Provider(v, fp, lambda host: name)
            self.assertEqual(normalize(URL, provider=provider, expected_grouping=FP).group, expected)

    def test_stream(self):
        a = normalize(URL)
        b = normalize(a.canonical)
        self.assertEqual(list(unique([a, a, b], by="exact", limit=2)), [a, b])
        self.assertEqual(list(unique([a, b, a], by="canonical", limit=1)), [a])
        stream = unique([a, b], by="exact", limit=1)
        self.assertIs(next(stream), a)
        with self.assertRaises(OverflowError):
            next(stream)
