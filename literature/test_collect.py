import unittest
from unittest.mock import patch
import collect

class PoolTest(unittest.TestCase):
    def test_merge(self):
        rows = []
        collect.merge(rows, "jets", ("2101.10000v2", "", "test", ""))
        collect.merge(rows, "trigger", ("", "10.1234/ABC", "test", "baseline"))
        collect.merge(rows, "jets", ("2101.10000", "10.1234/abc", "test", "open data"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["topics"], ["jets", "trigger"])
        self.assertEqual(rows[0]["signals"], ["control", "data"])
        self.assertFalse(collect.merge(rows, "jets", ("", "", "bad", "")))

    @patch("collect.request")
    def test_sources(self, req):
        req.return_value = b'{"hits":{"hits":[{"metadata":{"titles":[{"title":"LHC"}],"arxiv_eprints":[{"value":"2101.10000"}]}}]}}'
        self.assertEqual(next(collect.fetch(["jets"], "inspire", 1))[0], "2101.10000")
        req.return_value = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/2101.10000</id><title>LHC</title></entry></feed>'
        self.assertEqual(next(collect.fetch(["jets"], "arxiv", 1))[0], "2101.10000")

    @patch("collect.time.sleep")
    @patch("collect.request", side_effect=TimeoutError)
    def test_outage(self, req, sleep):
        before = collect.POOL.read_bytes()
        with patch("builtins.print"), self.assertRaises(SystemExit):
            collect.main()
        self.assertEqual(collect.POOL.read_bytes(), before)
