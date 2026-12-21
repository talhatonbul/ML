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


    def setUp(self):
        import tempfile
        from pathlib import Path
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for i in range(8):
            collect.merge(self.rows,"jets",(f"2101.1000{i}","","jet tagging",""))
        collect.save(self.root/"pool.json",self.rows)
        wait = patch("collect.time.sleep")
        wait.start()
        self.addCleanup(wait.stop)

    @patch("collect.pdf",return_value=[])
    def test_limits_resume(self,pdf):
        a=collect.scan(3,1,"pool",self.root,1)
        b=collect.scan(3,1,"pool",self.root,1)
        self.assertEqual(pdf.call_count,6)
        self.assertEqual(a["processed"],3)
        self.assertFalse({x["url"] for x in a["queue"]}&{x["url"] for x in b["queue"]})
        for limit,minutes in [(0,1),(201,1),(1,0),(1,31)]:
            with self.assertRaises(ValueError):
                collect.scan(limit,minutes,"pool",self.root,1)

    @patch("collect.pdf",side_effect=[[],collect.Deadline()])
    def test_timeout(self,pdf):
        a=collect.scan(6,1,"pool",self.root,1)
        self.assertEqual((a["processed"],a["stop"],a["pool_size"]),(1,"time limit",8))
        self.assertTrue((self.root/"queue.json").is_file())

    @patch("collect.fetch",side_effect=TimeoutError)
    def test_outage(self,fetch):
        path=self.root/"pool.json"
        before=path.read_bytes()
        with self.assertRaises(SystemExit):
            collect.scan(2,1,"new",self.root,1)
        self.assertEqual(path.read_bytes(),before)

    @patch("collect.pdf",side_effect=TimeoutError)
    @patch("collect.fetch",return_value=[("2101.10000","","duplicate",""),("2401.12345","","test","ablation")])
    def test_new(self,fetch,pdf):
        a=collect.scan(1,1,"new",self.root,1)
        self.assertEqual(a["pool_size"],9)
        self.assertEqual(a["queue"][0]["scope"],"abstract")
        self.assertEqual(a["queue"][0]["groups"]["behavior"],["ablation"])

    def test_analysis(self):
        from evidence import analyze,sample
        c=analyze("example","",["", "Figure 1: CMS GNN model assumes jet energy resolution varies as a function of pileup. Compared to baseline."])
        self.assertEqual(c["locations"]["assumption"],[2])
        self.assertIn("Figure 1:",c["locations"])
        cards=[dict(c,url=str(i),topics=["jets"]) for i in range(150)]
        picks=sample(cards,100,42)
        self.assertEqual(len(set(x["url"] for x in picks)),100)
        self.assertEqual([sum(x["lane"]==k for x in picks) for k in
                          ("priority","specialist","diversity","incomplete","audit")],[40,20,15,10,15])

    def test_current_pool_offline(self):
        import json
        with patch("collect.pdf",return_value=[]):
            collect.save(self.root/"pool.json",json.loads(collect.POOL.read_text("utf8")))
            a=collect.scan(50,10,"pool",self.root,42)
            self.assertEqual(a["processed"],min(50,a["pool_size"]))
