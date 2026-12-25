import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import collect
from evidence import QUEUE_WEIGHTS, analyze, fetch_arxiv_html, sample


class PoolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for i in range(8):
            collect.merge(self.rows, "jet_tagging", (f"2101.1000{i}", "", f"LHC jet tagging model {i}", ""))
        collect.save(self.root / "pool.json", self.rows)
        wait = patch("collect.time.sleep")
        wait.start()
        self.addCleanup(wait.stop)

    def test_merge_and_datacite_arxiv_doi_dedup(self):
        rows = []
        # Preprint v2
        self.assertTrue(collect.merge(rows, "jet_tagging", ("2412.03819v2", "", "Boosted Higgs jet assignment at the LHC", "")))
        # DataCite arXiv DOI from another platform should map to same arXiv ID, not conflict
        self.assertTrue(collect.merge(rows, "reconstruction", ("", "10.48550/arXiv.2412.03819", "Boosted Higgs jet assignment at the LHC", "baseline")))
        # Published journal DOI for same arXiv ID merges cleanly
        self.assertTrue(
            collect.merge(
                rows,
                "jet_tagging",
                ("2412.03819", "10.1007/JHEP11(2025)119", "Boosted Higgs jet assignment at the LHC", "open data on zenodo"),
            )
        )
        self.assertEqual(len(rows), 1)
        rec = rows[0]
        self.assertEqual(rec["arxiv"], "2412.03819")
        self.assertEqual(rec["doi"], "10.1007/jhep11(2025)119")
        self.assertEqual(rec["topics"], ["jet_tagging", "reconstruction"])
        self.assertEqual(rec["signals"], ["control", "data"])
        # Missing fields must be marked "unknown", never fabricated
        self.assertEqual(rec["authors"], "unknown")
        self.assertEqual(rec["published_date"], "unknown")
        self.assertEqual(rec["dataset_links"], "unknown")
        self.assertFalse(collect.merge(rows, "jet_tagging", ("", "", "bad record without id", "")))

    @patch("collect.request")
    def test_all_seven_sources(self, req):
        # 1. INSPIRE-HEP
        req.return_value = json.dumps(
            {
                "hits": {
                    "hits": [
                        {
                            "id": "2750001",
                            "metadata": {
                                "titles": [{"title": "CMS GNN jet tagging with Run 2 data"}],
                                "abstracts": [{"value": "pp collision data collected by CMS with 138 fb^-1."}],
                                "arxiv_eprints": [{"value": "2401.10001", "categories": ["hep-ex"]}],
                                "dois": [
                                    {"value": "10.1007/JHEP05(2024)001", "material": "publication"},
                                    {"value": "10.17182/hepdata.140001", "material": "data"},
                                ],
                                "collaborations": [{"value": "CMS"}],
                                "earliest_date": "2024-01-18",
                                "external_system_identifiers": [
                                    {"schema": "CDS", "value": "2880001"},
                                    {"schema": "HEPDATA", "value": "ins2750001"},
                                ],
                                "urls": [{"value": "https://github.com/cms-sw/cmssw"}],
                                "figures": [{"label": "Figure 2", "caption": "Data/MC efficiency ratio versus jet pT showing high-pT discrepancy."}],
                            },
                        }
                    ]
                }
            }
        ).encode("utf8")
        ins = collect.fetch_rich(["jet tagging"], "inspire", 1)
        self.assertEqual(ins[0]["arxiv"], "2401.10001")
        self.assertEqual(ins[0]["cds_id"], "2880001")
        self.assertEqual(ins[0]["hepdata_id"], "ins2750001")
        self.assertIn("CMS", ins[0]["experiments"])

        # 2. arXiv (verify HEP category filter is included in query)
        req.return_value = (
            b'<feed xmlns="http://www.w3.org/2005/Atom">'
            b"<entry><id>https://arxiv.org/abs/2402.12345v1</id>"
            b"<title>ATLAS anomaly detection with autoencoders</title>"
            b"<summary>LHC simulated events with Pythia8.</summary>"
            b"<published>2024-02-15T12:00:00Z</published>"
            b"<author><name>A. Researcher</name></author>"
            b'<category term="hep-ex"/></entry></feed>'
        )
        ax_res = collect.fetch_rich(["anomaly detection"], "arxiv", 1)
        called_params = req.call_args[0][1]
        self.assertIn("cat:hep-ex", called_params["search_query"])
        self.assertEqual(ax_res[0]["arxiv"], "2402.12345v1")
        self.assertEqual(ax_res[0]["authors"], ["A. Researcher"])

        # 3. CERN Document Server (CDS via official INSPIRE CDS index)
        req.return_value = json.dumps(
            {
                "hits": {
                    "hits": [
                        {
                            "id": "2800001",
                            "metadata": {
                                "titles": [{"title": "Transformer b-tagging calibration note in ATLAS"}],
                                "abstracts": [{"value": "ATLAS simulation and calibration study at 13.6 TeV."}],
                                "collaborations": [{"value": "ATLAS"}],
                                "report_numbers": [{"value": "ATL-PHYS-PUB-2025-001"}],
                                "external_system_identifiers": [{"schema": "CDS", "value": "2901234"}],
                                "earliest_date": "2025-03-10",
                            },
                        }
                    ]
                }
            }
        ).encode("utf8")
        cds_res = collect.fetch_rich(["b-tagging"], "cds", 1)
        self.assertEqual(cds_res[0]["cds_id"], "2901234")
        self.assertEqual(cds_res[0]["primary_url"], "https://cds.cern.ch/record/2901234")

        # 4. HEPData
        req.return_value = json.dumps(
            {
                "results": [
                    {
                        "recid": 135000,
                        "inspire_id": "2750001",
                        "title": "CMS GNN jet tagging with Run 2 data",
                        "abstract": "HEPData tables for CMS GNN tagger.",
                        "collaborations": ["CMS"],
                        "date": "2024-05-01",
                    }
                ]
            }
        ).encode("utf8")
        hd_res = collect.fetch_rich(["jet tagging"], "hepdata", 1)
        self.assertEqual(hd_res[0]["hepdata_id"], "ins2750001")

        # 5. CERN Open Data
        req.return_value = json.dumps(
            {
                "hits": {
                    "hits": [
                        {
                            "id": "328",
                            "metadata": {
                                "recid": "328",
                                "title": "ATLAS Higgs Boson Machine Learning Challenge 2014 Dataset",
                                "abstract": {"description": "<p>Simulated ATLAS Higgs to tau tau events at the LHC.</p>"},
                                "experiment": ["ATLAS"],
                                "date_published": "2014",
                                "doi": "10.7483/OPENDATA.ATLAS.ZBP2.M5T8",
                            },
                        }
                    ]
                }
            }
        ).encode("utf8")
        od_res = collect.fetch_rich(["event classification"], "cern_opendata", 1)
        self.assertEqual(od_res[0]["primary_url"], "https://opendata.cern.ch/record/328")

        # 6. Zenodo
        req.return_value = json.dumps(
            {
                "hits": {
                    "hits": [
                        {
                            "id": 14277439,
                            "links": {"self_html": "https://zenodo.org/records/14277439"},
                            "metadata": {
                                "title": "HHH SPA-Net and BDT LHC testing datasets",
                                "description": "<p>Testing HDF5 files for LHC multi-Higgs reconstruction.</p>",
                                "publication_date": "2024-12-04",
                                "creators": [{"name": "Duarte, Javier"}],
                                "resource_type": {"type": "dataset"},
                                "related_identifiers": [
                                    {"identifier": "arXiv:2412.03819", "scheme": "arxiv", "relation": "isSupplementTo"}
                                ],
                            },
                        }
                    ]
                }
            }
        ).encode("utf8")
        zen_res = collect.fetch_rich(["jet tagging"], "zenodo", 1)
        self.assertEqual(zen_res[0]["arxiv"], "2412.03819")

        # 7. GitHub repositories
        req.return_value = json.dumps(
            {
                "items": [
                    {
                        "name": "hhh",
                        "full_name": "ucsd-hep-ex/hhh",
                        "html_url": "https://github.com/ucsd-hep-ex/hhh",
                        "description": "LHC boosted and resolved HHH reconstruction with SPA-Net and BDT (arXiv:2412.03819)",
                        "homepage": "",
                        "created_at": "2024-11-01T00:00:00Z",
                        "owner": {"login": "ucsd-hep-ex"},
                    }
                ]
            }
        ).encode("utf8")
        gh_res = collect.fetch_rich(["jet tagging"], "github", 1)
        self.assertEqual(gh_res[0]["arxiv"], "2412.03819")

    def test_relevance_filtering_preserves_hard_lhc_papers_and_drops_noise(self):
        # Clearly irrelevant false positives (e.g., Medicare CMS, brain atlas, robotics, Belle II only)
        self.assertTrue(
            collect.is_clearly_irrelevant(
                "Optimizing Treatment Allocation to Maximize the Health of a Population",
                "Centers for Medicare and Medicaid Services (CMS) claims dataset with neural networks.",
            )
        )
        self.assertTrue(
            collect.is_clearly_irrelevant(
                "Walking Speed and Step Length in Clinical Gait from a Moving Handheld Smartphone",
                "Deep transformer tracking of clinical gait.",
            )
        )
        self.assertTrue(
            collect.is_clearly_irrelevant(
                "Multi-Modal Track Reconstruction using Graph Neural Networks at Belle II",
                "SuperKEKB electron-positron collisions in the Belle II detector.",
            )
        )
        # Complex LHC ML paper without open code, weights, or interpretability keywords MUST NOT be filtered out (Section 3.5)
        self.assertFalse(
            collect.is_clearly_irrelevant(
                "An implementation of neural simulation-based inference for parameter estimation in ATLAS",
                "Ensemble of 500 deep neural networks trained on 4000 GPU-hours for off-shell Higgs couplings in ATLAS Run 2 data.",
                categories=["hep-ex"],
            )
        )

    @patch("collect.pdf", return_value=[])
    def test_limits_resume(self, mock_pdf):
        a = collect.scan(3, 1, "pool", self.root, 1)
        b = collect.scan(3, 1, "pool", self.root, 1)
        self.assertEqual(mock_pdf.call_count, 6)
        self.assertEqual(a["processed"], 3)
        self.assertFalse({x["url"] for x in a["queue"]} & {x["url"] for x in b["queue"]})
        for limit, minutes in [(0, 1), (201, 1), (1, 0), (1, 31)]:
            with self.assertRaises(ValueError):
                collect.scan(limit, minutes, "pool", self.root, 1)

    @patch("collect.pdf", side_effect=[[], collect.Deadline()])
    def test_timeout(self, mock_pdf):
        a = collect.scan(6, 1, "pool", self.root, 1)
        self.assertEqual((a["processed"], a["stop"], a["pool_size"]), (1, "time limit", 8))
        self.assertTrue((self.root / "queue.json").is_file())

    @patch("collect.fetch", side_effect=TimeoutError)
    def test_outage(self, mock_fetch):
        path = self.root / "pool.json"
        before = path.read_bytes()
        with self.assertRaises(SystemExit):
            collect.scan(2, 1, "new", self.root, 1)
        self.assertEqual(path.read_bytes(), before)

    @patch("collect.pdf", side_effect=TimeoutError)
    @patch(
        "collect.fetch",
        return_value=[
            ("2101.10000", "", "LHC jet tagging model 0", ""),
            ("2401.12345", "", "CMS BDT jet calibration", "Ablation study removing track variables at the LHC."),
            ("2604.07738", "", "Optimizing Treatment Allocation for Population Health", "Clinical gait and smartphone population health."),
        ],
    )
    def test_new_and_noise_rejection(self, mock_fetch, mock_pdf):
        a = collect.scan(1, 1, "new", self.root, 1)
        self.assertEqual(a["pool_size"], 9)
        self.assertGreaterEqual(a["irrelevant_filtered"], 1)
        new_entry = next(x for x in a["queue"] if x["url"] == "https://arxiv.org/abs/2401.12345")
        self.assertEqual(new_entry["scope"], "abstract")
        self.assertIn("ablation_experiment", new_entry["behavior_signal_categories"])

    def test_evidence_extraction_and_exact_35_25_15_10_15_distribution(self):
        page2 = (
            "2. Methods and Network Architecture. We train a CMS GNN and BDT on simulated events with Pythia8 "
            "using code at https://github.com/ucsd-hep-ex/hhh and data at https://zenodo.org/records/14277439 "
            "with pretrained weights https://github.com/ucsd-hep-ex/hhh/blob/main/models/bdt.json. "
            "3. Results. Figure 1: Jet energy resolution degrades at high-pT and varies as a function of pileup, "
            "showing an unexpected data/MC discrepancy between Pythia vs Herwig. "
            "Ablation removing track inputs reveals strong sensitivity to rotational symmetry. "
            "A limitation left for future work is out-of-distribution generalization."
        )
        c = analyze(
            "CMS GNN jet tagging at the LHC",
            "Simulated events at 13 TeV.",
            ["", page2],
            source_url="https://arxiv.org/abs/2412.03819",
        )
        self.assertEqual(c["sections"]["methods"]["pages"], [2])
        self.assertEqual(c["sections"]["results"]["pages"], [2])
        self.assertTrue(any(cap["label"] == "Figure 1" for cap in c["captions"]))
        self.assertIn("https://zenodo.org/records/14277439", c["extracted_links"]["datasets"])
        self.assertIn("https://github.com/ucsd-hep-ex/hhh", c["extracted_links"]["code"])
        self.assertTrue(c["extracted_links"]["model_weights"])
        # Verify mechanical signal includes snippet, page location, and source link
        sim_sig = c["behavior_signals"]["sim_data_discrepancy"][0]
        self.assertEqual(sim_sig["location"]["page"], 2)
        self.assertEqual(sim_sig["source_url"], "https://arxiv.org/pdf/2412.03819#page=2")
        self.assertIn("discrepancy", sim_sig["snippet"].lower())

        cards = [dict(c, url=f"https://arxiv.org/abs/2401.{10000+i}", topics=["jet_tagging"]) for i in range(150)]
        picks = sample(cards, 100, 42)
        self.assertEqual(len(set(x["url"] for x in picks)), 100)
        self.assertEqual(
            [sum(x["lane"] == k for x in picks) for k in QUEUE_WEIGHTS],
            [35, 25, 15, 10, 15],
        )

    def test_arxiv_html_fallback(self):
        sample_html = (
            b"<html><head><title>LHC</title></head><body>"
            b"<h2>2 Methodology</h2><p>"
            + (b"ATLAS neural network jet tagging study on CERN Open Data https://opendata.cern.ch/record/328 " * 12)
            + b"</p></body></html>"
        )

        class FakeResp(io.BytesIO):
            headers = {"Content-Type": "text/html; charset=utf-8"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        with patch("urllib.request.urlopen", return_value=FakeResp(sample_html)):
            pages = fetch_arxiv_html("2401.12345")
            self.assertTrue(len(pages) >= 1)
            card = analyze("ATLAS jet tagging", "", pages, fulltext_kind="html")
            self.assertEqual(card["fulltext_status"], "fulltext_html")
            self.assertIn("https://opendata.cern.ch/record/328", card["extracted_links"]["datasets"])

    def test_current_pool_offline(self):
        with patch("collect.pdf", return_value=[]):
            collect.save(self.root / "pool.json", json.loads(collect.POOL.read_text("utf8")))
            a = collect.scan(50, 10, "pool", self.root, 42)
            self.assertEqual(a["processed"], min(50, a["pool_size"]))


if __name__ == "__main__":
    unittest.main()
