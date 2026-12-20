import unittest
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document

import grounded
import research
import retrieval as rt
import reranker
import serve_dashboard


class HybridTests(unittest.TestCase):
    def test_fusion_agreement_and_unique_ids(self):
        a, b, c = [(Document(id=x, page_content=x), 1, np.ones(1)) for x in "abc"]
        fused = rt.fuse([a, b], [c, b], 3)
        self.assertEqual([d.id for d, _, _ in fused], ["b", "a", "c"])
        self.assertAlmostEqual(fused[0][1], 61/62)

    def test_bm25_only_and_filters(self):
        with patch.object(grounded, "embed", side_effect=AssertionError):
            rows = grounded.gather("NVIDIA", [("NVDA", "NT 10-Q")], "2026-12-04",
                                   strategy="bm25")
        self.assertTrue(rows)
        self.assertTrue(all(s["kind"] == "NT 10-Q" and s["ticker"] == "NVDA"
                            and s["published"] <= "2026-12-04" for s in rows))
        self.assertFalse(rt.bm25("NVIDIA", "NVDA", "NT 10-Q", "2026-12-03"))
        self.assertFalse(rt.bm25("zzzzneverfoundzzzz"))
        self.assertFalse(rt.bm25("NVIDIA", "NVDA", "10-Q", "2026-12-04"))

    def test_zero_vector_and_lexical_rescue(self):
        hits = rt.search("Polaris Forge", vector=[0], strategy="hybrid", ticker="APLD")
        self.assertTrue(hits)
        self.assertIn("Polaris Forge", hits[0][0].page_content)

    def test_rerank_before_top_k(self):
        with patch.object(reranker, "scores", return_value=[0.01, 0.99]) as model:
            hits = rt.search("NVIDIA", vector=[0], strategy="rerank", ticker="NVDA",
                             kind="NT 10-Q", as_of="2026-12-04", fetch=2, k=1)
        self.assertEqual(hits[0][0].page_content, model.call_args.args[1][1])
        self.assertEqual(hits[0][1], 0.99)

    @unittest.skipUnless(all((reranker.DIRECTORY / name.split("/")[-1]).exists()
                             for name in reranker.FILES), "Run python reranker.py for CPU integration")
    def test_real_model_and_dashboard(self):
        values = reranker.scores("Where is Paris?", ["Paris is in France.", "Markets open on Monday."])
        self.assertGreater(values[0], values[1])
        if research.MODE == "local":
            result = serve_dashboard.answer("What capacity is leased at Polaris Forge 1?",
                                            "APLD", research.CUTOFF, "rerank")
            self.assertTrue(result["items"])
            self.assertTrue(all("APLD" in item["label"] for item in result["items"]))

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            rt.search("test", strategy="bad")
        with self.assertRaises(ValueError):
            rt.search("test", strategy="hybrid", as_of="2099-01-01")
        self.assertEqual(rt.rerank("test", []), [])
