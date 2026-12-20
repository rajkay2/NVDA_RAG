import unittest
from unittest.mock import patch
import grounded as g

class GroundingTests(unittest.TestCase):
    def test_route(self):
        self.assertEqual(g.plan("CoreWeave and APLD"), [("CRWV", None), ("APLD", None)])

    def test_no_evidence(self):
        with patch.object(g, "embed", side_effect=AssertionError("unexpected embedding request")):
            result = g.ask("NVIDIA delay", [("NVDA","NT 10-Q")], "2026-12-03")
        self.assertEqual(result["status"], "no_evidence")

    def test_trace(self):
        passage = dict(id="example",label="note p.1",url="example",text="The agreement ran for two years. It covered 100 units in 2025.")
        answer = g.Answer(claims=[g.Claim(statement="It covered 100 units.",source=s,sentence=n)
                                  for s,n in [(1,1),(0,1),(1,0),(1,3),(2,2)]],gap="")
        hits = g.verify(answer,[passage])
        self.assertEqual(len(hits),1)
        self.assertEqual(g.review_figures(hits[0],passage["text"]),"Check surrounding passage")
        self.assertEqual(g.review_figures(hits[0],hits[0]["quote"]),"Check source beyond passage")

    def test_future(self):
        with self.assertRaises(ValueError):
            g.respond("test",[dict(published="2026-12-09")],"2026-12-04")
