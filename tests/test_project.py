import unittest
import json
import nbformat
import pandas as pd
import research as r
import market as m
import outlook

class Project(unittest.TestCase):
    def test_notebooks(self):
        for i in (0, *range(3,15)):
            path,=list((m.ROOT/"notebooks").glob(f"{i:02d}_*.ipynb"))
            nb=nbformat.read(path,4)
            nbformat.validate(nb)
            for c in nb.cells:
                if c.cell_type=="code":
                    self.assertIsNotNone(c.execution_count)
                    self.assertFalse(any(o.output_type=="error" for o in c.outputs))

    def test_index(self):
        chunks=r.read("chunks.json")
        self.assertEqual(r.collection().count(),len(chunks))
        self.assertEqual(len({c["id"] for c in chunks}),len(chunks))
        self.assertEqual(len(r.read("pages.json")),256)
        self.assertFalse(r.retrieve("financial","NVDA",as_of="2026-12-03"))
        self.assertTrue(all(row["hit"] for row in r.evaluate()))

    def test_history(self):
        prices=m.history()
        self.assertEqual(set(prices.columns),set(m.SYMBOLS))
        self.assertEqual(prices.index[-1],m.LAST)
        folds=pd.read_csv(m.OUT/"backtest.csv")
        self.assertTrue((folds.origin<folds.end).all())
        self.assertTrue((folds.end<=m.LAST).all())

    def test_scenarios(self):
        data=json.loads((r.STORE/"outlook.json").read_text(encoding="utf8"))
        self.assertEqual(len(data["rows"]),8)
        for row in data["rows"]:
            self.assertLess(row["bear"],row["base"])
            self.assertLess(row["base"],row["bull"])
            for doc in row["refs"]:
                self.assertTrue((m.OUT/doc["path"].split("#")[0]).is_file())
                self.assertLessEqual(doc["date"],m.CUTOFF)
        self.assertAlmostEqual(outlook.response(pd.Series(dict(qqq_beta=2,nvda_beta=.5)),
                                                  dict(QQQ=.02,NVDA=-.1)),-.01)

