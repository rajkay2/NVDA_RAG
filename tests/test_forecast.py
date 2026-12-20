import unittest
import pandas as pd
import market as m
import forecast as f


class ForecastTests(unittest.TestCase):
    def test_components(self):
        inputs = f.assumptions()
        windows = pd.read_csv(m.OUT/"sensitivity_windows.csv")
        scores = pd.read_csv(m.OUT/"forecast_scores.csv",index_col="ticker")
        rows, detail = f.calculate(inputs, windows, scores)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(detail), 72)
        for row in rows:
            self.assertLessEqual(row["base_low"],row["base"])
            self.assertGreaterEqual(row["base_high"],row["base"])
            self.assertEqual(row["confidence"],"Low")

    def test_fallback(self):
        draft = f.Watchlist(items=[f.Watch(ticker=t,quarter=q,catalyst="Revenue will triple.",
                                     risk="If demand weakens, sales could fall.")
                                   for t in m.TARGETS for q in ("Q1","Q2")])
        self.assertEqual(f.checked_items(draft)["CRWV","Q2"],f.WATCH["CRWV"][1])
        with self.assertRaises(ValueError):
            f.checked_items(f.Watchlist(items=draft.items[:-1]))
