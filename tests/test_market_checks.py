import unittest
import pandas as pd
import market_checks as mc

class MarketChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = mc.read_cache()
        cls.calendar = pd.DatetimeIndex(cls.data.loc[cls.data.ticker.eq("QQQ"),"date"])

    def test_bad_prices_and_dates(self):
        sample = self.data[self.data.ticker.eq("CRWV")].copy().reset_index(drop=True)
        duplicate = sample.copy()
        duplicate.loc[1, "date"] = duplicate.loc[0, "date"]
        invalid = sample.copy()
        invalid.loc[0, "High"] = 1
        for problem in [sample.drop(index=20), duplicate, invalid]:
            with self.assertRaises(ValueError):
                mc.validate(problem, "CRWV", self.calendar)

    def test_windows(self):
        df = mc.event_windows(self.data)
        self.assertEqual(set(df.loc[df.sessions.eq(1), "end"]), {"2026-12-07","2026-12-10"})
        self.assertTrue((df.loc[df.ticker.eq("QQQ"), "vs_qqq"] == 0).all())
        overlap = df.loc[df.includes_next_event]
        self.assertEqual(set(overlap.form), {"NT 10-Q"})
        self.assertEqual(set(overlap.sessions), {5})
        self.assertEqual(len(overlap),8)
