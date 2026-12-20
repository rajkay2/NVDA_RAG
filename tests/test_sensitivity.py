import unittest
import numpy as np
import pandas as pd
import market as m


class TestSensitivity(unittest.TestCase):
    def test_coefficients_and_rank(self):
        x = pd.DataFrame({"QQQ":[.01,-.01,.02,.01], "NVDA":[.02,.01,-.03,.04]})
        x["CRWV"] = 2*x.QQQ + .4*x.NVDA
        beta, score = m.fit(x, "CRWV")
        np.testing.assert_allclose(beta, [2,.4])
        self.assertAlmostEqual(score, 1)
        with self.assertRaises(ValueError):
            m.fit(x.assign(NVDA=x.QQQ), "CRWV")

    def test_stress_components(self):
        stats = pd.DataFrame({"qqq_beta":[2.0],"nvda_beta":[.4]})
        self.assertAlmostEqual(m.stress(stats).modeled.iloc[0], -.04)
        self.assertAlmostEqual(m.stress(stats, qqq=-.03).modeled.iloc[0], -.10)
        with self.assertRaises(ValueError):
            m.stress(stats, nvda=-1.1)

    def test_post_notice_data_excluded(self):
        returns = m.history().pct_change(fill_method=None)
        expected = m.sensitivities(returns)
        returns.loc[returns.index > m.BASELINE] = 100
        pd.testing.assert_frame_equal(expected,m.sensitivities(returns))

    def test_attribution_excluded(self):
        folds = pd.DataFrame(dict(ticker=["CRWV"]*2,actual=[.2,-.1],forecast=[.1,.1],conditional=[.2,-.1]))
        a = m.forecast_scores(folds)
        pd.testing.assert_frame_equal(a,m.forecast_scores(folds.assign(conditional=50)))
        self.assertAlmostEqual(a.loc["CRWV","model_mae"],.15)
        self.assertAlmostEqual(a.loc["CRWV","directional_accuracy"],.5)
