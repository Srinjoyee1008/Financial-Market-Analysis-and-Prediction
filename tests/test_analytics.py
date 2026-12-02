import unittest

import numpy as np
import pandas as pd

from financial_app.analytics import engineer_features, historical_risk, optimize_portfolio, train_price_model
from financial_app.data import clean_ohlcv


class MarketAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2022-01-03", periods=320)
        trend = np.linspace(80, 120, len(self.index)) + np.sin(np.arange(len(self.index)) / 9)
        self.prices = pd.DataFrame(
            {
                "Open": trend - 0.2,
                "High": trend + 0.8,
                "Low": trend - 0.8,
                "Close": trend,
                "Volume": np.full(len(self.index), 100_000.0),
            },
            index=self.index,
        )

    def test_clean_ohlcv_repairs_short_gaps_and_invalid_ranges(self):
        dirty = self.prices.iloc[:4].copy()
        dirty.iloc[1, dirty.columns.get_loc("Close")] = np.nan
        dirty.iloc[2, dirty.columns.get_loc("High")] = dirty.iloc[2]["Low"] - 5
        dirty.iloc[3, dirty.columns.get_loc("Volume")] = -10

        cleaned = clean_ohlcv(dirty)

        self.assertEqual(len(cleaned), 4)
        self.assertEqual(cleaned.iloc[1]["Close"], cleaned.iloc[0]["Close"])
        self.assertGreaterEqual(cleaned.iloc[2]["High"], cleaned.iloc[2]["Close"])
        self.assertEqual(cleaned.iloc[3]["Volume"], 0)

    def test_indicators_and_horizon_prediction_are_finite(self):
        features = engineer_features(self.prices)
        result = train_price_model(self.prices, horizon=5)
        short_history_result = train_price_model(self.prices.iloc[:140], horizon=5)

        self.assertIn("RSI_14", features)
        self.assertIn("MACD", features)
        self.assertTrue(np.isfinite(result.predicted_price))
        self.assertTrue(np.isfinite(short_history_result.predicted_price))
        self.assertGreater(result.metrics["MAE"], 0)
        self.assertGreater(result.target_date, self.prices.index[-1])

    def test_historical_risk_returns_amounts_and_portfolio_weights_sum_to_one(self):
        returns = self.prices["Close"].pct_change()
        risk = historical_risk(returns, 10_000, confidence=0.95)
        portfolio_returns = pd.DataFrame(
            {
                "AAA": returns,
                "BBB": returns * 0.75 + np.sin(np.arange(len(returns))) * 0.001,
            }
        )
        weights = optimize_portfolio(portfolio_returns)

        self.assertAlmostEqual(risk["VaR amount"], risk["VaR return"] * 10_000)
        self.assertAlmostEqual(float(weights["Weight"].sum()), 1.0, places=5)
        self.assertTrue(weights["Weight"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
