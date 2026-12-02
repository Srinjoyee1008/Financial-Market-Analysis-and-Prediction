from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def engineer_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Add price, momentum, volatility, and volume indicators."""
    data = prices.copy()
    close = data["Close"]
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)

    data["Return_1d"] = close.pct_change()
    data["SMA_20"] = close.rolling(20).mean()
    data["SMA_50"] = close.rolling(50).mean()
    data["SMA_200"] = close.rolling(200).mean()
    data["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    data["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = data["EMA_12"] - data["EMA_26"]
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["RSI_14"] = 100 - (100 / (1 + relative_strength))
    data["RSI_14"] = data["RSI_14"].where(avg_loss.ne(0), 100)
    data["RSI_14"] = data["RSI_14"].where(avg_gain.ne(0) | avg_loss.ne(0), 50)
    data["BB_Upper"] = data["SMA_20"] + 2 * close.rolling(20).std()
    data["BB_Lower"] = data["SMA_20"] - 2 * close.rolling(20).std()
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR_14"] = true_range.rolling(14).mean()
    data["Volatility_20"] = data["Return_1d"].rolling(20).std() * np.sqrt(252)
    data["Volume_SMA_20"] = data["Volume"].rolling(20).mean()
    data["Volume_Ratio"] = data["Volume"] / data["Volume_SMA_20"].replace(0, np.nan)
    for lag in (1, 2, 3, 5, 10):
        data[f"Close_Lag_{lag}"] = close.shift(lag)
        data[f"Return_Lag_{lag}"] = data["Return_1d"].shift(lag)
    return data.replace([np.inf, -np.inf], np.nan)


@dataclass
class PredictionResult:
    predicted_price: float
    target_date: pd.Timestamp
    test_results: pd.DataFrame
    metrics: dict[str, float]


def train_price_model(prices: pd.DataFrame, horizon: int = 5) -> PredictionResult:
    """Train a chronological holdout model for the selected future horizon."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one day.")
    featured = engineer_features(prices)
    features = featured.drop(columns=list(prices.columns), errors="ignore")
    features["Close"] = featured["Close"]
    available_columns = features.columns[features.notna().mean() >= 0.6]
    features = features.loc[:, available_columns]
    features = features.dropna()
    target = featured["Close"].shift(-horizon).reindex(features.index)
    dataset = features.join(target.rename("Target")).dropna()

    if len(dataset) < 60:
        raise ValueError("Not enough clean history to train a model; select a longer history period.")

    feature_columns = list(features.columns)
    split = int(len(dataset) * 0.8)
    train_end = split - horizon
    if train_end < 30 or len(dataset) - split < 10:
        raise ValueError("Not enough observations for a chronological train/test evaluation.")

    train = dataset.iloc[:train_end]
    test = dataset.iloc[split:]
    model = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=120,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(train[feature_columns], train["Target"])
    predictions = model.predict(test[feature_columns])
    baseline = test["Close"].to_numpy()
    actual = test["Target"].to_numpy()
    model_direction = np.sign(predictions - baseline)
    actual_direction = np.sign(actual - baseline)

    results = pd.DataFrame(
        {
            "Actual": actual,
            "Predicted": predictions,
            "Naive baseline": baseline,
        },
        index=test.index,
    )
    metrics = {
        "MAE": float(mean_absolute_error(actual, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predictions))),
        "Baseline MAE": float(mean_absolute_error(actual, baseline)),
        "Directional accuracy": float(np.mean(model_direction == actual_direction)),
    }

    latest = features.iloc[[-1]]
    predicted_price = float(model.predict(latest[feature_columns])[0])
    target_date = pd.Timestamp(prices.index[-1]) + pd.offsets.BDay(horizon)
    return PredictionResult(predicted_price, target_date, results, metrics)


def prophet_forecast(prices: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """Fit Prophet to daily closing prices and return its future forecast."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one day.")
    try:
        from prophet import Prophet
    except ImportError as error:
        raise RuntimeError(
            "Prophet is not installed. Install the project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    training = pd.DataFrame(
        {
            "ds": pd.to_datetime(prices.index).tz_localize(None),
            "y": prices["Close"].to_numpy(),
        }
    )
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=len(training) >= 365,
        uncertainty_samples=500,
    )
    model.fit(training)
    future = model.make_future_dataframe(periods=horizon, freq="D")
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def historical_risk(returns: pd.Series, portfolio_value: float, confidence: float = 0.95) -> dict[str, float]:
    """Calculate historical one-day VaR and expected shortfall."""
    clean_returns = returns.dropna()
    if len(clean_returns) < 20:
        raise ValueError("At least 20 daily returns are needed for historical risk estimates.")
    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be greater than zero.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    quantile = float(clean_returns.quantile(1 - confidence))
    tail = clean_returns.loc[clean_returns <= quantile]
    var_return = -quantile
    cvar_return = -float(tail.mean())
    return {
        "VaR return": var_return,
        "CVaR return": cvar_return,
        "VaR amount": var_return * portfolio_value,
        "CVaR amount": cvar_return * portfolio_value,
        "Annualized volatility": float(clean_returns.std() * np.sqrt(252)),
        "Maximum drawdown": float((1 + clean_returns).cumprod().div((1 + clean_returns).cumprod().cummax()).sub(1).min()),
    }


def optimize_portfolio(returns: pd.DataFrame, risk_free_rate: float = 0.02) -> pd.DataFrame:
    """Find long-only maximum-Sharpe weights using historical daily returns."""
    clean_returns = returns.dropna(axis=0, how="any")
    if clean_returns.shape[1] < 2:
        raise ValueError("Select at least two assets for portfolio optimization.")
    if len(clean_returns) < 60:
        raise ValueError("At least 60 overlapping daily returns are needed for optimization.")

    annual_returns = clean_returns.mean().to_numpy() * 252
    covariance = clean_returns.cov().to_numpy() * 252
    count = len(annual_returns)

    def negative_sharpe(weights: np.ndarray) -> float:
        expected = float(weights @ annual_returns)
        volatility = float(np.sqrt(max(weights @ covariance @ weights, 1e-12)))
        return -(expected - risk_free_rate) / volatility

    solution = minimize(
        negative_sharpe,
        np.full(count, 1 / count),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1},
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not solution.success:
        raise RuntimeError(f"Portfolio optimization did not converge: {solution.message}")
    return pd.DataFrame({"Ticker": clean_returns.columns, "Weight": solution.x}).sort_values(
        "Weight", ascending=False, ignore_index=True
    )
