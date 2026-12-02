# Market Lens

A local Python dashboard for historical stock and cryptocurrency analysis. It downloads daily prices from Yahoo Finance, cleans the OHLCV data, computes technical indicators, trains and evaluates a chronological machine-learning model, fits a Prophet forecast, estimates historical downside risk, optimizes long-only portfolio weights, and scores recent Yahoo Finance headlines.

The app runs on the computer that starts it. It does not deploy to or require Azure. Internet access is needed to retrieve market prices and news.

## Run on Windows

Python 3.14 or newer is recommended.

```powershell
cd "C:\Users\DELL\OneDrive\Desktop\MONEY\Financial Market Analysis and Prediction"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints (normally `http://localhost:8501`). Enter a market ticker such as `MSFT`, `NVDA`, or `BTC-USD`. Set `History` long enough to support indicators and forecasting. Portfolio optimization needs at least two tickers.

## What it provides

- Adjusted daily OHLCV history, short-gap cleanup, and moving-average, RSI, MACD, Bollinger, ATR, return, and volatility indicators.
- A gradient-boosting price estimate at the selected business-day horizon, evaluated against a chronological holdout and a naive last-price baseline.
- Prophet time-series forecast with an uncertainty interval.
- Historical one-day VaR, expected shortfall (CVaR), annualized volatility, and maximum drawdown.
- Long-only maximum-Sharpe portfolio weights from historical returns.
- Recent Yahoo Finance RSS headlines with VADER headline sentiment.

Forecasts, sentiment, and risk estimates are educational analysis tools, not financial advice or reliable guarantees of future results. Market data and the news feed are supplied by Yahoo Finance and may be delayed or unavailable.

## Tests

```powershell
python -m unittest discover -s tests -v
```
