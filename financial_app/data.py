from __future__ import annotations

from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import pandas as pd
import yfinance as yf


OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def clean_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV values, repair short gaps, and remove invalid rows."""
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [str(column).strip().title() for column in data.columns]
    data = data.loc[:, ~data.columns.duplicated()]

    missing = set(OHLCV_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Market data is missing required columns: {', '.join(sorted(missing))}")

    data = data.loc[:, list(OHLCV_COLUMNS)]
    data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()].sort_index()
    data = data.loc[~data.index.duplicated(keep="last")]

    for column in OHLCV_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([float("inf"), float("-inf")], pd.NA)
    data.loc[data["Close"] <= 0, "Close"] = pd.NA
    data["Close"] = data["Close"].ffill(limit=2)
    data = data.dropna(subset=["Close"])

    for column in ("Open", "High", "Low"):
        data[column] = data[column].fillna(data["Close"])
    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)

    data["High"] = data[["Open", "High", "Low", "Close"]].max(axis=1)
    data["Low"] = data[["Open", "High", "Low", "Close"]].min(axis=1)
    return data.astype(float)


def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Download and clean adjusted daily prices through yfinance."""
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Enter a stock or cryptocurrency ticker.")

    raw = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No historical data was returned for {symbol}. Check the ticker and connection.")

    if isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if symbol in raw.columns.get_level_values(level):
                raw = raw.xs(symbol, axis=1, level=level, drop_level=True)
                break
    return clean_ohlcv(raw)


def fetch_news(ticker: str, limit: int = 20) -> list[dict[str, str]]:
    """Read recent headlines from Yahoo Finance's public RSS feed."""
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Enter a ticker before requesting news.")
    url = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline"
        f"?s={quote(symbol)}&region=US&lang=en-US"
    )
    request = Request(url, headers={"User-Agent": "FinancialMarketDashboard/1.0"})
    try:
        with urlopen(request, timeout=12) as response:
            root = ET.fromstring(response.read())
    except (URLError, TimeoutError, ET.ParseError) as error:
        raise RuntimeError(f"Could not retrieve financial news: {error}") from error

    articles: list[dict[str, str]] = []
    for item in root.findall(".//item")[:limit]:
        title = item.findtext("title", default="").strip()
        if title:
            articles.append(
                {
                    "title": title,
                    "link": item.findtext("link", default="").strip(),
                    "published": item.findtext("pubDate", default="").strip(),
                    "source": item.findtext("source", default="Yahoo Finance").strip(),
                }
            )
    return articles
