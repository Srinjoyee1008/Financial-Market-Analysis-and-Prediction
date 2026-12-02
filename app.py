from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from financial_app.analytics import (
    engineer_features,
    historical_risk,
    optimize_portfolio,
    prophet_forecast,
    train_price_model,
)
from financial_app.data import fetch_history, fetch_news
from financial_app.sentiment import score_headlines


st.set_page_config(page_title="Market Lens", page_icon="📈", layout="wide")
st.title("Market Lens")
st.caption("Local financial market analysis · Educational use only, not investment advice.")

with st.sidebar:
    st.header("Analysis settings")
    ticker = st.text_input("Stock or crypto ticker", value="NVDA").strip().upper()
    period = st.selectbox("History", ["6mo", "1y", "2y", "5y", "10y"], index=2)
    horizon = st.slider("ML prediction horizon (business days)", 1, 30, 5)
    portfolio_value = st.number_input("Portfolio value", min_value=100.0, value=10000.0, step=100.0)
    portfolio_symbols = st.text_input("Portfolio tickers (comma separated)", value="NVDA, MSFT, SPY")
    refresh = st.button("Refresh market data", type="primary")


@st.cache_data(ttl=900, show_spinner=False)
def load_history(symbol: str, selected_period: str) -> pd.DataFrame:
    return fetch_history(symbol, selected_period)


@st.cache_data(ttl=900, show_spinner=False)
def load_news(symbol: str) -> list[dict[str, str]]:
    return fetch_news(symbol)


if refresh:
    load_history.clear()
    load_news.clear()

if not ticker:
    st.info("Enter a ticker in the sidebar to begin.")
    st.stop()

try:
    with st.spinner(f"Loading {ticker} market data..."):
        prices = load_history(ticker, period)
except Exception as error:
    st.error(f"Could not load market data: {error}")
    st.stop()

features = engineer_features(prices)
latest_price = float(prices["Close"].iloc[-1])
previous_price = float(prices["Close"].iloc[-2])
daily_change = latest_price / previous_price - 1 if previous_price else 0.0
metrics = st.columns(4)
metrics[0].metric("Latest close", f"${latest_price:,.2f}", f"{daily_change:+.2%}")
metrics[1].metric("History rows", f"{len(prices):,}")
metrics[2].metric("Last updated", prices.index[-1].strftime("%Y-%m-%d"))
metrics[3].metric("RSI (14)", f"{features['RSI_14'].iloc[-1]:.1f}")

overview_tab, forecast_tab, risk_tab, portfolio_tab, news_tab = st.tabs(
    ["Market overview", "Forecast & evaluation", "Risk (VaR)", "Portfolio", "News sentiment"]
)

with overview_tab:
    st.subheader(f"{ticker} adjusted daily prices")
    chart = go.Figure()
    chart.add_trace(go.Candlestick(
        x=prices.index, open=prices["Open"], high=prices["High"], low=prices["Low"],
        close=prices["Close"], name="Price"
    ))
    chart.add_trace(go.Scatter(x=features.index, y=features["SMA_20"], name="SMA 20", line={"width": 1}))
    chart.add_trace(go.Scatter(x=features.index, y=features["SMA_50"], name="SMA 50", line={"width": 1}))
    chart.update_layout(height=520, xaxis_rangeslider_visible=False, yaxis_title="Price")
    st.plotly_chart(chart, width="stretch")
    indicator_left, indicator_right = st.columns(2)
    indicator_left.plotly_chart(
        go.Figure(go.Scatter(x=features.index, y=features["RSI_14"], name="RSI 14"))
        .add_hline(y=70, line_dash="dash").add_hline(y=30, line_dash="dash")
        .update_layout(height=260, title="Relative Strength Index"),
        width="stretch",
    )
    indicator_right.plotly_chart(
        go.Figure(go.Bar(x=features.index, y=features["MACD"] - features["MACD_Signal"], name="MACD histogram"))
        .update_layout(height=260, title="MACD"),
        width="stretch",
    )
    with st.expander("Cleaned OHLCV data"):
        st.dataframe(prices.sort_index(ascending=False), width="stretch")

with forecast_tab:
    st.subheader("Machine-learning price estimate")
    try:
        prediction = train_price_model(prices, horizon)
        result_cols = st.columns(4)
        result_cols[0].metric(
            f"Estimate for {prediction.target_date:%Y-%m-%d}",
            f"${prediction.predicted_price:,.2f}",
            f"{prediction.predicted_price / latest_price - 1:+.2%}",
        )
        result_cols[1].metric("Holdout MAE", f"${prediction.metrics['MAE']:,.2f}")
        result_cols[2].metric("Holdout RMSE", f"${prediction.metrics['RMSE']:,.2f}")
        result_cols[3].metric("Directional accuracy", f"{prediction.metrics['Directional accuracy']:.1%}")
        st.caption(
            f"Naive baseline MAE: ${prediction.metrics['Baseline MAE']:,.2f}. "
            "The chronological holdout excludes the forecast horizon between training and test rows."
        )
        if prediction.metrics["MAE"] >= prediction.metrics["Baseline MAE"]:
            st.warning("The model did not beat the naive last-price baseline on this holdout; treat its estimate with extra caution.")
        evaluation_chart = go.Figure()
        evaluation_chart.add_trace(go.Scatter(x=prediction.test_results.index, y=prediction.test_results["Actual"], name="Actual"))
        evaluation_chart.add_trace(go.Scatter(x=prediction.test_results.index, y=prediction.test_results["Predicted"], name="Model"))
        evaluation_chart.add_trace(go.Scatter(x=prediction.test_results.index, y=prediction.test_results["Naive baseline"], name="Naive baseline", line={"dash": "dot"}))
        evaluation_chart.update_layout(height=380, title="Out-of-sample model evaluation")
        st.plotly_chart(evaluation_chart, width="stretch")
    except Exception as error:
        st.error(f"Machine-learning estimate unavailable: {error}")

    st.subheader("Prophet time-series forecast")
    forecast_days = st.slider("Prophet forecast days", 7, 90, 30, key="prophet_horizon")
    if st.button("Run Prophet forecast"):
        try:
            with st.spinner("Fitting Prophet locally..."):
                forecast = prophet_forecast(prices, forecast_days)
            future = forecast.loc[forecast["ds"] > pd.Timestamp(prices.index[-1]).tz_localize(None)]
            prophet_chart = go.Figure()
            prophet_chart.add_trace(go.Scatter(x=prices.index, y=prices["Close"], name="Historical close"))
            prophet_chart.add_trace(go.Scatter(x=future["ds"], y=future["yhat"], name="Prophet forecast"))
            prophet_chart.add_trace(go.Scatter(
                x=pd.concat([future["ds"], future["ds"].iloc[::-1]]),
                y=pd.concat([future["yhat_upper"], future["yhat_lower"].iloc[::-1]]),
                fill="toself", fillcolor="rgba(99,110,250,0.15)", line={"color": "rgba(255,255,255,0)"},
                name="Forecast interval",
            ))
            prophet_chart.update_layout(height=420, title="Prophet forecast with uncertainty interval")
            st.plotly_chart(prophet_chart, width="stretch")
        except Exception as error:
            st.error(f"Prophet forecast unavailable: {error}")

with risk_tab:
    st.subheader("Historical one-day downside risk")
    confidence = st.select_slider("Confidence level", options=[0.90, 0.95, 0.99], value=0.95)
    try:
        risk = historical_risk(prices["Close"].pct_change(), portfolio_value, confidence)
        risk_columns = st.columns(4)
        risk_columns[0].metric(f"{confidence:.0%} VaR", f"${risk['VaR amount']:,.2f}", f"{risk['VaR return']:.2%} of value")
        risk_columns[1].metric(f"{confidence:.0%} CVaR", f"${risk['CVaR amount']:,.2f}", f"{risk['CVaR return']:.2%} of value")
        risk_columns[2].metric("Annualized volatility", f"{risk['Annualized volatility']:.2%}")
        risk_columns[3].metric("Maximum drawdown", f"{risk['Maximum drawdown']:.2%}")
        st.caption("Historical estimates use observed daily returns; they are not guarantees of future losses.")
    except Exception as error:
        st.error(f"Risk calculation unavailable: {error}")

with portfolio_tab:
    st.subheader("Long-only maximum-Sharpe allocation")
    symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in portfolio_symbols.split(",") if symbol.strip()))
    if st.button("Optimize portfolio"):
        if len(symbols) < 2:
            st.warning("Enter at least two comma-separated tickers.")
        else:
            try:
                with st.spinner("Downloading asset histories and optimizing weights..."):
                    asset_prices = {symbol: fetch_history(symbol, period)["Close"] for symbol in symbols}
                    returns = pd.DataFrame(asset_prices).pct_change().dropna()
                    weights = optimize_portfolio(returns)
                left, right = st.columns(2)
                left.plotly_chart(
                    go.Figure(go.Pie(labels=weights["Ticker"], values=weights["Weight"], hole=0.45))
                    .update_layout(title="Suggested historical weights"),
                    width="stretch",
                )
                right.dataframe(
                    weights.assign(Weight=weights["Weight"].map(lambda value: f"{value:.1%}")),
                    width="stretch",
                    hide_index=True,
                )
                st.caption("Uses historical daily returns and long-only weights; past performance does not predict future results.")
            except Exception as error:
                st.error(f"Portfolio optimization unavailable: {error}")
    else:
        st.info("Enter at least two stock or crypto tickers, then select Optimize portfolio.")

with news_tab:
    st.subheader(f"Recent headlines about {ticker}")
    try:
        articles = score_headlines(load_news(ticker))
        if not articles:
            st.info("No headlines were returned for this ticker.")
        else:
            average_score = sum(float(article["score"]) for article in articles) / len(articles)
            overall = "Positive" if average_score >= 0.05 else "Negative" if average_score <= -0.05 else "Neutral"
            st.metric("Average headline sentiment", overall, f"{average_score:+.3f} compound score")
            for article in articles:
                st.markdown(
                    f"- **{article['sentiment']} ({float(article['score']):+.2f})** · "
                    f"[{article['title']}]({article['link']})  \n"
                    f"  {article['published']} · {article['source']}"
                )
            st.caption("Sentiment is estimated from headline text with VADER; it does not assess article content.")
    except Exception as error:
        st.error(f"News sentiment unavailable: {error}")
