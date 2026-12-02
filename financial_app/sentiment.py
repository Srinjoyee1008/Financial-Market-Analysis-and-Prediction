from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def score_headlines(articles: list[dict[str, str]]) -> list[dict[str, str | float]]:
    analyzer = SentimentIntensityAnalyzer()
    scored: list[dict[str, str | float]] = []
    for article in articles:
        score = analyzer.polarity_scores(article["title"])["compound"]
        label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
        scored.append({**article, "score": score, "sentiment": label})
    return scored
