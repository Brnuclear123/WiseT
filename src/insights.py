"""
Geração de insights (sentimento simples, top termos).
"""

from __future__ import annotations
import logging
from typing import Dict, Any
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

logger = logging.getLogger("wiset.insights")


class InsightGenerator:
    def __init__(self) -> None:
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon")
        self.vader = SentimentIntensityAnalyzer()

    def sentiment_row(self, text: str) -> Dict[str, Any]:
        """
        Usa VADER (melhor em EN). Para PT, ainda dá um sinal útil.
        """
        scores = self.vader.polarity_scores(text or "")
        compound = scores.get("compound", 0.0)
        if compound >= 0.15:
            label = "satisfeito"
        elif compound <= -0.15:
            label = "insatisfeito"
        else:
            label = "neutro"
        return {"sentiment_score": compound, "sentiment_label": label}

    def enrich_with_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        sentiments = [self.sentiment_row(t) for t in (df["text"].fillna("").tolist())]
        sent_df = pd.DataFrame(sentiments)
        out = pd.concat([df.reset_index(drop=True), sent_df], axis=1)
        return out

    def summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        counts = df["sentiment_label"].value_counts(dropna=False).to_dict()
        return {"distribution": counts}