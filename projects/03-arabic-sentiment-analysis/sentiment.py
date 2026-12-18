"""Lexicon-based Arabic sentiment scoring.

Each lexicon entry is processed exactly like the tweets (clean → normalise → stem), so a word
in the lexicon matches its inflected forms in tweets. (The original notebook compared raw lexicon
words with *stemmed* tweet tokens, so most words could never match.)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared import arabic

LABELS = ["negative", "neutral", "positive"]


class SentimentLexicon:
    def __init__(self, weights: dict[str, int]):
        self.weights = weights  # processed token or "token token" phrase → polarity (−3 … +3)

    @classmethod
    def from_csv(cls, positive: Path, negative: Path) -> SentimentLexicon:
        entries: dict[str, list[int]] = {}
        for path in (positive, negative):
            df = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["word", "polarity"])
            for word, polarity in zip(df["word"], df["polarity"].astype(int), strict=True):
                key = arabic.preprocess(word, remove_stopwords=False)
                if key:
                    entries.setdefault(key, []).append(polarity)
        # many words share a stem (ممتاز / ممتازة / ممتازين): average them instead of adding them up,
        # so a stem listed in both files cancels out and no stem gets an inflated weight
        weights = {k: round(sum(v) / len(v)) for k, v in entries.items()}
        return cls({k: w for k, w in weights.items() if w != 0})

    def score(self, tokens: list[str]) -> int:
        bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        return sum(self.weights.get(t, 0) for t in tokens) + sum(self.weights.get(b, 0) for b in bigrams)

    @staticmethod
    def label(score: int) -> str:
        return "positive" if score > 0 else "negative" if score < 0 else "neutral"

    def __len__(self) -> int:
        return len(self.weights)
