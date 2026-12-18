"""Score Arabic text with both the sentiment lexicon and the trained BiLSTM.

python predict.py "الخدمة ممتازة والموظفين رائعين" "تجربة سيئة جدا"
python predict.py --csv my_tweets.csv          # a CSV with a `tweet` column
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sentiment import SentimentLexicon

from shared import arabic
from shared.text_models import load_model, predict_proba

HERE = Path(__file__).resolve().parent


def analyse(texts: list[str], model_dir: Path = HERE / "results" / "model") -> pd.DataFrame:
    lexicon = SentimentLexicon.from_csv(HERE / "data" / "positive_words.csv", HERE / "data" / "negative_words.csv")
    model, vocab, labels, max_len = load_model(model_dir)
    tokens = [arabic.tokenize(t) for t in texts]
    proba = predict_proba(model, vocab.encode([" ".join(t) for t in tokens], max_len))
    return pd.DataFrame({
        "text": texts,
        "lexicon_score": [lexicon.score(t) for t in tokens],
        "lexicon": [SentimentLexicon.label(lexicon.score(t)) for t in tokens],
        "model": [labels[i] for i in proba.argmax(1)],
        "confidence": proba.max(1).round(3),
    })  # fmt: skip


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--model-dir", type=Path, default=HERE / "results" / "model")
    args = parser.parse_args(argv)
    texts = pd.read_csv(args.csv)["tweet"].astype(str).tolist() if args.csv else args.texts
    if not texts:
        parser.error("give some text or --csv")
    result = analyse(texts, args.model_dir)
    with pd.option_context("display.max_colwidth", 60, "display.width", 160):
        print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    main()
