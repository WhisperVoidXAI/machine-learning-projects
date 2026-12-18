"""Profile a Twitter user's interests: classify each of their tweets and chart the topic mix.

    python classify_user.py data/examples/user_tweets_large.csv
    python classify_user.py my_tweets.csv --output-dir reports/

The CSV needs a ``tweet`` column. Writes ``<name>_classified.csv`` (topic + confidence for each
tweet) and ``<name>_topics.png`` (share of each topic).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import pandas as pd

from shared import arabic
from shared.plotting import plt, save
from shared.text_models import load_model, predict_proba

HERE = Path(__file__).resolve().parent


def classify(texts: list[str], model: str = "tfidf", results_dir: Path = HERE / "results") -> pd.DataFrame:
    """Topic + confidence for each text. ``model`` is "tfidf" (default, more accurate) or "lstm"."""
    if model == "tfidf":
        bundle = joblib.load(results_dir / "tfidf_model.joblib")
        classes, processed = bundle["classes"], [arabic.clean(t) for t in texts]
        proba = bundle["pipeline"].predict_proba(processed)
    else:
        net, vocab, classes, max_len = load_model(results_dir / "model")
        processed = [arabic.preprocess(t) for t in texts]
        proba = predict_proba(net, vocab.encode(processed, max_len))
    return pd.DataFrame({
        "tweet": texts,
        "topic": [classes[i] if p else "" for i, p in zip(proba.argmax(1), processed, strict=True)],
        "confidence": [round(float(c), 3) if p else None for c, p in zip(proba.max(1), processed, strict=True)],
    })  # fmt: skip


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", choices=["tfidf", "lstm"], default="tfidf")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: next to the input file")
    args = parser.parse_args(argv)

    tweets = pd.read_csv(args.csv, encoding="utf-8-sig")["tweet"].astype(str).tolist()
    result = classify(tweets, args.model, args.results_dir)
    out = args.output_dir or args.csv.parent
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"{args.csv.stem}_classified.csv", index=False, encoding="utf-8-sig")

    shares = result.loc[result["topic"] != "", "topic"].value_counts(normalize=True)
    print(f"{len(result)} tweets — topic profile:\n{(shares * 100).round(1).to_string()}")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(shares.values, labels=shares.index, autopct="%1.1f%%", startangle=90)
    ax.set_title(f"Topics in {args.csv.name}")
    save(fig, out / f"{args.csv.stem}_topics.png")
    return result


if __name__ == "__main__":
    main()
