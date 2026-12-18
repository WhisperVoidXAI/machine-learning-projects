"""Classify Arabic tweets into 7 topics and compare two approaches on the same split.

Topics: Business, Economy, News, Politics, Social, Sports, Technology (~25k labelled tweets,
~15k after removing duplicates and retweets).

  * TF-IDF (word 1–2-grams + character 2–5-grams) + logistic regression — the production model;
  * a bidirectional LSTM in PyTorch (the deep-learning approach of the original project).

Fixes compared with the original notebook:
  * the data is split *before* any balancing. The original over-sampled the whole dataset first,
    so copies of the same tweet ended up in both training and test sets and inflated the scores;
    class imbalance is now handled with class weights computed on the training split only;
  * duplicate tweets are removed before splitting;
  * text is processed by the same function at training and prediction time.

    python train.py              # full run
    python train.py --quick      # 2 epochs on 4,000 tweets
    python classify_user.py data/examples/user_tweets_large.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_union

from shared import arabic
from shared.plotting import confusion_matrix_figure, history_figure, plt, save
from shared.text_models import LSTMClassifier, Vocabulary, predict_proba, save_model, train_classifier

HERE = Path(__file__).resolve().parent
SEED = 42
MAX_LEN = 40


def load_tweets(limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(HERE / "data" / "tweets.csv", encoding="utf-8-sig", usecols=["tweet", "topic"]).dropna()
    df["topic"] = df["topic"].str.strip()
    if limit:
        df = df.sample(min(limit, len(df)), random_state=SEED)
    df["clean"] = df["tweet"].map(arabic.clean)  # normalised text (TF-IDF model)
    df["text"] = df["tweet"].map(arabic.preprocess)  # + stopword removal and stemming (BiLSTM)
    return df[df["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)


def tfidf_model() -> Pipeline:
    """Word n-grams capture topic vocabulary; character n-grams cope with Arabic morphology and typos."""
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200_000),
    )
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(C=5, max_iter=3000, class_weight="balanced"))])  # fmt: skip


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    df = load_tweets(4000 if args.quick else None)
    classes = sorted(df["topic"].unique())
    y = df["topic"].map(classes.index).to_numpy()
    print(f"{len(df)} unique tweets\n{df['topic'].value_counts().to_string()}")

    fig, ax = plt.subplots(figsize=(8, 4))
    df["topic"].value_counts().plot.bar(ax=ax, color="tab:blue")
    ax.set(title="Tweets per topic", ylabel="tweets")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, out / "topic_distribution.png")

    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_train, test_size=0.1, stratify=y[idx_train], random_state=SEED)
    texts = df["text"].tolist()
    vocab = Vocabulary.build([texts[i] for i in idx_train], max_size=30_000, min_freq=2)

    def tensors(idx):
        return vocab.encode([texts[i] for i in idx], MAX_LEN), torch.tensor(y[idx])

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = tensors(idx_train), tensors(idx_val), tensors(idx_test)
    counts = np.bincount(y[idx_train], minlength=len(classes))
    class_weights = torch.tensor(len(idx_train) / (len(classes) * counts), dtype=torch.float32)

    model = LSTMClassifier(len(vocab), n_classes=len(classes), embed_dim=128, hidden=128, dropout=0.4)
    result = train_classifier(model, x_tr, y_tr, x_va, y_va, epochs=2 if args.quick else args.epochs,
                              class_weights=class_weights, patience=3)  # fmt: skip
    save(history_figure(result.history, "BiLSTM topic classifier"), out / "training_history.png")

    lstm_pred = predict_proba(model, x_te).argmax(1)
    save_model(model, vocab, classes, MAX_LEN, out / "model")

    print("training TF-IDF + logistic regression …")
    clean = df["clean"].to_numpy()
    tfidf = tfidf_model().fit(clean[idx_train], y[idx_train])
    tfidf_pred = tfidf.predict(clean[idx_test])
    joblib.dump({"pipeline": tfidf, "classes": classes}, out / "tfidf_model.joblib", compress=3)

    reports = {}
    for name, pred in [("TF-IDF + logistic regression", tfidf_pred), ("BiLSTM", lstm_pred)]:
        reports[name] = classification_report(y_te, pred, target_names=classes, digits=3, output_dict=True,
                                              zero_division=0)  # fmt: skip
        print(f"\n== {name} ==")
        print(classification_report(y_te, pred, target_names=classes, digits=3, zero_division=0))
    comparison = pd.DataFrame(
        {
            name: {
                "accuracy": r["accuracy"],
                "macro_f1": r["macro avg"]["f1-score"],
                "weighted_f1": r["weighted avg"]["f1-score"],
            }
            for name, r in reports.items()
        }
    ).T
    comparison.round(4).to_csv(out / "model_comparison.csv")
    print(comparison.round(4).to_string())

    best = comparison["macro_f1"].idxmax()
    best_pred = tfidf_pred if best.startswith("TF-IDF") else lstm_pred
    cm = confusion_matrix(y_te, best_pred, labels=range(len(classes)))
    save(confusion_matrix_figure(cm, classes, f"{best} — test set"), out / "confusion_matrix.png")
    pd.DataFrame(reports[best]).T.round(4).to_csv(out / "classification_report.csv")

    metrics = {
        "tweets": len(df),
        "classes": classes,
        "best_model": best,
        "models": comparison.round(4).to_dict(orient="index"),
        "lstm_best_epoch": result.best_epoch,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
