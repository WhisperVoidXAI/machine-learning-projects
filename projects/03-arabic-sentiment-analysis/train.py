"""Arabic tweet sentiment analysis: lexicon scoring + a BiLSTM trained on the lexicon's labels.

1. Clean, normalise, remove stopwords and stem ~23k Arabic tweets.
2. Score every tweet with a weighted sentiment lexicon (positive / negative / neutral).
3. Train a bidirectional LSTM on those labels (weak supervision). Unlike the lexicon, the
   network learns from context, so it can also score tweets that contain no lexicon word.
4. Save metrics, the model, a polarity chart, an Arabic word cloud and a confusion matrix.

    python train.py              # full run
    python train.py --quick      # 2 epochs on 3,000 tweets
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sentiment import LABELS, SentimentLexicon
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from shared import arabic
from shared.plotting import arabic_label, confusion_matrix_figure, history_figure, plt, save
from shared.text_models import LSTMClassifier, Vocabulary, predict_proba, save_model, train_classifier

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 42
MAX_LEN = 40


def load_tweets(limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(DATA / "tweets.csv", encoding="utf-8-sig", usecols=["tweet"]).dropna()
    if limit:
        df = df.sample(min(limit, len(df)), random_state=SEED)
    df["tokens"] = df["tweet"].map(arabic.tokenize)
    df["text"] = df["tokens"].map(" ".join)
    # drop empty and duplicate tweets *before* splitting, so the test set never contains training tweets
    return df[df["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)


def word_cloud(tokens: list[list[str]], path: Path) -> None:
    try:
        from wordcloud import WordCloud
    except ImportError:
        print("wordcloud not installed: skipping the word cloud")
        return
    freqs = Counter(arabic_label(tok) for toks in tokens for tok in toks)
    font = str(HERE / "assets" / "DroidSansMono.ttf")
    cloud = WordCloud(font_path=font, width=1000, height=500, background_color="white", max_words=150,
                      random_state=SEED)  # fmt: skip
    cloud = cloud.generate_from_frequencies(freqs)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    lexicon = SentimentLexicon.from_csv(DATA / "positive_words.csv", DATA / "negative_words.csv")
    tweets = load_tweets(3000 if args.quick else None)
    tweets["lexicon_score"] = tweets["tokens"].map(lexicon.score)
    tweets["polarity"] = tweets["lexicon_score"].map(SentimentLexicon.label)
    distribution = tweets["polarity"].value_counts().reindex(LABELS, fill_value=0)
    print(f"{len(tweets)} unique tweets, lexicon of {len(lexicon)} stems\n{distribution.to_string()}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(distribution.values, labels=LABELS, autopct="%1.1f%%", colors=["tab:red", "tab:gray", "tab:green"],
           explode=[0.04] * 3, textprops={"fontsize": 12})  # fmt: skip
    ax.set_title("Tweet polarity (lexicon)")
    save(fig, out / "polarity_distribution.png")
    word_cloud(tweets["tokens"].tolist(), out / "wordcloud.png")

    y = tweets["polarity"].map(LABELS.index).to_numpy()
    idx_train, idx_test = train_test_split(np.arange(len(tweets)), test_size=0.2, stratify=y, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_train, test_size=0.1, stratify=y[idx_train], random_state=SEED)
    texts = tweets["text"].tolist()
    vocab = Vocabulary.build([texts[i] for i in idx_train], max_size=20_000, min_freq=2)

    def tensors(idx):
        return vocab.encode([texts[i] for i in idx], MAX_LEN), torch.tensor(y[idx])

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = tensors(idx_train), tensors(idx_val), tensors(idx_test)
    counts = np.bincount(y[idx_train], minlength=3)
    class_weights = torch.tensor(len(idx_train) / (3 * np.maximum(counts, 1)), dtype=torch.float32)

    model = LSTMClassifier(len(vocab), n_classes=3)
    result = train_classifier(model, x_tr, y_tr, x_va, y_va, epochs=2 if args.quick else args.epochs,
                              class_weights=class_weights)  # fmt: skip
    save(history_figure(result.history, "BiLSTM sentiment model"), out / "training_history.png")

    pred = predict_proba(model, x_te).argmax(1)
    report = classification_report(y_te, pred, target_names=LABELS, digits=3, output_dict=True, zero_division=0)
    print(classification_report(y_te, pred, target_names=LABELS, digits=3, zero_division=0))
    cm = confusion_matrix(y_te, pred, labels=range(3))
    save(confusion_matrix_figure(cm, LABELS, "BiLSTM vs lexicon labels (test set)"), out / "confusion_matrix.png")

    save_model(model, vocab, LABELS, MAX_LEN, out / "model")
    metrics = {"tweets": len(tweets), "lexicon_stems": len(lexicon), "label_distribution": distribution.to_dict(),
               "test_accuracy": report["accuracy"], "test_macro_f1": report["macro avg"]["f1-score"],
               "best_epoch": result.best_epoch}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
