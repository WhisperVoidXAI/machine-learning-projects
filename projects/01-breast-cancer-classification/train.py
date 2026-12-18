"""Breast tumour classification (benign vs malignant) on the Wisconsin Diagnostic dataset.

Compares four classifiers with stratified 5-fold cross-validation on the training set,
selects the best by ROC-AUC, evaluates it once on a held-out test set and saves the model,
metrics and figures to ``results/``.

    python train.py              # full run
    python train.py --quick      # fast check (fewer folds)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # make `shared` importable

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shared.plotting import confusion_matrix_figure, plt, save

HERE = Path(__file__).resolve().parent
SEED = 42


def candidate_models() -> dict[str, Pipeline]:
    def pipe(model):
        return Pipeline([("scaler", StandardScaler()), ("model", model)])

    return {
        "Gaussian Naive Bayes": pipe(GaussianNB()),
        "Logistic Regression": pipe(LogisticRegression(max_iter=5000, C=1.0)),
        "SVM (RBF kernel)": pipe(SVC(kernel="rbf", C=3.0, probability=True, random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=SEED)),
    }


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    data = load_breast_cancer(as_frame=True)
    # sklearn encodes malignant=0, benign=1; flip so that "1 = malignant" (the positive, clinically important class)
    y = (1 - data.target).rename("malignant")
    return data.data, y, ["benign", "malignant"]


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--quick", action="store_true", help="3 folds instead of 5")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    X, y, labels = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"{len(X)} samples, {X.shape[1]} features | train {len(X_train)} / test {len(X_test)}")

    cv = StratifiedKFold(n_splits=3 if args.quick else 5, shuffle=True, random_state=SEED)
    cv_rows = []
    for name, model in candidate_models().items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=["roc_auc", "accuracy", "recall"])
        cv_rows.append({"model": name, "roc_auc": scores["test_roc_auc"].mean(), "roc_auc_std":
                        scores["test_roc_auc"].std(), "accuracy": scores["test_accuracy"].mean(),
                        "recall": scores["test_recall"].mean()})  # fmt: skip
    leaderboard = pd.DataFrame(cv_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    print("\nCross-validation (training set):\n" + leaderboard.round(4).to_string(index=False))
    leaderboard.to_csv(out / "cv_leaderboard.csv", index=False)

    best_name = leaderboard.loc[0, "model"]
    best = candidate_models()[best_name].fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "best_model": best_name,
        "test_accuracy": accuracy_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, proba),
        "test_recall_malignant": recall_score(y_test, pred),
        "test_f1_malignant": f1_score(y_test, pred),
    }
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, pred, target_names=labels, digits=3))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion_matrix(y_test, pred)
    save(confusion_matrix_figure(cm, labels, f"{best_name} — test set"), out / "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        RocCurveDisplay.from_predictions(y_test, model.predict_proba(X_test)[:, 1], name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves on the test set")
    save(fig, out / "roc_curves.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts().sort_index()
    ax.bar(labels, counts.values, color=["tab:green", "tab:red"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Class distribution")
    save(fig, out / "class_distribution.png")

    joblib.dump({"model": best, "features": list(X.columns), "labels": labels}, out / "model.joblib")
    print(f"saved model, metrics and figures to {out}")
    return metrics


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
