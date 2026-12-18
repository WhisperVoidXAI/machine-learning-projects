"""Predict the ENERGY STAR score (1–100) of New York City buildings from their energy data.

Data: NYC Local Law 84 energy & water disclosure, calendar year 2016 (16k buildings, 262 columns).

Pipeline
  * rows without a score are *dropped* (the original filled the missing target with the mean
    and trained on it), and columns that encode the score itself are excluded (see LEAKY_COLUMNS);
  * numeric features: median imputation (+ log scaling for the linear model);
    categorical features (borough, property type): one-hot encoding;
  * a naive baseline, Ridge regression, Random Forest and Histogram Gradient Boosting are
    compared on the same held-out test set (mean absolute error, R²);
  * the best model is explained with permutation importance and LIME (largest error).

    python train.py              # full run
    python train.py --quick      # 3,000 buildings, smaller models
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
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from shared.plotting import plt, save

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "nyc_energy_water_2016.csv.gz"
TARGET = "ENERGY STAR Score"
SEED = 42
CATEGORICAL = ["Borough", "Largest Property Use Type"]
# identifiers and administrative codes: no physical meaning for energy efficiency
ID_COLUMNS = ["Property Id", "Community Board", "Council District", "Census Tract"]
# columns computed *from* the score (or only available when a score exists) → target leakage
LEAKY_PREFIXES = ("National Median", "% Difference from National Median", "ENERGY STAR Certification",
                  "Source EUI - Adjusted to Current Year", "Source Energy Use - Adjusted to Current Year")  # fmt: skip
MAX_MISSING = 0.5


def load_data(limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, na_values=["Not Available"], low_memory=False)
    df = df.dropna(subset=[TARGET])
    if limit:
        df = df.sample(min(limit, len(df)), random_state=SEED)
    return df.reset_index(drop=True)


def select_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [
        c for c in df.select_dtypes("number").columns
        if c != TARGET and c not in ID_COLUMNS and not c.startswith(LEAKY_PREFIXES)
        and df[c].isna().mean() <= MAX_MISSING and df[c].nunique() > 1
    ]  # fmt: skip
    return numeric, [c for c in CATEGORICAL if c in df.columns]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_models(numeric: list[str], categorical: list[str], quick: bool) -> dict[str, Pipeline]:
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")), ("onehot", onehot)])

    def preprocessor(linear: bool) -> ColumnTransformer:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if linear:  # energy quantities span many orders of magnitude
            steps += [("log", FunctionTransformer(signed_log)), ("scale", StandardScaler())]
        return ColumnTransformer([("num", Pipeline(steps), numeric), ("cat", cat_pipe, categorical)])

    n_trees = 100 if quick else 400
    return {
        "Baseline (median)": Pipeline([("prep", preprocessor(False)), ("model", DummyRegressor(strategy="median"))]),
        "Ridge regression": Pipeline([("prep", preprocessor(True)), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("prep", preprocessor(False)), ("model", RandomForestRegressor(
            n_estimators=n_trees, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "Hist Gradient Boosting": Pipeline([("prep", preprocessor(False)), ("model", HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200 if quick else 800, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=SEED))]),
    }  # fmt: skip


def explain_with_lime(model: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series, out: Path):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("lime not installed: skipping the LIME explanation")
        return None
    numeric = [c for c in X_train.columns if c not in CATEGORICAL]
    errors = np.abs(model.predict(X_test) - y_test.to_numpy())
    worst = int(np.argmax(errors))
    background = X_train[numeric].fillna(X_train[numeric].median())

    def predict_numeric(rows: np.ndarray) -> np.ndarray:  # LIME perturbs numeric features only
        frame = pd.DataFrame(rows, columns=numeric)
        for col in CATEGORICAL:
            frame[col] = X_test.iloc[worst][col]
        return model.predict(frame[X_train.columns])

    explainer = LimeTabularExplainer(background.to_numpy(), feature_names=numeric, mode="regression",
                                     random_state=SEED)  # fmt: skip
    row = X_test.iloc[worst][numeric].fillna(background.median()).to_numpy(dtype=float)
    exp = explainer.explain_instance(row, predict_numeric, num_features=10)
    fig = exp.as_pyplot_figure()
    fig.set_size_inches(9, 5)
    plt.title(f"LIME — largest error: predicted {model.predict(X_test.iloc[[worst]])[0]:.0f}, "
              f"actual {y_test.iloc[worst]:.0f}")  # fmt: skip
    save(fig, out / "lime_largest_error.png")
    return worst


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(3000 if args.quick else None)
    numeric, categorical = select_features(df)
    X, y = df[numeric + categorical], df[TARGET]
    print(f"{len(df)} buildings with a score | {len(numeric)} numeric + {len(categorical)} categorical features")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

    rows, fitted = [], {}
    for name, model in build_models(numeric, categorical, args.quick).items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 1, 100)
        rows.append({"model": name, "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)})
        fitted[name] = model
        print(f"{name:<24} MAE {rows[-1]['MAE']:6.2f} | R² {rows[-1]['R2']:.3f}")
    board = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    board.to_csv(out / "model_comparison.csv", index=False)
    best_name = board.loc[0, "model"]
    best = fitted[best_name]

    pred = np.clip(best.predict(X_test), 1, 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(y, bins=50, color="tab:blue", edgecolor="white")
    axes[0].set(title="ENERGY STAR score distribution", xlabel="score", ylabel="buildings")
    axes[1].scatter(y_test, pred, s=6, alpha=0.4)
    axes[1].plot([0, 100], [0, 100], "k--")
    axes[1].set(title=f"{best_name}: predicted vs actual (test)", xlabel="actual", ylabel="predicted")
    save(fig, out / "predictions.png")

    sample = X_test.sample(min(1500, len(X_test)), random_state=SEED)
    imp = permutation_importance(best, sample, y_test.loc[sample.index], n_repeats=3 if args.quick else 5,
                                 random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=-1)  # fmt: skip
    importance = pd.Series(imp.importances_mean, index=sample.columns).sort_values(ascending=False)
    importance.to_csv(out / "feature_importance.csv", header=["mae_increase"])
    fig, ax = plt.subplots(figsize=(9, 5))
    importance.head(12)[::-1].plot.barh(ax=ax, color="tab:orange")
    ax.set(title="Permutation importance (increase in MAE when shuffled)", xlabel="MAE increase")
    save(fig, out / "feature_importance.png")

    explain_with_lime(best, X_train, X_test, y_test, out)
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred.round(1)}).to_csv(out / "test_predictions.csv",
                                                                                   index=False)  # fmt: skip
    joblib.dump({"model": best, "features": numeric + categorical}, out / "model.joblib", compress=3)

    metrics = {"buildings": len(df), "features": len(numeric) + len(categorical), "best_model": best_name,
               "test_MAE": float(board.loc[0, "MAE"]), "test_R2": float(board.loc[0, "R2"]),
               "baseline_MAE": float(board.set_index("model").loc["Baseline (median)", "MAE"]),
               "top_features": importance.head(5).round(3).to_dict()}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
