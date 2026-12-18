"""Train the property valuation models and evaluate them on a held-out test set.

* a point-estimate XGBoost regressor (MAE, R²);
* three quantile regressors (10th, 50th and 90th percentile) whose spread gives an 80%
  prediction interval, calibrated with conformalized quantile regression on a held-out
  calibration split so the promised coverage actually holds; the empirical coverage on the
  test set is reported. (The original API faked the interval as ±10% of the prediction.)

    python train.py
    python train.py --quick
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
from generate_data import generate
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from valuation import FEATURES, MODEL_FILE, QUANTILES, Valuator, build_model, conformal_offset

from shared.plotting import plt, save

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "properties.csv"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fewer trees")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--model-file", type=Path, default=MODEL_FILE)
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE) if DATA_FILE.exists() else generate()
    X, y = df[FEATURES], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    n_trees = 150 if args.quick else 600

    point = build_model(None, n_trees).fit(X_train, y_train)
    pred = point.predict(X_test)
    models = {"point": point}
    for name, q in QUANTILES.items():
        models[name] = build_model(q, n_trees).fit(X_fit, y_fit)
        print(f"trained {name} quantile model (q={q})")

    raw = Valuator(models).predict(X_test)
    raw_coverage = float(np.mean([v.lower <= t <= v.upper for v, t in zip(raw, y_test, strict=True)]))
    models["conformal_offset"] = conformal_offset(models["lower"].predict(X_cal), models["upper"].predict(X_cal),
                                                  y_cal.to_numpy(), coverage=0.8)  # fmt: skip
    print(f"raw interval coverage {raw_coverage:.1%} → conformal widening ±{models['conformal_offset']:,.0f} JOD")
    valuations = Valuator(models).predict(X_test)
    lower = np.array([v.lower for v in valuations])
    upper = np.array([v.upper for v in valuations])
    coverage = float(((y_test.to_numpy() >= lower) & (y_test.to_numpy() <= upper)).mean())
    metrics = {
        "properties": len(df),
        "test_MAE_JOD": round(float(mean_absolute_error(y_test, pred)), 0),
        "test_R2": round(float(r2_score(y_test, pred)), 4),
        "interval_nominal_coverage": 0.8,
        "interval_test_coverage_raw": round(raw_coverage, 3),
        "interval_test_coverage": round(coverage, 3),
        "conformal_offset_JOD": round(models["conformal_offset"], 0),
        "median_interval_width_pct": round(float(np.median([v.interval_width_pct for v in valuations])), 1),
    }
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, args.model_file, compress=3)

    order = np.argsort(y_test.to_numpy())[:: max(1, len(y_test) // 120)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].scatter(y_test, pred, s=8, alpha=0.5)
    lims = [y_test.min(), y_test.max()]
    axes[0].plot(lims, lims, "k--")
    axes[0].set(title=f"Predicted vs actual (R² {metrics['test_R2']:.3f})", xlabel="actual price (JOD)",
                ylabel="predicted price (JOD)")  # fmt: skip
    xs = np.arange(len(order))
    axes[1].fill_between(xs, lower[order], upper[order], alpha=0.3, label="80% prediction interval")
    axes[1].plot(xs, y_test.to_numpy()[order], "k.", ms=4, label="actual price")
    axes[1].set(title=f"Prediction intervals — coverage {coverage:.0%}", xlabel="test properties (sorted by price)",
                ylabel="JOD")  # fmt: skip
    axes[1].legend()
    save(fig, out / "valuation_performance.png")
    print(f"saved models to {args.model_file}")
    return metrics


if __name__ == "__main__":
    main()
