"""Predict benign / malignant for new samples with the model saved by ``train.py``.

python predict.py --csv samples.csv          # CSV with the 30 feature columns
python predict.py --demo                     # score a few rows of the dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent


def predict(df: pd.DataFrame, model_path: Path = HERE / "results" / "model.joblib") -> pd.DataFrame:
    bundle = joblib.load(model_path)
    missing = set(bundle["features"]) - set(df.columns)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)[:5]}{' …' if len(missing) > 5 else ''}")
    proba = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    return pd.DataFrame({"p_malignant": proba.round(4),
                         "prediction": [bundle["labels"][int(p >= 0.5)] for p in proba]}, index=df.index)  # fmt: skip


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path)
    group.add_argument("--demo", action="store_true")
    parser.add_argument("--model", type=Path, default=HERE / "results" / "model.joblib")
    args = parser.parse_args(argv)

    if args.demo:
        from sklearn.datasets import load_breast_cancer

        data = load_breast_cancer(as_frame=True)
        df = data.data.sample(6, random_state=1)
        result = predict(df, args.model)
        result["actual"] = [["malignant", "benign"][t] for t in data.target.loc[df.index]]
    else:
        result = predict(pd.read_csv(args.csv), args.model)
    print(result.to_string())
    return result


if __name__ == "__main__":
    main()
