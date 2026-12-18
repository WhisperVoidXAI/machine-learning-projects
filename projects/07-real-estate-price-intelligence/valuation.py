"""Property valuation with prediction intervals (XGBoost quantile regression) and investment maths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "models" / "valuation_models.joblib"

LOCATIONS = ("Abdoun", "Dabouq", "Khalda", "Jubaiha", "Tabarbour")
PROPERTY_TYPES = ("apartment", "villa")
CATEGORICAL = ["location", "property_type"]
NUMERIC = ["area", "bedrooms", "bathrooms", "year_built", "distance_to_center", "has_parking", "has_elevator"]
FEATURES = NUMERIC + CATEGORICAL
QUANTILES = {"lower": 0.1, "median": 0.5, "upper": 0.9}  # an 80% prediction interval


def build_model(quantile: float | None = None, n_estimators: int = 600) -> Pipeline:
    params = dict(n_estimators=n_estimators, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, n_jobs=-1)  # fmt: skip
    if quantile is not None:
        params |= {"objective": "reg:quantileerror", "quantile_alpha": quantile}
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], remainder="passthrough")
    return Pipeline([("prep", pre), ("model", XGBRegressor(**params))])


@dataclass
class Valuation:
    price: float
    lower: float
    upper: float
    interval_width_pct: float
    risk: str

    def to_dict(self) -> dict:
        return asdict(self)


def risk_label(width_pct: float) -> str:
    """Wide prediction intervals mean the market value is uncertain → riskier purchase."""
    return "Low" if width_pct < 20 else "Moderate" if width_pct < 35 else "High"


def conformal_offset(lower: np.ndarray, upper: np.ndarray, y: np.ndarray, coverage: float = 0.8) -> float:
    """Conformalized quantile regression (Romano et al., 2019).

    On a calibration set not used for fitting, measure how far each true price falls outside the raw
    interval; widening every interval by the right quantile of that score guarantees the target coverage.
    """
    scores = np.maximum(lower - y, y - upper)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


class Valuator:
    def __init__(self, models: dict):
        self.models = models
        self.offset = float(models.get("conformal_offset", 0.0))

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> Valuator:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python train.py` first")
        return cls(joblib.load(path))

    def predict(self, properties: pd.DataFrame) -> list[Valuation]:
        X = properties[FEATURES]
        preds = {name: self.models[name].predict(X) for name in QUANTILES}
        preds["lower"], preds["upper"] = preds["lower"] - self.offset, preds["upper"] + self.offset
        # quantile models are trained independently; sort so lower ≤ median ≤ upper always holds
        stacked = np.sort(np.vstack([preds["lower"], preds["median"], preds["upper"]]), axis=0)
        results = []
        for lower, median, upper in stacked.T:
            width = float((upper - lower) / median * 100) if median > 0 else float("inf")
            results.append(Valuation(round(float(median), -2), round(float(lower), -2), round(float(upper), -2),
                                     round(width, 1), risk_label(width)))  # fmt: skip
        return results

    def predict_one(self, **features) -> Valuation:
        return self.predict(pd.DataFrame([features]))[0]


def investment_projection(purchase_price: float, years: int, annual_growth: float, growth_volatility: float = 0.03,
                          simulations: int = 2000, seed: int = 0) -> dict:  # fmt: skip
    """Expected value, ROI and a Monte Carlo range for a property held ``years`` years.

    Each simulation draws a yearly growth rate for every year (mean ``annual_growth``, standard deviation
    ``growth_volatility``), so the spread of outcomes widens with the holding period.
    """
    rng = np.random.default_rng(seed)
    yearly = rng.normal(annual_growth, growth_volatility, size=(simulations, years))
    final = purchase_price * np.prod(1 + yearly, axis=1)
    expected = purchase_price * (1 + annual_growth) ** years
    roi = expected / purchase_price - 1
    recommendation = "Strong buy" if roi > 0.25 else "Buy" if roi > 0.12 else "Hold / negotiate"
    return {
        "expected_price": round(float(expected), -2),
        "roi_pct": round(float(roi * 100), 2),
        "p10_price": round(float(np.percentile(final, 10)), -2),
        "p90_price": round(float(np.percentile(final, 90)), -2),
        "probability_of_loss_pct": round(float((final < purchase_price).mean() * 100), 1),
        "recommendation": recommendation,
        "simulated_prices": final,
    }
