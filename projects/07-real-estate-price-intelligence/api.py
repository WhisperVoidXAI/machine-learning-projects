"""REST API for property valuation and investment analysis.

uvicorn api:app --reload            # then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from valuation import LOCATIONS, PROPERTY_TYPES, Valuator, investment_projection

app = FastAPI(
    title="Real Estate Price Intelligence API",
    version="2.0.0",
    description="Property valuation with an 80% prediction interval, and investment projections.",
)


class Property(BaseModel):
    area: float = Field(..., gt=20, le=2000, description="m²")
    bedrooms: int = Field(..., ge=0, le=15)
    bathrooms: int = Field(..., ge=0, le=15)
    location: Literal[LOCATIONS]  # type: ignore[valid-type]
    property_type: Literal[PROPERTY_TYPES]  # type: ignore[valid-type]
    year_built: int = Field(..., ge=1900, le=2030)
    distance_to_center: float = Field(..., ge=0, le=100, description="km")
    has_parking: bool = False
    has_elevator: bool = False

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "area": 180,
                    "bedrooms": 3,
                    "bathrooms": 2,
                    "location": "Khalda",
                    "property_type": "apartment",
                    "year_built": 2015,
                    "distance_to_center": 6.5,
                    "has_parking": True,
                    "has_elevator": True,
                }
            ]
        }
    }


class Investment(BaseModel):
    purchase_price: float = Field(..., gt=0)
    years: int = Field(3, ge=1, le=30)
    annual_growth_pct: float = Field(5.0, ge=-20, le=30)


@lru_cache(maxsize=1)
def valuator() -> Valuator:
    return Valuator.load()


@app.get("/health")
def health() -> dict:
    try:
        valuator()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}


@app.post("/predict")
def predict(prop: Property) -> dict:
    try:
        model = valuator()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    features = prop.model_dump()
    features["has_parking"], features["has_elevator"] = int(prop.has_parking), int(prop.has_elevator)
    v = model.predict_one(**features)
    return {"predicted_price": v.price, "currency": "JOD",
            "interval_80": {"lower": v.lower, "upper": v.upper},
            "interval_width_pct": v.interval_width_pct, "risk": v.risk}  # fmt: skip


@app.post("/investment")
def investment(inv: Investment) -> dict:
    result = investment_projection(inv.purchase_price, inv.years, inv.annual_growth_pct / 100)
    result.pop("simulated_prices")
    return result
