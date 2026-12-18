"""Generate the synthetic Amman (Jordan) property dataset used by this project.

Prices follow a transparent formula (price per m² by neighbourhood × area, plus age, bedrooms,
distance, parking and elevator effects) with Gaussian noise, so the models' results can be
checked against a known ground truth.

    python generate_data.py              # writes data/properties.csv (5,000 rows)
    python generate_data.py --rows 20000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRICE_PER_M2 = {"Abdoun": 1800, "Dabouq": 1600, "Khalda": 1100, "Jubaiha": 900, "Tabarbour": 600}  # JOD
PROPERTY_TYPES = ["apartment", "villa"]


def generate(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    location = rng.choice(list(PRICE_PER_M2), rows)
    df = pd.DataFrame({
        "area": rng.integers(60, 400, rows),
        "bedrooms": rng.integers(1, 6, rows),
        "bathrooms": rng.integers(1, 5, rows),
        "location": location,
        "property_type": rng.choice(PROPERTY_TYPES, rows),
        "year_built": rng.integers(1990, 2024, rows),
        "distance_to_center": rng.uniform(1, 20, rows).round(2),
        "has_parking": rng.integers(0, 2, rows),
        "has_elevator": rng.integers(0, 2, rows),
    })  # fmt: skip
    base = df["location"].map(PRICE_PER_M2) * df["area"]
    df["price"] = (
        base
        + (df["year_built"] - 1990) * 500
        + df["bedrooms"] * 3000
        - df["distance_to_center"] * 2000
        + df["has_parking"] * 5000
        + df["has_elevator"] * 4000
        + rng.normal(0, 20000, rows)
    ).round(0)
    return df


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=HERE / "data" / "properties.csv")
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args.rows, args.seed).to_csv(args.output, index=False)
    print(f"wrote {args.rows} properties to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
