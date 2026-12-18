"""Suggest products for a shopping basket using the mined association rules.

python recommend.py "whole milk" "butter"
python recommend.py "yogurt" --top 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from basket import load_transactions, mine_rules, one_hot, recommend

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", nargs="+", help="products already in the basket")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "groceries.csv")
    args = parser.parse_args(argv)

    basket = one_hot(load_transactions(args.data))
    unknown = [i for i in args.items if i.lower() not in {c.lower() for c in basket.columns}]
    if unknown:
        print(f"warning: unknown products {unknown} (see the column names in results/frequent_itemsets.csv)")
    _, rules = mine_rules(basket, min_support=0.003, min_confidence=0.2, min_lift=1.1)
    result = recommend(rules, set(args.items), args.top)
    print(result.round(3).to_string(index=False) if len(result) else "no rule matches this basket")
    return result


if __name__ == "__main__":
    main()
