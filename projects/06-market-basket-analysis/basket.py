"""Market basket analysis: frequent itemsets (Apriori) and association rules (mlxtend)."""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def load_transactions(path: Path) -> list[list[str]]:
    """One transaction per line, items separated by commas (the Groceries dataset format)."""
    transactions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        items = sorted({item.strip() for item in line.split(",") if item.strip()})
        if items:
            transactions.append(items)
    return transactions


def one_hot(transactions: list[list[str]]) -> pd.DataFrame:
    encoder = TransactionEncoder()
    return pd.DataFrame(encoder.fit(transactions).transform(transactions), columns=encoder.columns_)


def mine_rules(basket: pd.DataFrame, min_support: float = 0.005, min_confidence: float = 0.3,
               min_lift: float = 1.2) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    itemsets["length"] = itemsets["itemsets"].map(len)
    kwargs = {"metric": "confidence", "min_threshold": min_confidence}
    if "num_itemsets" in inspect.signature(association_rules).parameters:  # mlxtend >= 0.23.2
        kwargs["num_itemsets"] = len(basket)
    rules = association_rules(itemsets, **kwargs)
    rules = rules[rules["lift"] >= min_lift].sort_values(["lift", "confidence"], ascending=False)
    rules = rules.reset_index(drop=True)
    rules.insert(0, "rule", [f"{fmt(a)} → {fmt(c)}" for a, c in zip(rules["antecedents"], rules["consequents"],
                                                                     strict=True)])  # fmt: skip
    return itemsets.sort_values("support", ascending=False).reset_index(drop=True), rules


def fmt(items) -> str:
    return " + ".join(sorted(items))


def recommend(rules: pd.DataFrame, basket: set[str], top_n: int = 5) -> pd.DataFrame:
    """Products to suggest for a basket: rules whose antecedent is fully in the basket, best lift first."""
    basket = {b.strip().lower() for b in basket}
    usable = rules[rules["antecedents"].map(lambda a: {x.lower() for x in a} <= basket)]
    rows = []
    for _, r in usable.iterrows():
        for item in r["consequents"]:
            if item.lower() not in basket:
                rows.append({"product": item, "because_of": fmt(r["antecedents"]), "confidence": r["confidence"],
                             "lift": r["lift"]})  # fmt: skip
    if not rows:
        return pd.DataFrame(columns=["product", "because_of", "confidence", "lift"])
    out = pd.DataFrame(rows).sort_values(["lift", "confidence"], ascending=False)
    return out.drop_duplicates("product").head(top_n).reset_index(drop=True)
