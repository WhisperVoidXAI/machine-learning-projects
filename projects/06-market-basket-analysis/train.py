"""Discover which grocery products are bought together (Apriori + association rules).

Dataset: 9,835 grocery-store transactions over 169 products.

Outputs (``results/``):
  * frequent_itemsets.csv / association_rules.csv — every itemset and rule with support,
    confidence and lift (lift > 1 means the products are bought together more than by chance);
  * top_products.png, rules_scatter.png, top_rules.png — charts for the report;
  * a few example product recommendations printed at the end.

    python train.py
    python train.py --min-support 0.01 --min-confidence 0.4
    python recommend.py "whole milk" "butter"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from basket import load_transactions, mine_rules, one_hot, recommend

from shared.plotting import plt, save

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "groceries.csv")
    parser.add_argument("--min-support", type=float, default=0.005)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--min-lift", type=float, default=1.2)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    transactions = load_transactions(args.data)
    basket = one_hot(transactions)
    sizes = basket.sum(axis=1)
    print(f"{len(basket)} transactions | {basket.shape[1]} products | {sizes.mean():.1f} items per basket")

    itemsets, rules = mine_rules(basket, args.min_support, args.min_confidence, args.min_lift)
    print(f"{len(itemsets)} frequent itemsets (support ≥ {args.min_support}) → {len(rules)} rules "
          f"(confidence ≥ {args.min_confidence}, lift ≥ {args.min_lift})")  # fmt: skip

    def as_text(df):
        df = df.copy()
        for col in ("itemsets", "antecedents", "consequents"):
            if col in df:
                df[col] = df[col].map(lambda s: " + ".join(sorted(s)))
        return df

    as_text(itemsets).to_csv(out / "frequent_itemsets.csv", index=False)
    cols = ["rule", "antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    as_text(rules[cols]).round(4).to_csv(out / "association_rules.csv", index=False)
    print("\nTop rules by lift:\n" + rules[["rule", "support", "confidence", "lift"]].head(10).round(3)
          .to_string(index=False))  # fmt: skip

    fig, ax = plt.subplots(figsize=(9, 6))
    (basket.mean().sort_values().tail(20) * 100).plot.barh(ax=ax, color="tab:green")
    ax.set(title="Top 20 products", xlabel="% of baskets containing the product")
    save(fig, out / "top_products.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=30, alpha=0.8)
    fig.colorbar(sc, ax=ax, label="lift")
    ax.set(title="Association rules", xlabel="support", ylabel="confidence")
    save(fig, out / "rules_scatter.png")

    top = rules.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["rule"], top["lift"], color="tab:purple")
    for i, (lift, conf) in enumerate(zip(top["lift"], top["confidence"], strict=True)):
        ax.text(lift, i, f"  conf {conf:.0%}", va="center", fontsize=8)
    ax.set(title="Top 15 rules by lift", xlabel="lift")
    save(fig, out / "top_rules.png")

    examples = {}
    for basket_items in (["whole milk", "butter"], ["root vegetables", "tropical fruit"], ["yogurt", "curd"]):
        rec = recommend(rules, set(basket_items))
        examples[" + ".join(basket_items)] = rec["product"].tolist()
        print(f"\nbasket {basket_items} → suggest {rec['product'].tolist()}")

    summary = {"transactions": len(basket), "products": basket.shape[1], "frequent_itemsets": len(itemsets),
               "rules": len(rules), "best_rule": rules.loc[0, "rule"] if len(rules) else None,
               "best_rule_lift": round(float(rules.loc[0, "lift"]), 3) if len(rules) else None,
               "example_recommendations": examples}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
