# 06 · Market Basket Analysis

<div dir="rtl">

**تحليل سلة المشتريات** لاكتشاف المنتجات التي تُشترى معاً في متجر بقالة، باستخدام خوارزمية Apriori وقواعد الارتباط
(الدعم، الثقة، الرفع Lift). يتضمن المشروع أداة توصية تقترح منتجات بناءً على محتوى السلة، ويساعد أصحاب المتاجر
على ترتيب المنتجات وتصميم العروض.

</div>

## Results

9,835 transactions · 169 products · 4.4 items per basket → **1,001 frequent itemsets** (support ≥ 0.5%) →
**485 rules** (confidence ≥ 30%, lift ≥ 1.2).

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| pip fruit + root vegetables → other vegetables + whole milk | 0.5% | 35% | 4.72 |
| root vegetables + tropical fruit → other vegetables + whole milk | 0.7% | 33% | 4.45 |
| herbs → root vegetables | 0.7% | 43% | 3.96 |
| citrus fruit + pip fruit → tropical fruit | 0.6% | 40% | 3.85 |

*Lift 4.7 = these products are bought together 4.7× more often than if purchases were independent.*

| Top rules | Rules map |
|---|---|
| ![](results/top_rules.png) | ![](results/rules_scatter.png) |

## Run

```bash
python train.py                                  # mine itemsets and rules, write results/
python recommend.py "whole milk" "butter"        # → domestic eggs, whipped/sour cream, root vegetables …
```

Compared with the original notebook: rules are filtered by lift (not only confidence), CSV outputs store readable
item names instead of `frozenset(...)`, a recommendation function was added, and the unreadable
parallel-coordinates chart was replaced by a ranked rules chart and a support/confidence/lift map.
