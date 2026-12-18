# 04 · NYC Building ENERGY STAR Score Prediction

<div dir="rtl">

**التنبؤ بدرجة كفاءة الطاقة (ENERGY STAR من 1 إلى 100)** لمباني مدينة نيويورك من بيانات استهلاك الطاقة والمياه
(16 ألف مبنى، 262 عمود). يقارن المشروع عدة نماذج انحدار ويفسّر النموذج الأفضل.
صُحّحت أخطاء جوهرية في النسخة الأصلية، أهمها تعبئة القيم المفقودة في عمود الهدف نفسه بالمتوسط واستخدام أعمدة
مشتقة من الدرجة كمدخلات (تسرّب بيانات).

</div>

## What changed and why

| Original | Now |
|---|---|
| Missing target values (22% of rows) **filled with the mean** and used for training | rows without a score are dropped |
| Columns derived from the score used as features (national-median comparisons, certification) | excluded via `LEAKY_COLUMNS` / `LEAKY_PREFIXES` |
| Imputation and outlier clipping fitted on the full dataset | all preprocessing inside a scikit-learn `Pipeline` fitted on training data only |
| One Gradient Boosting model, no baseline | baseline vs Ridge vs Random Forest vs Hist Gradient Boosting |
| 51 MB CSV, hard-coded `data/` path (file was in `train_data/`) | 4.3 MB `.csv.gz`, read directly by pandas |

## Results (test set, 3,206 buildings)

| Model | MAE (score points) | R² |
|---|---|---|
| Baseline (median) | 25.6 | −0.04 |
| Ridge regression (log features) | 13.0 | 0.71 |
| Random Forest | 5.2 | 0.91 |
| **Hist Gradient Boosting** | **4.3** | **0.92** |

Most important features (permutation importance): **Source EUI**, property use type, multifamily density,
Site EUI. A LIME explanation of the largest error is in `results/lime_largest_error.png`.

| Predictions | Feature importance |
|---|---|
| ![](results/predictions.png) | ![](results/feature_importance.png) |

## Run

```bash
python train.py            # ~1 minute
python train.py --quick
```
