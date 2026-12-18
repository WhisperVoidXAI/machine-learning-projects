# 07 · Real Estate Price Intelligence (Amman)

<div dir="rtl">

**منصة ذكية لتقييم العقارات في عمّان** تتنبأ بسعر العقار مع **مجال ثقة حقيقي 80%**، وتحلل الاستثمار بمحاكاة
مونت كارلو، وتوفر مستشاراً عقارياً بالذكاء الاصطناعي (اختياري). تتكون من نموذج XGBoost وواجهة برمجية REST
(FastAPI) ولوحة تفاعلية (Streamlit).
في النسخة الأصلية كان "مجال الثقة" في الواجهة البرمجية مجرد ±10% ثابتة. أصبح الآن محسوباً بنماذج الانحدار الكمي
ومعايراً إحصائياً.

</div>

## Components

| File | Purpose |
|---|---|
| `generate_data.py` | synthetic dataset (5,000 properties, 5 neighbourhoods, transparent price formula + noise) |
| `valuation.py` | XGBoost quantile models (10/50/90%) + conformal calibration, risk label, investment Monte Carlo |
| `train.py` | trains and evaluates the models, writes `models/` and `results/` |
| `api.py` | FastAPI service: `POST /predict`, `POST /investment`, `GET /health` (validated inputs) |
| `app.py` | Streamlit dashboard: valuation, investment analysis, AI advisor (OpenAI, optional) |

## Results (test set, 1,000 properties)

| Metric | Value |
|---|---|
| MAE | 17,531 JOD (noise floor of the data ≈ 16,000) |
| R² | 0.981 |
| 80% interval coverage — raw quantile models | 70.6% |
| 80% interval coverage — **after conformal calibration** | **79.6%** |

Quantile models alone under-cover; **conformalized quantile regression** (Romano et al., 2019) widens each
interval by an amount learned on a held-out calibration split so the promised 80% actually holds.

![](results/valuation_performance.png)

## Run

```bash
python train.py                  # trains the models (~30 s)
uvicorn api:app --reload         # API docs at http://127.0.0.1:8000/docs
streamlit run app.py             # dashboard
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"area": 180, "bedrooms": 3,
  "bathrooms": 2, "location": "Khalda", "property_type": "apartment", "year_built": 2015,
  "distance_to_center": 6.5, "has_parking": true, "has_elevator": true}'
# {"predicted_price": 210500.0, "currency": "JOD", "interval_80": {"lower": 172700.0, "upper": 243300.0}, "interval_width_pct": 33.5, "risk": "Moderate"}
```

The AI advisor needs `OPENAI_API_KEY` (environment variable, `.env`, or the sidebar). The original code had a
placeholder key hard-coded in the source; keys are now never stored in code.
