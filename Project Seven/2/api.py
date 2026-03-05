# api.py
from fastapi import FastAPI
import joblib
import pandas as pd
import numpy as np

app = FastAPI(title="Real Estate Price & Investment API",
              description="Predict property price with confidence intervals and risk score",
              version="0.1.0")

# -----------------------------
# 1️⃣ تحميل الموديل الرئيسي
# -----------------------------
model = joblib.load(r"D:\Desktop\ME_BIG\xgb_model_pipeline.pkl")

# -----------------------------
# 2️⃣ دالة التنبؤ مع CI تقريبي ±10%
# -----------------------------
def predict_with_ci(input_df, ci_range=0.1):
    """
    input_df: pd.DataFrame بالخصائص نفسها للبيانات التي دربت عليها
    ci_range: النسبة المئوية للـ confidence interval (مثلاً 0.1 = ±10%)
    """
    median = float(model.predict(input_df)[0])  # التحويل إلى float بايثون
    lower = float(median * (1 - ci_range))
    upper = float(median * (1 + ci_range))
    risk_score = float((upper - lower) / median)
    return median, lower, upper, risk_score

# -----------------------------
# 3️⃣ نقطة النهاية /predict
# -----------------------------
@app.post("/predict")
def predict(data: dict):
    """
    توقع سعر عقار مع Interval و Risk Score
    البيانات المطلوبة (مطابقة CSV):
    - area, bedrooms, bathrooms, location, property_type
    - year_built, distance_to_center, has_parking, has_elevator
    """
    try:
        # تحويل البيانات إلى DataFrame
        input_df = pd.DataFrame([data])

        # التنبؤ
        median, lower, upper, risk_score = predict_with_ci(input_df)

        # إرجاع JSON آمن
        return {
            "predicted_price": median,
            "confidence_interval": {
                "lower": lower,
                "upper": upper
            },
            "risk_score": risk_score
        }

    except Exception as e:
        # في حال أي خطأ
        return {"error": str(e)}