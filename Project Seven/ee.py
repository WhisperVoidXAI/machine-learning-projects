import pandas as pd
import joblib

# -----------------------------
# 1️⃣ تحميل الموديل المدرب
# -----------------------------
model = joblib.load(r"D:\Desktop\ME_BIG\xgb_model_pipeline.pkl")

# -----------------------------
# 2️⃣ تحميل البيانات الجديدة (أو نفس البيانات)
# -----------------------------
X_new = pd.read_csv(r"D:\Desktop\ME_BIG\raw_data.csv").drop("price", axis=1)

# -----------------------------
# 3️⃣ التنبؤ باستخدام الموديل المدرب
# -----------------------------
mean_preds = model.predict(X_new)

# -----------------------------
# 4️⃣ دالة تحليل الاستثمار
# -----------------------------
def investment_analysis(mean_price, years=3, annual_growth=0.05):
    expected_selling_price = mean_price * ((1 + annual_growth) ** years)
    roi = (expected_selling_price - mean_price) / mean_price
    # هنا لا نستخدم CI لأنك لا تريد إعادة bootstrap
    risk_score = 0  # يمكن تركها صفر أو تقدير عام
    if roi > 0.1:
        recommendation = "Buy"
    elif roi > 0.05:
        recommendation = "Consider"
    else:
        recommendation = "Avoid"
    return {
        "Current_Price": mean_price,
        "Expected_Price": expected_selling_price,
        "ROI": roi,
        "Risk_Score": risk_score,
        "Recommendation": recommendation
    }

# -----------------------------
# 5️⃣ تحليل كل العقارات
# -----------------------------
results = []
for i in range(len(X_new)):
    analysis = investment_analysis(mean_preds[i])
    row = X_new.iloc[i].to_dict()
    row.update(analysis)
    results.append(row)

analysis_df = pd.DataFrame(results)

# حفظ النتائج أو عرضها
analysis_df.to_csv(r"D:\Desktop\ME_BIG\investment_analysis.csv", index=False)
print(analysis_df.head())