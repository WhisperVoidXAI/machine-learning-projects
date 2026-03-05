import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
import joblib

# -----------------------------
# 1️⃣ تحميل البيانات
# -----------------------------
df = pd.read_csv(r"D:\Desktop\ME_BIG\raw_data.csv")

# فصل X و y
X = df.drop("price", axis=1)
y = df["price"]

# تصنيف الأعمدة
categorical_features = ["location", "property_type"]
numerical_features = [
    "area", "bedrooms", "bathrooms", 
    "year_built", "distance_to_center",
    "has_parking", "has_elevator"
]

# -----------------------------
# 2️⃣ Column Transformer
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(), categorical_features)
    ]
)

# -----------------------------
# 3️⃣ تقسيم البيانات
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4️⃣ إنشاء Pipeline + XGBoost
# -----------------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        verbosity=0
    ))
])

# تدريب النموذج
model.fit(X_train, y_train)
print("Base XGBoost model trained.")

# -----------------------------
# 5️⃣ تقييم الأداء
# -----------------------------
y_pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# -----------------------------
# 6️⃣ حساب Confidence Intervals بطريقة Bootstrap
# -----------------------------
def predict_with_ci(model, X, X_train, y_train, n_bootstrap=100, ci=0.95):
    """
    model: الـ Pipeline المدرب
    X: البيانات للتنبؤ عليها
    X_train, y_train: بيانات التدريب لإعادة الـ bootstrap
    n_bootstrap: عدد مرات إعادة أخذ العينات
    ci: مستوى الثقة (0.95 يعني 95%)
    """
    predictions = []

    for _ in range(n_bootstrap):
        X_sample, y_sample = resample(X_train, y_train)
        model.fit(X_sample, y_sample)
        preds = model.predict(X)
        predictions.append(preds)

    preds_array = np.array(predictions)
    lower = np.percentile(preds_array, (1 - ci)/2*100, axis=0)
    upper = np.percentile(preds_array, (1 + ci)/2*100, axis=0)
    mean_preds = np.mean(preds_array, axis=0)
    return mean_preds, lower, upper

# تجربة على أول 5 عينات
mean_preds, lower, upper = predict_with_ci(model, X_test.iloc[:5], X_train, y_train, n_bootstrap=100)
for i in range(5):
    print(f"Predicted: {mean_preds[i]:,.0f}, CI: [{lower[i]:,.0f}, {upper[i]:,.0f}]")

# -----------------------------
# 7️⃣ حفظ النموذج للرجوع إليه لاحقًا
# -----------------------------
joblib.dump(model, "xgb_model_pipeline.pkl")
print("Model saved to xgb_model_pipeline.pkl")
"""
PS D:\Desktop\ME_BIG> & D:/Applications/python/python.exe d:/Desktop/ME_BIG/train.py
Base XGBoost model trained.
MAE: 17495.687171183734
R2: 0.9835629038653895
Predicted: 260,544, CI: [247,592, 275,293]
Predicted: 242,382, CI: [229,149, 252,582]
Predicted: 565,054, CI: [552,143, 577,824]
Predicted: 474,386, CI: [461,649, 489,186]
Predicted: 304,979, CI: [290,418, 320,938]
Model saved to xgb_model_pipeline.pkl
PS D:\Desktop\ME_BIG> 
"""