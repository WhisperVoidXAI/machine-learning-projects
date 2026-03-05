import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# ==============================
# 1️⃣ LOAD DATA
# ==============================
df = pd.read_csv(r"D:\Desktop\ME_BIG\raw_data.csv")  # 🔥 ضع اسم ملفك هنا

# ==============================
# 2️⃣ DEFINE TARGET
# ==============================
TARGET = "price"  # 🔥 غيّرها إذا كان اسم عمود السعر مختلف

X = df.drop(columns=[TARGET])
y = df[TARGET]

# ==============================
# 3️⃣ SPLIT DATA
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 4️⃣ FEATURE ENGINEERING
# ==============================
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

# ==============================
# 5️⃣ BUILD QUANTILE MODELS
# ==============================

def build_model(alpha):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        ))
    ])

model_lower = build_model(0.1)
model_median = build_model(0.5)
model_upper = build_model(0.9)

# ==============================
# 6️⃣ TRAIN
# ==============================
print("Training Lower Quantile (10%)...")
model_lower.fit(X_train, y_train)

print("Training Median Quantile (50%)...")
model_median.fit(X_train, y_train)

print("Training Upper Quantile (90%)...")
model_upper.fit(X_train, y_train)

# ==============================
# 7️⃣ SAVE MODELS
# ==============================
joblib.dump(model_lower, "model_lower.pkl")
joblib.dump(model_median, "model_median.pkl")
joblib.dump(model_upper, "model_upper.pkl")

print("✅ All models saved successfully!")