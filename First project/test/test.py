import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- 1. تحميل الموديل ----------
model_path = r"D:\Desktop\projectAI-main\First project\Breast tumor classification\breast_cancer_model_v1.pkl"
model = joblib.load(model_path)

# ---------- 2. تحميل البيانات ----------
# يمكنك استخدام مجموعة الاختبار نفسها أو أي بيانات جديدة بنفس الشكل
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
label_names = data.target_names

# ---------- 3. تقسيم البيانات ----------
# هنا نقوم باستخدام مجموعة الاختبار نفسها كما في التدريب السابق
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ---------- 4. التنبؤ ----------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# ---------- 5. حساب المقاييس ----------
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=label_names))

# ---------- 6. رسم Confusion Matrix ----------
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
plt.title(f"Confusion Matrix\nAccuracy: {accuracy:.3f}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# ---------- 7. رسم ROC Curve ----------
plt.figure(figsize=(6,5))
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title(f"ROC Curve\nAUC: {roc_auc:.3f}")
plt.show()