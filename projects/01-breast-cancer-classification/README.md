# 01 · Breast Tumour Classification

<div dir="rtl">

**تصنيف أورام الثدي (حميد / خبيث)** باستخدام بيانات Wisconsin التشخيصية (569 عينة، 30 خاصية خلوية).
يقارن المشروع أربعة نماذج بالتحقق المتقاطع، ويختار الأفضل، ويقيّمه مرة واحدة على بيانات اختبار منفصلة.

</div>

## Approach

* **Data** — scikit-learn's Breast Cancer Wisconsin (Diagnostic) dataset; labels are re-coded so `1 = malignant`
  (the clinically important positive class).
* **Models** — Gaussian Naive Bayes, Logistic Regression, SVM (RBF) and Random Forest, each in a
  `StandardScaler → model` pipeline (no information leaks from the test set into scaling).
* **Selection** — stratified 5-fold cross-validation on the training set, ranked by ROC-AUC.
* **Evaluation** — the chosen model is evaluated once on a stratified 25% hold-out set.

## Results

| Model (5-fold CV) | ROC-AUC | Accuracy | Recall (malignant) |
|---|---|---|---|
| **SVM (RBF kernel)** | **0.995** | **0.976** | **0.956** |
| Logistic Regression | 0.991 | 0.972 | 0.944 |
| Random Forest | 0.988 | 0.962 | 0.937 |
| Gaussian Naive Bayes *(original project)* | 0.986 | 0.941 | 0.906 |

Held-out test set (143 patients): **accuracy 97.9%, ROC-AUC 0.995, malignant recall 94.3%, precision 100%**.

| Confusion matrix | ROC curves |
|---|---|
| ![](results/confusion_matrix.png) | ![](results/roc_curves.png) |

## Run

```bash
python train.py                 # trains, evaluates and writes results/
python predict.py --demo        # score a few samples
python predict.py --csv new_patients.csv
```

`docs/` contains the original project description and presentation (Arabic and English).
