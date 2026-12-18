# 05 · Arabic Tweet Topic Classification

<div dir="rtl">

**تصنيف التغريدات العربية حسب الموضوع** إلى 7 فئات: أعمال، اقتصاد، أخبار، سياسة، اجتماعي، رياضة، تقنية.
يحلل المشروع أيضاً اهتمامات أي مستخدم من ملف تغريداته، ويعرض نسبة كل موضوع رقمياً وبيانياً.
صُحّح خطأ تسرّب البيانات في النسخة الأصلية: كانت الموازنة بين الفئات (Oversampling) تتم قبل تقسيم البيانات، فظهرت
نسخ من تغريدات التدريب في بيانات الاختبار وتضخمت النتائج. كما حُذفت التغريدات المكررة (حوالي 10 آلاف إعادة تغريد).

</div>

## Honest evaluation

The original reported 79.6% accuracy, but it over-sampled **before** splitting and kept ~10k duplicate retweets,
so copies of training tweets were in the test set. Now duplicates are removed, the split is done first, and
imbalance is handled with class weights computed on the training split only.

| Model (same test split, 2,970 tweets) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| **TF-IDF (word 1–2 + char 2–5 grams) + logistic regression** | **0.791** | **0.718** | **0.790** |
| BiLSTM (PyTorch) | 0.684 | 0.614 | 0.701 |

The linear model wins on this small, noisy dataset (character n-grams cope with Arabic morphology and dialect
spelling), so it is the default for prediction; the BiLSTM remains available with `--model lstm`.

![](results/confusion_matrix.png)

## User profiling

```bash
python classify_user.py data/examples/user_tweets_large.csv
```
writes `user_tweets_large_classified.csv` (topic + confidence per tweet) and a pie chart of the user's interests.
The model was trained on Saudi-dialect tweets; formal news-style Arabic gets lower confidence.

## Run

```bash
python train.py          # trains and compares both models
python train.py --quick
```
