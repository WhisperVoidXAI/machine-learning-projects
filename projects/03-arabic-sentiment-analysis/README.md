# 03 · Arabic Sentiment Analysis

<div dir="rtl">

**تحليل المشاعر في التغريدات العربية** (إيجابي / سلبي / محايد) لأكثر من 23 ألف تغريدة عن الأماكن والخدمات.
يجمع المشروع بين طريقتين: **قاموس مشاعر موزون** يمنح كل تغريدة درجة، ثم **شبكة BiLSTM** تتعلم من هذه التصنيفات
وتستفيد من السياق، فتستطيع تقييم تغريدات لا تحتوي أي كلمة من القاموس.
يشمل المشروع تنظيف النص العربي وتوحيد أشكال الحروف وإزالة كلمات التوقف والتجذير، إضافة إلى سحابة كلمات عربية.

</div>

## Pipeline

1. **Pre-processing** (`shared/arabic.py`) — remove links, mentions, emojis, digits and punctuation; normalise
   letter variants (أ/إ/آ → ا, ى → ي, ة → ه), strip diacritics and elongation, remove stopwords, Snowball stemming.
2. **Lexicon scoring** (`sentiment.py`) — 2,345 weighted words (−3 … +3), processed *exactly like the tweets*.
   Fixed a bug in the original: lexicon words were never stemmed, so they rarely matched the stemmed tweets.
   Words sharing a stem are averaged instead of summed.
3. **BiLSTM** (`shared/text_models.py`, PyTorch) — embedding → bidirectional LSTM → mean+max pooling,
   class-weighted loss, early stopping. Duplicate tweets are removed *before* the train/test split.

## Results

19,529 unique tweets → 76.7% positive, 16.4% negative, 6.9% neutral (lexicon).

| BiLSTM vs lexicon labels (test, 3,906 tweets) | precision | recall | F1 |
|---|---|---|---|
| negative | 0.77 | 0.79 | 0.78 |
| neutral | 0.38 | 0.53 | 0.44 |
| positive | 0.97 | 0.93 | 0.95 |
| **accuracy** | | | **0.876** |

> The labels come from the lexicon (weak supervision), so these scores measure agreement with the lexicon,
> not human-verified accuracy.

| Polarity | Word cloud |
|---|---|
| ![](results/polarity_distribution.png) | ![](results/wordcloud.png) |

## Run

```bash
python train.py
python predict.py "الخدمة ممتازة والموظفين رائعين" "تجربة سيئة جدا"
python predict.py --csv my_tweets.csv
```
