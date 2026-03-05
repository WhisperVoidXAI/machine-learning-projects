# -*- coding: utf-8 -*-
import numpy as np
import pickle
import matplotlib.pyplot as plt
import re, string
from snowballstemmer import stemmer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===========================
# 🔹 مسارات الموديل و Tokenizer
# ===========================
model_dir = r"D:\Desktop\projectAI-main\Project Five\trained_model"
model_path = f"{model_dir}/tweet_classifier_lstm.h5"
tokenizer_path = f"{model_dir}/tokenizer.pkl"

# ===========================
# 🔹 تحميل الموديل و Tokenizer
# ===========================
model = load_model(model_path)
with open(tokenizer_path, "rb") as f:
    tokenizer = pickle.load(f)

# ===========================
# 🔹 إعداد معالجة النصوص
# ===========================
ar_stemmer = stemmer("arabic")
arabic_punctuations = '''`÷× ؛<>_()*&^%][ـ،/:"؟.,'{}~¦+|!”…“–ـ'''
stop_words = set()  # يمكن إضافة كلمات التوقف إذا أردت

def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"RT\s?", "", text)
    text = re.sub(r"@[^\s]+", "", text)
    text = re.sub(r"(?:http[s]?://|www\.)\S+", "", text)
    text = re.sub(r'\d+', '', text)
    text = text.replace("#", " ").replace("_", " ")
    text = text.translate(str.maketrans('', '', arabic_punctuations + string.punctuation))
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    return text.strip()

def tokenize_and_stem(text: str) -> str:
    tokens = clean_text(text).split()
    return ' '.join([ar_stemmer.stemWord(w) for w in tokens if w not in stop_words])

# ===========================
# 🔹 بيانات اختبار بسيطة
# ===========================
test_texts = [
    "هذا تغريدة عن كرة القدم",
    "السياسة اليوم معقدة جدا",
    "أحب مشاهدة الأفلام الجديدة",
    "الطقس جميل في هذا اليوم"
]

# ===========================
# 🔹 معالجة النصوص وتحويلها إلى أرقام
# ===========================
max_len = 50
processed_texts = [tokenize_and_stem(t) for t in test_texts]
sequences = tokenizer.texts_to_sequences(processed_texts)
X_test = pad_sequences(sequences, maxlen=max_len)

# ===========================
# 🔹 التنبؤ بالتصنيفات
# ===========================
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# ===========================
# 🔹 عرض النتائج
# ===========================
for text, pred in zip(test_texts, y_pred):
    print(f"النص: {text} --> التصنيف المتوقع: {pred}")

# رسم Pie chart لتوزيع الفئات
counts = np.bincount(y_pred)
plt.figure(figsize=(6,6))
plt.pie(counts, labels=[str(i) for i in range(len(counts))], autopct='%1.1f%%')
plt.title("توزيع التصنيفات")
plt.show()