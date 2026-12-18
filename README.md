# Machine Learning Projects

[![CI](https://github.com/WhisperVoidXAI/machine-learning-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/WhisperVoidXAI/machine-learning-projects/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Seven end-to-end machine learning projects: medical classification, reinforcement learning, Arabic NLP,
regression with model explanation, association-rule mining, and a deployed valuation model with an API and
a dashboard. Each project is a runnable, tested pipeline with reproducible results — not a notebook dump.

<div dir="rtl">

**بالعربية:** سبعة مشاريع تعلم آلي متكاملة: تصنيف طبي، تعلم معزز، معالجة اللغة العربية، انحدار مع تفسير النموذج،
تحليل سلة المشتريات، ومنصة تقييم عقاري مع واجهة برمجية ولوحة تفاعلية. كل مشروع يعمل بأمر واحد، ويحفظ نتائجه
ورسومه، ويُختبر آلياً. صُحّحت في هذه النسخة أخطاء منهجية كانت تضخّم النتائج، مثل تسرّب البيانات وتعبئة عمود الهدف.

</div>

## Projects

| # | Project | Techniques | Key result |
|---|---|---|---|
| 01 | [Breast tumour classification](projects/01-breast-cancer-classification) | SVM, logistic regression, random forest, Naive Bayes · stratified CV | **97.9%** accuracy, ROC-AUC **0.995** |
| 02 | [Deep Q-Network — CartPole](projects/02-dqn-cartpole) | Double DQN, experience replay, target network (PyTorch) | solved; **500/500** return |
| 03 | [Arabic sentiment analysis](projects/03-arabic-sentiment-analysis) | Arabic normalisation & stemming, weighted lexicon, BiLSTM | 87.6% agreement on 3.9k tweets |
| 04 | [NYC building ENERGY STAR score](projects/04-building-energy-star-prediction) | gradient boosting, random forest, permutation importance, LIME | MAE **4.3** points (baseline 25.6), R² 0.92 |
| 05 | [Arabic tweet topic classification](projects/05-arabic-tweet-topic-classification) | TF-IDF word+char n-grams, logistic regression vs BiLSTM | **79.1%** accuracy on 7 topics (leak-free) |
| 06 | [Market basket analysis](projects/06-market-basket-analysis) | Apriori, association rules, recommendations | 485 rules, top lift 4.7 |
| 07 | [Real estate price intelligence](projects/07-real-estate-price-intelligence) | XGBoost quantile regression, conformal prediction, FastAPI, Streamlit | R² 0.98, calibrated 80% intervals |

## Quick start

```bash
git clone https://github.com/WhisperVoidXAI/machine-learning-projects.git
cd machine-learning-projects
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd projects/01-breast-cancer-classification
python train.py
```

Every project has a `train.py` (most accept `--quick`) that writes figures and metrics to its `results/` folder,
plus a prediction entry point (`predict.py`, `evaluate.py`, `classify_user.py`, `recommend.py`, or the API/app).

## Repository layout

```
machine-learning-projects/
├── projects/
│   └── NN-name/
│       ├── README.md          # problem, method, results (English + Arabic)
│       ├── train.py           # full pipeline → results/
│       ├── predict.py …       # inference / demo entry point
│       ├── data/              # datasets (small, versioned)
│       ├── results/           # metrics (JSON/CSV) and figures
│       └── docs/              # original project descriptions and presentations (AR / EN)
├── shared/                    # Arabic text processing, PyTorch text models, plotting helpers
├── tests/                     # end-to-end tests for all seven projects
└── .github/workflows/ci.yml   # ruff + pytest on Python 3.11 / 3.12
```

## Methodology fixes in this version

* **Data leakage removed** — project 05 over-sampled before the train/test split (inflating accuracy); project 04
  used columns derived from the target; duplicates are now dropped before splitting.
* **Target integrity** — project 04 had filled 22% missing *target* values with the mean and trained on them.
* **Honest baselines and comparisons** — every model is compared with alternatives on the same split.
* **Calibrated uncertainty** — project 07's "confidence interval" was a fixed ±10%; it is now a conformal
  prediction interval with verified coverage.
* **Reproducible code** — no Colab-only paths, no hard-coded `D:\` paths or API keys, fixed random seeds,
  preprocessing inside pipelines, one command per project.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q            # trains every project in quick mode (~1 minute)
```

## License

[MIT](LICENSE) © WhisperVoidXAI
