"""End-to-end checks: every project trains in quick mode and its prediction entry point works."""

import json

import numpy as np
import pandas as pd


def test_01_breast_cancer(load_script, tmp_path):
    metrics = load_script("01", "train").main(["--quick", "--output-dir", str(tmp_path)])
    assert metrics["test_roc_auc"] > 0.95
    result = load_script("01", "predict").main(["--demo", "--model", str(tmp_path / "model.joblib")])
    assert set(result["prediction"]) <= {"benign", "malignant"}


def test_02_dqn_cartpole(load_script, tmp_path):
    summary = load_script("02", "train").main(["--episodes", "5", "--output-dir", str(tmp_path)])
    assert summary["episodes"] == 5
    returns = load_script("02", "evaluate").main(["--episodes", "1", "--model", str(tmp_path / "dqn_cartpole.pt")])
    assert len(returns) == 1


def test_02_double_dqn_update_reduces_loss(load_script):
    dqn = load_script("02", "dqn")
    agent = dqn.DQNAgent(4, 2, dqn.DQNConfig(learning_starts=0, batch_size=8))
    rng = np.random.default_rng(0)
    for _ in range(64):
        agent.buffer.push(rng.normal(size=4), int(rng.integers(2)), 1.0, rng.normal(size=4), 0.0)
    agent.steps = 100
    losses = [agent.learn() for _ in range(50)]
    assert losses[-1] < losses[0]


def test_03_sentiment(load_script, tmp_path):
    metrics = load_script("03", "train").main(["--quick", "--output-dir", str(tmp_path)])
    assert metrics["test_accuracy"] > 0.5
    lexicon_mod = load_script("03", "sentiment")
    from pathlib import Path

    data = Path(lexicon_mod.__file__).parent / "data"
    lexicon = lexicon_mod.SentimentLexicon.from_csv(data / "positive_words.csv", data / "negative_words.csv")
    from shared import arabic

    assert lexicon.score(arabic.tokenize("الخدمة ممتازة")) > 0
    assert lexicon.score(arabic.tokenize("تجربة سيئة")) < 0
    result = load_script("03", "predict").analyse(["المكان رائع"], tmp_path / "model")
    assert result.loc[0, "model"] in {"negative", "neutral", "positive"}


def test_04_energy_star(load_script, tmp_path):
    train = load_script("04", "train")
    metrics = train.main(["--quick", "--output-dir", str(tmp_path)])
    assert metrics["test_MAE"] < metrics["baseline_MAE"] / 2
    df = train.load_data(500)
    numeric, _ = train.select_features(df)
    assert train.TARGET not in numeric
    assert not any(c.startswith(train.LEAKY_PREFIXES) for c in numeric)


def test_05_topic_classification(load_script, tmp_path):
    metrics = load_script("05", "train").main(["--quick", "--output-dir", str(tmp_path)])
    assert metrics["models"]["TF-IDF + logistic regression"]["accuracy"] > 0.4
    classify = load_script("05", "classify_user")
    result = classify.classify(["الهلال فاز بالمباراة", ""], "tfidf", tmp_path)
    assert result.loc[0, "topic"] in metrics["classes"] and result.loc[1, "topic"] == ""
    assert classify.classify(["الهلال فاز"], "lstm", tmp_path).loc[0, "topic"] in metrics["classes"]


def test_06_market_basket(load_script, tmp_path):
    summary = load_script("06", "train").main(["--output-dir", str(tmp_path)])
    assert summary["rules"] > 50 and summary["best_rule_lift"] > 2
    rules = pd.read_csv(tmp_path / "association_rules.csv")
    assert (rules["lift"] >= 1.2).all() and (rules["confidence"] >= 0.3).all()
    basket = load_script("06", "basket")
    toy = basket.one_hot([["a", "b"], ["a", "b"], ["a", "b", "c"], ["c"], ["a"]])
    _, toy_rules = basket.mine_rules(toy, min_support=0.3, min_confidence=0.5, min_lift=1.0)
    assert "b" in basket.recommend(toy_rules, {"a"})["product"].tolist()


def test_07_real_estate(load_script, tmp_path, monkeypatch):
    model_file = tmp_path / "models.joblib"
    metrics = load_script("07", "train").main(
        ["--quick", "--output-dir", str(tmp_path), "--model-file", str(model_file)]
    )
    assert metrics["test_R2"] > 0.9
    assert 0.7 <= metrics["interval_test_coverage"] <= 0.9

    valuation = load_script("07", "valuation")
    valuator = valuation.Valuator.load(model_file)
    v = valuator.predict_one(
        area=150,
        bedrooms=3,
        bathrooms=2,
        location="Abdoun",
        property_type="apartment",
        year_built=2018,
        distance_to_center=3.0,
        has_parking=1,
        has_elevator=1,
    )
    assert v.lower <= v.price <= v.upper

    api = load_script("07", "api")
    monkeypatch.setattr(api, "valuator", lambda: valuator)
    from fastapi.testclient import TestClient

    client = TestClient(api.app)
    ok = client.post(
        "/predict",
        json={
            "area": 150,
            "bedrooms": 3,
            "bathrooms": 2,
            "location": "Abdoun",
            "property_type": "villa",
            "year_built": 2018,
            "distance_to_center": 3,
        },
    )
    assert ok.status_code == 200 and ok.json()["interval_80"]["lower"] <= ok.json()["predicted_price"]
    assert client.post("/predict", json={"area": 150, "location": "Paris"}).status_code == 422
    inv = client.post("/investment", json={"purchase_price": 100000, "years": 5, "annual_growth_pct": 5}).json()
    assert abs(inv["expected_price"] - 100000 * 1.05**5) < 100


def test_07_conformal_offset_reaches_target_coverage(load_script):
    valuation = load_script("07", "valuation")
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    offset = valuation.conformal_offset(np.full(2000, -0.5), np.full(2000, 0.5), y, coverage=0.8)
    assert abs(np.mean((y >= -0.5 - offset) & (y <= 0.5 + offset)) - 0.8) < 0.02
    json.dumps({"offset": offset})
