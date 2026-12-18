import torch

from shared import arabic
from shared.text_models import LSTMClassifier, Vocabulary, predict_proba, train_classifier


def test_clean_removes_noise_and_normalises():
    text = "RT @user: رااااائع جداً!!! https://t.co/x #الهلال_الاتحاد ١٢٣ 😀"
    assert arabic.clean(text) == "رايع جدا الهلال الاتحاد"  # ئ is normalised to ي


def test_normalize_unifies_letter_forms():
    assert arabic.normalize("إأآ ى ة") == "ااا ي ه"


def test_tokenize_removes_stopwords_and_stems():
    tokens = arabic.tokenize("هذا المطعم ممتاز")
    assert "هذا" not in tokens and tokens  # stopword removed
    assert arabic.tokenize("ممتازة") == arabic.tokenize("ممتاز")  # same stem


def test_vocabulary_encoding_pads_and_handles_unknown_words():
    vocab = Vocabulary.build(["a b c", "a b", "a"], min_freq=1)
    ids = vocab.encode(["a z", ""], max_len=4)
    assert ids.shape == (2, 4)
    assert ids[0, 0] == vocab.stoi["a"] and ids[0, 1] == 1 and ids[0, 2] == 0
    assert ids[1].sum() == 0


def test_lstm_learns_a_trivial_task():
    torch.manual_seed(0)
    texts = ["good great"] * 40 + ["bad awful"] * 40
    y = torch.tensor([1] * 40 + [0] * 40)
    vocab = Vocabulary.build(texts, min_freq=1)
    x = vocab.encode(texts, 4)
    model = LSTMClassifier(len(vocab), 2, embed_dim=8, hidden=8, dropout=0.0)
    train_classifier(model, x, y, x, y, epochs=15, batch_size=16, lr=0.02, verbose=False)
    assert (predict_proba(model, x).argmax(1) == y.numpy()).mean() == 1.0
