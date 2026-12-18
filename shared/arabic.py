"""Arabic text preprocessing: cleaning, normalisation, stopword removal and stemming.

The same functions are used for training *and* prediction, so text is always processed identically
(the original notebooks used different stopword settings at prediction time).
"""

from __future__ import annotations

import re
import string
from functools import lru_cache
from pathlib import Path

from snowballstemmer import stemmer

_STOPWORDS_FILE = Path(__file__).with_name("arabic_stopwords.txt")

ARABIC_PUNCTUATION = "`÷×؛<>_()*&^%][ـ،/:\"؟.,'{}~¦+|!”…“–«»‘’"
_PUNCT_TABLE = str.maketrans("", "", ARABIC_PUNCTUATION + string.punctuation)

_URL = re.compile(r"(?:https?://|www\.)\S+")
_MENTION = re.compile(r"@\S+")
_RETWEET = re.compile(r"^RT\s+|\bRT\b")
_DIGITS = re.compile(r"[0-9٠-٩]+")
_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")  # tashkeel / harakat
_TATWEEL = re.compile(r"\u0640")
_CONTROL = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")  # bidi / zero-width marks
_REPEATS = re.compile(r"(.)\1{2,}")  # "رااااائع" → "رائع"
_NON_ARABIC_LETTERS = re.compile(r"[^\u0600-\u06FF\s]")
_SPACES = re.compile(r"\s+")


@lru_cache(maxsize=1)
def stopwords() -> frozenset[str]:
    lines = _STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
    return frozenset(normalize(w) for w in lines if w and not w.startswith("#"))


@lru_cache(maxsize=1)
def _stemmer():
    return stemmer("arabic")


def normalize(text: str) -> str:
    """Unify letter variants so different spellings of the same word match."""
    text = _DIACRITICS.sub("", text)
    text = _TATWEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه")
    return text


def clean(text: object, *, keep_non_arabic: bool = False) -> str:
    """Remove retweet markers, mentions, links, hashtags signs, digits, punctuation and emojis."""
    text = str(text) if text is not None else ""
    text = _CONTROL.sub("", text)
    text = _RETWEET.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _URL.sub(" ", text)
    text = text.replace("#", " ").replace("_", " ")
    text = _DIGITS.sub(" ", text)
    text = text.translate(_PUNCT_TABLE)
    if not keep_non_arabic:
        text = _NON_ARABIC_LETTERS.sub(" ", text)
    text = _REPEATS.sub(r"\1", text)
    text = normalize(text)
    return _SPACES.sub(" ", text).strip()


def stem(word: str) -> str:
    return _stemmer().stemWord(word)


def tokenize(text: object, *, use_stemming: bool = True, remove_stopwords: bool = True) -> list[str]:
    """clean → split → drop stopwords and 1-letter tokens → stem."""
    stops = stopwords() if remove_stopwords else frozenset()
    tokens = [t for t in clean(text).split() if len(t) > 1 and t not in stops]
    return [stem(t) for t in tokens] if use_stemming else tokens


def preprocess(text: object, **kwargs) -> str:
    return " ".join(tokenize(text, **kwargs))
