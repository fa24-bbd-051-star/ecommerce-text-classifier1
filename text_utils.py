"""Shared text-cleaning function.

The SAME function is used in training (train.py) and in the web app (app.py),
so the text the model sees at prediction time is processed exactly like the
text it was trained on.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = set(ENGLISH_STOP_WORDS)

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<.*?>")
_NON_LETTERS = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase -> remove URLs/HTML -> remove punctuation & digits ->
    remove stopwords and 1-letter tokens."""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = _NON_LETTERS.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)
