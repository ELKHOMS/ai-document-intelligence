"""Document type classifier: character n-gram TF-IDF + logistic regression.

Character n-grams survive OCR damage (missing spaces, a wrong letter) far better than whole words. The model trains
in about a second on a SYNTHETIC training set generated with a different seed from the shipped samples, with half of
the copies 'OCR-damaged' on purpose, so it is never scored on documents it has seen.
"""

from __future__ import annotations

import random
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from docintel import generate

TYPES = list(generate.MAKERS)
UNKNOWN = "other"


def ocr_noise(text: str, rng: random.Random, p: float = 0.06) -> str:
    out = []
    for ch in text:
        r = rng.random()
        if ch == " " and r < 3 * p:
            continue  # dropped space, the most common OCR slip
        if ch == "|" and r < 0.5:
            out.append("/")
            continue
        if ch.isalpha() and r < p / 3:
            out.append(rng.choice("ilo1rn"))
            continue
        out.append(ch)
    return "".join(out)


def training_texts(n_per_type: int = 40, seed: int = 99) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    X, y = [], []
    for doc in generate.make_corpus(n_per_type, seed):
        t = "\n".join(doc.lines)
        X += [t, ocr_noise(t, rng)]
        y += [doc.doc_type, doc.doc_type]
    return X, y


@lru_cache(maxsize=1)
def model():
    X, y = training_texts()
    clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, lowercase=True),
                        LogisticRegression(max_iter=2000))
    clf.fit(X, y)
    return clf


def classify(text: str, min_confidence: float = 0.45) -> tuple[str, float, dict]:
    if not text.strip():
        return UNKNOWN, 0.0, {}
    clf = model()
    p = clf.predict_proba([text])[0]
    probs = dict(zip(clf.classes_, np.round(p, 3).tolist(), strict=True))
    best = int(np.argmax(p))
    label = clf.classes_[best] if p[best] >= min_confidence else UNKNOWN
    return label, float(p[best]), probs
