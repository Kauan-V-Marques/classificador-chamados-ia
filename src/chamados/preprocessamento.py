"""Text normalisation for Portuguese help-desk tickets.

Steps (``normalize``):

1. lower-case and Unicode NFKC;
2. mask e-mails, URLs and numbers (``<email>``, ``<url>``, ``<num>``);
3. strip accents (``não`` -> ``nao``) so that accented and unaccented
   spellings share features;
4. expand common chat abbreviations (``vc`` -> ``voce``, ``n`` -> ``nao``);
5. keep letters only and collapse whitespace.

Stopwords are *not* removed by default: words such as ``nao`` carry meaning
for this task, and TF-IDF already down-weights very frequent terms. A short
list is available in :data:`STOPWORDS` for experiments.
"""

from __future__ import annotations

import re
import unicodedata

ABBREVIATIONS = {
    "vc": "voce",
    "vcs": "voces",
    "pq": "porque",
    "tb": "tambem",
    "tbm": "tambem",
    "msg": "mensagem",
    "msgs": "mensagens",
    "n": "nao",
    "q": "que",
    "obg": "obrigado",
    "pfv": "por favor",
    "pc": "computador",
    "hj": "hoje",
    "td": "tudo",
    "att": "atenciosamente",
    "cel": "celular",
    "nf": "nota fiscal",
    "nfe": "nota fiscal",
    "net": "internet",
}

STOPWORDS = frozenset(
    [
        "a",
        "o",
        "as",
        "os",
        "de",
        "da",
        "do",
        "das",
        "dos",
        "e",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "um",
        "uma",
        "uns",
        "umas",
        "para",
        "por",
        "com",
        "que",
        "se",
        "ao",
        "aos",
    ]
)

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_NON_LETTER = re.compile(r"[^a-z<> ]+")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def normalize(text: str, remove_stopwords: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _EMAIL.sub(" <email> ", text)
    text = _URL.sub(" <url> ", text)
    text = _NUM.sub(" <num> ", text)
    text = strip_accents(text)
    text = _NON_LETTER.sub(" ", text)
    tokens = []
    for tok in text.split():
        tokens.extend(ABBREVIATIONS.get(tok, tok).split())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)


def normalize_many(texts) -> list[str]:
    """Vectorised helper used inside scikit-learn pipelines."""
    return [normalize(t) for t in texts]
