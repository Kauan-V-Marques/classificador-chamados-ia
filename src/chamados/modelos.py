"""Model zoo: TF-IDF (word + char n-grams) followed by a linear classifier.

* ``build_pipeline(name)`` - un-calibrated pipeline for cross-validation.
* ``compare_models(texts, y)`` - stratified k-fold CV of every candidate.
* ``fit_calibrated(name, texts, y)`` - final model wrapped in
  ``CalibratedClassifierCV`` (Platt / sigmoid scaling, internal CV) so that
  ``predict_proba`` returns calibrated probabilities for every model,
  including LinearSVC which has no native probabilities.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .preprocessamento import normalize

CANDIDATES = ("baseline", "complement_nb", "logreg", "linear_svc", "sgd")


def build_features() -> FeatureUnion:
    word = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", char)])


def _classifier(name: str, seed: int):
    if name == "baseline":
        return DummyClassifier(strategy="most_frequent")
    if name == "complement_nb":
        return ComplementNB(alpha=0.3)
    if name == "logreg":
        return LogisticRegression(alpha=0.125, max_iter=3000, class_weight="balanced")
    if name == "linear_svc":
        return LinearSVC(C=0.5, class_weight="balanced", random_state=seed)
    if name == "sgd":
        return SGDClassifier(loss="modified_huber", alpha=1e-4, class_weight="balanced", random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {CANDIDATES}")


def build_pipeline(name: str, seed: int = 42) -> Pipeline:
    return Pipeline([("tfidf", build_features()), ("clf", _classifier(name, seed))])


def compare_models(
    texts, y, models: tuple[str, ...] = CANDIDATES, folds: int = 5, seed: int = 42, n_jobs: int | None = None
) -> pd.DataFrame:
    """Stratified k-fold CV; returns mean/std of accuracy and macro-F1 per model."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name in models:
        t0 = time.perf_counter()
        res = cross_validate(
            build_pipeline(name, seed), list(texts), list(y), cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=n_jobs
        )
        rows.append(
            {
                "model": name,
                "accuracy_mean": res["test_accuracy"].mean(),
                "accuracy_std": res["test_accuracy"].std(),
                "f1_macro_mean": res["test_f1_macro"].mean(),
                "f1_macro_std": res["test_f1_macro"].std(),
                "seconds": time.perf_counter() - t0,
            }
        )
    return pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)


def fit_calibrated(name: str, texts, y, seed: int = 42, cv: int = 5) -> CalibratedClassifierCV:
    model = CalibratedClassifierCV(build_pipeline(name, seed), method="sigmoid", cv=cv)
    model.fit(list(texts), list(y))
    return model


def top_features(pipeline: Pipeline, k: int = 10) -> dict[str, list[str]]:
    """Most positive features per class of a fitted (un-calibrated) linear pipeline.

    Calibration folds each learn their own vocabulary, so interpretability is
    read from one pipeline fitted on the full training set instead.
    Returns ``{}`` for models without ``coef_`` (e.g. the dummy baseline).
    """
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return {}
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = clf.coef_
    if coef.shape[0] == 1:  # binary case
        coef = np.vstack([-coef[0], coef[0]])
    out = {}
    for i, c in enumerate(clf.classes_):
        idx = np.argsort(coef[i])[::-1][:k]
        out[str(c)] = [names[j].split("__", 1)[1] for j in idx]
    return out
