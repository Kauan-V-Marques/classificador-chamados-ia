import json

import numpy as np
import pytest

from chamados.gerador import generate_dataset
from chamados.modelos import build_pipeline, compare_models, fit_calibrated, top_features


@pytest.fixture(scope="module")
def data():
    return generate_dataset(500, seed=11)


def test_unknown_model():
    with pytest.raises(ValueError):
        build_pipeline("gpt")


def test_compare_models_sorted_and_beats_baseline(data):
    comp = compare_models(data.texto, data.categoria, ("baseline", "complement_nb", "linear_svc"), folds=3)
    assert comp.f1_macro_mean.is_monotonic_decreasing
    assert comp.iloc[-1].model == "baseline"
    assert comp.iloc[0].f1_macro_mean > 0.7


def test_calibrated_probabilities(data):
    model = fit_calibrated("linear_svc", data.texto, data.categoria, cv=3)
    proba = model.predict_proba(["a impressora do financeiro não imprime", "esqueci minha senha do ERP"])
    assert np.allclose(proba.sum(axis=1), 1.0)
    pred = model.classes_[proba.argmax(axis=1)]
    assert list(pred) == ["impressora", "acesso"]


def test_top_features(data):
    pipe = build_pipeline("linear_svc").fit(list(data.texto), list(data.categoria))
    feats = top_features(pipe, k=5)
    assert set(feats) == set(data.categoria)
    assert any("impress" in f for f in feats["impressora"])
    assert top_features(build_pipeline("baseline").fit(list(data.texto), list(data.categoria))) == {}


def test_training_artifacts(trained):
    rep, reports = trained["report"], trained["reports"]
    assert trained["model_path"].exists()
    for name in ("metrics.json", "model_comparison.csv", "confusion_categoria.png", "reliability_prioridade.png",
                 "errors_categoria.csv"):  # fmt: skip
        assert (reports / name).exists(), name
    saved = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    assert saved["data"]["train"] + saved["data"]["test"] == 700
    cat = rep["targets"]["categoria"]
    assert cat["best_model"] != "baseline"
    assert cat["test_metrics"]["accuracy"] > 0.8
    assert rep["targets"]["prioridade"]["test_metrics"]["f1_macro"] > 0.4


def test_train_from_csv(tmp_path):
    from chamados.treino import main

    csv = tmp_path / "d.csv"
    generate_dataset(300, seed=5).to_csv(csv, index=False)
    main(["--data", str(csv), "--folds", "2", "--models", "complement_nb", "--out", str(tmp_path / "m"),
          "--reports", str(tmp_path / "r")])  # fmt: skip
    assert (tmp_path / "m" / "modelo.joblib").exists()
