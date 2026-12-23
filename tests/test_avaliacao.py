import numpy as np
import pytest

from chamados.avaliacao import (
    compute_metrics,
    error_analysis,
    expected_calibration_error,
    multiclass_brier,
    plot_confusion,
    plot_reliability,
)

CLASSES = ["a", "b"]


def test_brier_hand_checked():
    # sample 1: p = (1, 0), y = a -> 0 ; sample 2: p = (0.5, 0.5), y = a -> 0.25 + 0.25 = 0.5
    proba = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert multiclass_brier(["a", "a"], proba, CLASSES) == pytest.approx(0.25)


def test_ece_hand_checked():
    # 4 predictions at confidence 0.8 (bin 0.7-0.8], 3 correct -> |0.75 - 0.8| = 0.05
    proba = np.array([[0.8, 0.2]] * 4)
    assert expected_calibration_error(["a", "a", "a", "b"], proba, CLASSES) == pytest.approx(0.05)
    # perfectly confident and always right -> 0
    assert expected_calibration_error(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]), CLASSES) == 0


def test_compute_metrics_keys():
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    m = compute_metrics(["a", "b", "b"], proba, CLASSES)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert {"f1_macro", "log_loss", "brier", "ece", "per_class"} <= set(m)


def test_error_analysis():
    proba = np.array([[0.9, 0.1], [0.45, 0.55], [0.7, 0.3], [0.2, 0.8]])
    ea = error_analysis(["t1", "t2", "t3", "t4"], ["a", "a", "b", "b"], proba, CLASSES)
    assert ea["error_rate"] == 0.5
    assert ea["confident_errors"].texto.tolist() == ["t3", "t2"]  # sorted by confidence
    assert ea["top_confusions"].to_dict("records")[0]["count"] == 1
    assert ea["share_low_confidence"] == 0


def test_plots(tmp_path):
    proba = np.array([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])
    p1 = plot_confusion(["a", "b", "b"], ["a", "b", "a"], CLASSES, tmp_path / "c.png", "t")
    p2 = plot_reliability(["a", "b", "b"], proba, CLASSES, tmp_path / "r.png", "t")
    assert p1.read_bytes()[:4] == b"\x89PNG" and p2.exists()
