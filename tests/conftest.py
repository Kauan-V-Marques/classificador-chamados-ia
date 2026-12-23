"""Shared fixture: a small model trained once per test session (fast settings)."""

import pytest

from chamados.treino import TrainConfig, train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("treino")
    cfg = TrainConfig(n=700, seed=7, folds=3, models=("baseline", "complement_nb", "linear_svc"),
                      out=root / "models", reports=root / "reports")  # fmt: skip
    report = train(cfg)
    return {"report": report, "model_path": root / "models" / "modelo.joblib", "reports": root / "reports"}
