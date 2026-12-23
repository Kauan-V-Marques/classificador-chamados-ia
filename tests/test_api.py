import pytest
from fastapi.testclient import TestClient

from chamados.api import create_app


@pytest.fixture(scope="module")
def client(trained):
    return TestClient(create_app(trained["model_path"]))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert set(body["models"]) == {"categoria", "prioridade"}


def test_classify(client):
    r = client.post("/classify", json={"text": "a impressora do financeiro está offline, urgente"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "impressora"
    assert body["priority"] in {"baixa", "media", "alta", "critica"}
    for probs in body["probabilities"].values():
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0 <= body["category_confidence"] <= 1
    assert isinstance(body["needs_review"], bool)


def test_classify_batch(client):
    texts = ["esqueci minha senha do ERP", "o wifi cai toda hora no escritório"]
    r = client.post("/classify/batch", json={"texts": texts})
    assert r.status_code == 200
    assert [p["category"] for p in r.json()] == ["acesso", "rede"]


@pytest.mark.parametrize(
    "path, payload",
    [("/classify", {"text": "oi"}), ("/classify", {}), ("/classify/batch", {"texts": []}),
     ("/classify/batch", {"texts": ["ok", "texto valido"]})],
)  # fmt: skip
def test_validation_errors(client, path, payload):
    assert client.post(path, json=payload).status_code == 422


def test_missing_model_returns_503(tmp_path):
    c = TestClient(create_app(tmp_path / "nope.joblib"))
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/classify", json={"text": "meu notebook não liga"}).status_code == 503
