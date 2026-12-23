"""FastAPI service.

Run locally::

    uvicorn chamados.api:app --reload            # MODEL_PATH defaults to models/modelo.joblib

Endpoints
---------
``GET /health``          liveness + whether a model is loaded
``POST /classify``       ``{"text": "..."}`` -> category, priority, probabilities
``POST /classify/batch`` ``{"texts": ["...", "..."]}`` (up to 100 texts)
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__

REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.5"))


class TicketIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000, examples=["impressora do financeiro não imprime, urgente"])


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)


class Prediction(BaseModel):
    category: str
    category_confidence: float
    priority: str
    priority_confidence: float
    needs_review: bool = Field(description="true when any confidence is below REVIEW_THRESHOLD")
    probabilities: dict[str, dict[str, float]]


class Health(BaseModel):
    status: str
    model_loaded: bool
    api_version: str
    model_trained_at: str | None = None
    models: dict[str, str] | None = None


def _predict(bundle: dict, texts: list[str]) -> list[Prediction]:
    out_probs = {}
    for target in ("categoria", "prioridade"):
        model = bundle[target]
        out_probs[target] = (list(model.classes_), model.predict_proba(texts))
    preds = []
    for i in range(len(texts)):
        probs = {}
        best = {}
        for target, (classes, proba) in out_probs.items():
            row = proba[i]
            probs[target] = {c: round(float(p), 4) for c, p in zip(classes, row, strict=True)}
            j = int(row.argmax())
            best[target] = (classes[j], float(row[j]))
        preds.append(
            Prediction(
                category=best["categoria"][0],
                category_confidence=round(best["categoria"][1], 4),
                priority=best["prioridade"][0],
                priority_confidence=round(best["prioridade"][1], 4),
                needs_review=min(best["categoria"][1], best["prioridade"][1]) < REVIEW_THRESHOLD,
                probabilities={"category": probs["categoria"], "priority": probs["prioridade"]},
            )
        )
    return preds


def create_app(model_path: str | Path | None = None) -> FastAPI:
    path = Path(model_path or os.getenv("MODEL_PATH", "models/modelo.joblib"))
    bundle = joblib.load(path) if path.exists() else None

    api = FastAPI(
        title="Classificador de chamados",
        version=__version__,
        description="Classifies Portuguese IT support tickets into category and priority (synthetic training data).",
    )

    @api.get("/health", response_model=Health)
    def health() -> Health:
        return Health(
            status="ok",
            model_loaded=bundle is not None,
            api_version=__version__,
            model_trained_at=bundle.get("trained_at") if bundle else None,
            models=bundle["meta"]["targets"] if bundle else None,
        )

    def _require():
        if bundle is None:
            raise HTTPException(status_code=503, detail=f"model not loaded (expected at {path})")
        return bundle

    @api.post("/classify", response_model=Prediction)
    def classify(ticket: TicketIn) -> Prediction:
        return _predict(_require(), [ticket.text])[0]

    @api.post("/classify/batch", response_model=list[Prediction])
    def classify_batch(batch: BatchIn) -> list[Prediction]:
        if any(len(t.strip()) < 3 for t in batch.texts):
            raise HTTPException(status_code=422, detail="every text needs at least 3 characters")
        return _predict(_require(), batch.texts)

    return api


app = create_app()
