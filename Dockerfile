# Self-contained image: installs the package, trains on the synthetic dataset
# at build time (fully offline, ~1 min) and serves the API with uvicorn.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/modelo.joblib

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && chamados-treinar --n 4000 --seed 42 --out /app/models --reports /app/reports

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "chamados.api:app", "--host", "0.0.0.0", "--port", "8000"]
