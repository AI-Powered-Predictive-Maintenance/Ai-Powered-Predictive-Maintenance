FROM python:3.12-slim
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

ARG TORCH_INDEX_URL=
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-api.txt ./
RUN if [ -n "$TORCH_INDEX_URL" ]; then pip install torch==2.15.0 --index-url "$TORCH_INDEX_URL"; fi \
    && pip install -r requirements.txt -r requirements-api.txt

COPY app ./app
COPY src ./src
COPY xai ./xai
COPY reports ./reports
COPY artifacts ./artifacts
COPY models ./models
COPY data/features/train_features.csv ./data/features/train_features.csv

RUN useradd --create-home --uid 1000 hexamind && chown -R hexamind /app
USER hexamind

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
