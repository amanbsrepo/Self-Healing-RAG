FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false \
    OMP_NUM_THREADS=1 API_HOST=0.0.0.0 API_PORT=8000 \
    API_DEMO_MODE=true \
    API_DATA_DIR=/var/lib/rag API_MODEL_CACHE_DIR=/models

RUN groupadd --gid 10001 rag \
    && useradd --uid 10001 --gid 10001 --no-create-home --no-log-init rag \
    && install -d -o rag -g rag -m 0750 /var/lib/rag
WORKDIR /app

COPY requirements-api-linux.lock ./
RUN python -m pip install --index-url https://pypi.org/simple --no-cache-dir --only-binary=:all: \
    -r requirements-api-linux.lock && python -m pip check
COPY self_healing_rag/ ./self_healing_rag/

USER 10001:10001
EXPOSE 8000
VOLUME ["/var/lib/rag"]

HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); opener.open('http://127.0.0.1:' + os.environ.get('API_PORT', '8000') + '/health', timeout=2).close()"]

CMD ["python", "-m", "self_healing_rag.api.main"]
