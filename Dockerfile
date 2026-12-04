FROM python:3.11-slim

WORKDIR /app

RUN useradd --create-home --uid 10001 --shell /bin/bash appuser

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src/ ./src/
COPY models/app_config.json models/labels.json models/leafcheck_v2_mnv3s_s42.onnx ./models/

RUN pip install --no-cache-dir --no-deps . \
    && chown -R appuser:appuser /app

USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LEAFCHECK_THREADS=1 \
    OMP_NUM_THREADS=1 \
    GRADIO_ANALYTICS_ENABLED=False

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn --factory leafcheck.api:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
