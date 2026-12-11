# Lightweight API image that serves an exported ONNX model (no PyTorch inside).
#
#   python -m itemcheck.export --checkpoint runs/v1/best.pt --out runs/v1/model.onnx
#   docker build -t itemcheck-api .
#   docker run -p 8000:8000 -v ${PWD}/runs/v1:/models itemcheck-api
#
# The mounted folder must contain model.onnx and model.json. Open http://localhost:8000/

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ITEMCHECK_MODEL=/models/model.onnx

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "itemcheck.api:app", "--host", "0.0.0.0", "--port", "8000"]
