# syntax=docker/dockerfile:1
FROM python:3.12-slim
WORKDIR /app
COPY web_application/backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Retain all existing model graph bytes and verify them before serving.
RUN --mount=type=bind,source=.,target=/source \
    for model in A B C; do cat /source/model_artifacts/onnx/"$model".onnx.part-* > "$model.onnx" || exit 1; done \
    && cat /source/model_artifacts/onnx/model.onnx.part-* > D.onnx \
    && sha256sum -c /source/model_artifacts/onnx/ensemble-models.sha256
# Keep the existing /app runtime layout (the web server and worker expect colocated files).
COPY web_application/backend/app.py web_application/backend/onnx_worker.py web_application/backend/inference.py ./
COPY web_application/frontend/index.html web_application/frontend/style.css web_application/frontend/app.js ./
ENV PORT=10000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --worker-class gthread --threads 2 --timeout 120 app:app"]
