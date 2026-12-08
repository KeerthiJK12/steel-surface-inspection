# syntax=docker/dockerfile:1
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN --mount=type=bind,source=.,target=/source \
    for model in A B C; do cat /source/"$model".onnx.part-* > "$model.onnx" || exit 1; done \
    && cat /source/model.onnx.part-* > D.onnx \
    && sha256sum -c /source/ensemble-models.sha256
COPY app.py onnx_worker.py inference.py index.html style.css app.js ./
ENV PORT=10000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --worker-class gthread --threads 2 --timeout 120 app:app"]
