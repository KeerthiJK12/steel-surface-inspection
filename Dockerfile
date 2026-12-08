FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN --mount=type=bind,source=.,target=/source \
    cat /source/model.onnx.part-* > model.onnx && sha256sum -c /source/model.sha256
COPY app.py index.html style.css app.js ./
ENV PORT=10000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 90 app:app"]
