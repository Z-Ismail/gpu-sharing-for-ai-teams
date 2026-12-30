FROM python:3.12-slim
RUN pip install --no-cache-dir "kubernetes==34.1.0" "prometheus-client==0.23.1"
COPY src/gpushare /app/gpushare
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
USER 65532
ENTRYPOINT ["python", "-m", "gpushare.controller"]
