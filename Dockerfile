FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 ANONYMIZED_TELEMETRY=False
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY app/*.py ./app/
COPY scripts/icc_identities.csv ./scripts/
COPY data/processed/dashboard/*.parquet data/processed/dashboard/icc_xgb.json data/processed/dashboard/manifest.json ./data/processed/dashboard/
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
