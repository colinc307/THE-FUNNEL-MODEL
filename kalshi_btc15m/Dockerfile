# Funnel Model website: recorder + predictor + dashboard in one container.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY btc15m ./btc15m
RUN pip install --no-cache-dir '.[model,vision]'
# Keep the database, models and reports on a persistent volume mounted at /data.
ENV BTC15M_DB_PATH=/data/btc15m.sqlite PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["btc15m", "serve"]
