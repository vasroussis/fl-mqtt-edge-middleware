# Federated Learning Client Container
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# /shared  -> mounted at runtime from ./shared (contains mqtt_client.py)
# /app     -> mounted at runtime from ./client  (contains fl_client.py, config.py)
# PYTHONPATH ensures both packages are importable without installing them.
ENV PYTHONPATH=/shared:/app

COPY . .

CMD ["python", "fl_client.py"]
