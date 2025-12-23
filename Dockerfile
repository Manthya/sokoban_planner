FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive

# Install minimal dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git build-essential \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    streamlit==1.31.0 \
    requests==2.31.0 && \
    pip cache purge

# Copy application
COPY . .

# Setup
RUN chmod +x /app/entrypoint.sh && mkdir -p data/results logs

# Environment
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    CUDA_LAUNCH_BLOCKING=1

EXPOSE 8000 8502
ENTRYPOINT ["./entrypoint.sh"]
