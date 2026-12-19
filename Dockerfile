# Multi-arch runtime (linux/arm64 + linux/amd64) for FastAPI API & Streamlit UI
FROM python:3.10-slim

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    OPENCV_IO_MAX_IMAGE_PIXELS=1099511627776

# System runtime dependencies for OpenCV, rasterio, scientific libs & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages first to preserve Docker layer caching
COPY requirements.txt .
RUN grep -viE "^(romatch|romav2)\b" requirements.txt > /tmp/requirements-core.txt \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements-core.txt requests \
    && (pip install --no-cache-dir romatch romav2 || true) \
    && rm -f /tmp/requirements-core.txt

# Copy project source, UI, configs, samples, and models (filtered via .dockerignore)
COPY . .

RUN mkdir -p /app/data /app/outputs /tmp/Ultralytics /tmp/matplotlib

EXPOSE 8000 8501

# Default single-container command (overridden per service in docker-compose.yml & k8s/)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000 & streamlit run ui_clean/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]
