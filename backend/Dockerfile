# ==============================================================================
# DermAI Backend - Container Image Definition
# Python 3.11 Slim with PyTorch CPU & OpenCV Runtime Dependencies
# ==============================================================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install operating system dependencies required for OpenCV, PostgreSQL, and gosu for privilege drop
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gosu \
    libgl1 \
    libglib2.0-0 \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Install Python package dependencies (CPU-only PyTorch first, then application requirements)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.6.0+cpu torchvision==0.21.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend application source code and models
COPY . .

# Create non-root system user and prepare application directories with least-privilege permissions
RUN groupadd -g 1001 dermai && \
    useradd -m -u 1001 -g 1001 -s /bin/sh dermai && \
    mkdir -p /app/uploads/cases /app/models && \
    chown -R dermai:dermai /app && \
    chmod 0750 /app/uploads /app/uploads/cases /app/models && \
    chmod 0750 /app/entrypoint.sh /app/start.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health/ready || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/app/start.sh"]
