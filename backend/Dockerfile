# syntax=docker/dockerfile:1

FROM node:22-alpine AS frontend-build
WORKDIR /src/frontend/react
COPY frontend/react/package.json frontend/react/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/react/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install --no-install-recommends -y libgomp1 && rm -rf /var/lib/apt/lists/*

ARG WITH_TORCH=1
COPY backend/requirements.txt /tmp/requirements.txt
RUN set -eux; \
    grep -Ev '^(torch|torchvision)([[:space:]<=>].*)?$' /tmp/requirements.txt > /tmp/runtime-requirements.txt; \
    pip install --no-cache-dir -r /tmp/runtime-requirements.txt; \
    case "$WITH_TORCH" in \
      1) pip install --no-cache-dir 'torch>=2.8' 'torchvision>=0.23' --index-url https://download.pytorch.org/whl/cpu ;; \
      0) echo 'PyTorch inference dependencies omitted (WITH_TORCH=0)' ;; \
      *) echo 'WITH_TORCH must be 0 or 1' >&2; exit 1 ;; \
    esac
RUN pip install --no-cache-dir 'psycopg[binary]>=3.2'
COPY backend/app ./app
COPY backend/models/mobilenet_v3_large.pt \
    backend/models/mobilenet_v3_large.metrics.json \
    backend/models/efficientnet_b0_extended.pt \
    backend/models/efficientnet_b0_extended.metrics.json \
    backend/models/densenet121.pt \
    backend/models/densenet121.metrics.json \
    backend/models/vit_tiny.pt \
    backend/models/vit_tiny.metrics.json \
    backend/models/resnet50_extended.pt \
    backend/models/resnet50_extended.metrics.json \
    backend/models/resnet50_multiscale_fusion.pt \
    backend/models/resnet50_multiscale_fusion.metrics.json \
    backend/models/pad_ufes20_compact_ensemble.ensemble.json \
    ./models/
COPY frontend/ ./frontend/
COPY --from=frontend-build /src/frontend/react/dist ./frontend/react/dist
RUN useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/data/uploads \
    && chown -R app:app /app/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c 'import os,urllib.request; urllib.request.urlopen("http://127.0.0.1:"+os.getenv("PORT","8000")+"/api/health",timeout=4)' || exit 1
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
