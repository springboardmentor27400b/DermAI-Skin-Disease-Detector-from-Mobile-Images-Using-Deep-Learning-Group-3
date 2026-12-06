FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
# The API uses torchvision for the EfficientNet-B0 production checkpoint.
# Install CPU-only wheels so inference works consistently without a GPU host.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.10.0 torchvision==0.25.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY backend/ml ./ml
COPY backend/alembic ./alembic
COPY backend/alembic.ini ./alembic.ini
COPY backend/create_tables.py ./create_tables.py
COPY backend/migrate.py ./migrate.py
RUN mkdir -p /app/eda_outputs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os; from urllib.request import urlopen; urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
