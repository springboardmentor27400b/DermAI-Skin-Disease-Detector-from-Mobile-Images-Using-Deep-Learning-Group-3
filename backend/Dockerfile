FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch and compatible torchvision
RUN python -m pip install --upgrade pip setuptools wheel && pip install --no-cache-dir --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1

# Install backend dependencies
COPY backend/requirements-docker.txt /app/requirements-docker.txt
RUN pip install --no-cache-dir -r /app/requirements-docker.txt

# Copy backend source code and model files
COPY backend/ /app/backend/
COPY dermai_model.pth /app/dermai_model.pth

RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

ENV PYTHONUNBUFFERED=1
ENV DERMAI_RELEVANCE_MODEL_PATH=/app/backend/models/binary_relevance/best.pt

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]



