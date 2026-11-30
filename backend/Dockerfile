FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/react/package*.json ./
RUN npm ci
COPY frontend/react/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Optional: CPU inference when an external checkpoint is installed.   docker build --build-arg WITH_TORCH=1 ...
ARG WITH_TORCH=0
RUN if [ "$WITH_TORCH" = "1" ]; then pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu; fi
COPY backend/app ./app
COPY backend/models ./models
COPY frontend ./frontend
COPY --from=frontend-build /frontend/dist ./frontend/react/dist
RUN useradd -m app && mkdir -p /app/data /app/models && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
