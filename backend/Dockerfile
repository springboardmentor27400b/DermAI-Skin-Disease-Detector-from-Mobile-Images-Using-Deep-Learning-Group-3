FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.docker.txt /app/backend/requirements.docker.txt

RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/backend/requirements.docker.txt

COPY backend/app /app/backend/app

RUN mkdir -p /app/backend/uploads \
    /app/training/outputs/model_comparison \
    /app/training/outputs/mobilenet_v3_5epoch \
    /app/training/outputs/experiment1 \
    /app/data

# Include non-checkpoint evaluation reports & ML visualization PNGs
COPY training/outputs/evaluation_summary.json /app/training/outputs/evaluation_summary.json
COPY training/outputs/test_classification_report.csv /app/training/outputs/test_classification_report.csv
COPY training/outputs/model_comparison /app/training/outputs/model_comparison
COPY training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_curves.png /app/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_curves.png
COPY training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_history.csv /app/training/outputs/mobilenet_v3_5epoch/mobilenet_v3_5epoch_history.csv
COPY training/outputs/swin_t/swin_t_curves.png /app/training/outputs/swin_t/swin_t_curves.png
COPY training/outputs/swin_t/swin_t_history.csv /app/training/outputs/swin_t/swin_t_history.csv
COPY training/outputs/experiment1/experiment1_training_curves.png /app/training/outputs/experiment1/experiment1_training_curves.png

WORKDIR /app/backend

ENV DATABASE_URL=sqlite:////app/data/dermai.db
ENV UPLOAD_DIR=/app/backend/uploads

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
