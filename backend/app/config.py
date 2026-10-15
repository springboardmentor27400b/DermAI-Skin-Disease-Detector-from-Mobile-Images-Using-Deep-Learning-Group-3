import os
from pathlib import Path


class Settings:
    database_url = os.getenv("DATABASE_URL", "sqlite:///./dermai.db")
    secret_key = os.getenv("SECRET_KEY", "change-me-in-production")
    token_minutes = int(os.getenv("TOKEN_MINUTES", "60"))
    upload_dir = Path(os.getenv("UPLOAD_DIR", "./data/uploads"))
    model_dir = Path(os.getenv("MODEL_DIR", "./models"))
    max_upload_mb = 5
    min_side_px = 224
    low_confidence = float(os.getenv("LOW_CONFIDENCE", "0.6"))
    base_url = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
    smtp_host = os.getenv("SMTP_HOST")  # unset = reset emails are printed to the server log (dev mode)
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user, smtp_password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    smtp_from = os.getenv("SMTP_FROM", "no-reply@dermai.local")
    google_client_id, google_client_secret = os.getenv("GOOGLE_CLIENT_ID"), os.getenv("GOOGLE_CLIENT_SECRET")
    admin_email = os.getenv("ADMIN_EMAIL")
    admin_password = os.getenv("ADMIN_PASSWORD")


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.model_dir.mkdir(parents=True, exist_ok=True)
