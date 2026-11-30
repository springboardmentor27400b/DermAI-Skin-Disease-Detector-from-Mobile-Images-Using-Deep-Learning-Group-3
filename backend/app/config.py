import os
import secrets
from pathlib import Path
from urllib.parse import quote_plus

BACKEND_DIR = Path(__file__).resolve().parents[1]


def database_url_from_environment():
    configured = os.getenv("DATABASE_URL")
    if configured:
        return configured
    host = os.getenv("DB_HOST")
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    if host and user and password:
        name = os.getenv("DB_NAME", "dermai")
        port = os.getenv("DB_PORT", "5432")
        sslmode = os.getenv("DB_SSLMODE", "require")
        query = f"?sslmode={quote_plus(sslmode)}" if sslmode else ""
        return f"postgresql://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}/{quote_plus(name)}{query}"
    database_path = BACKEND_DIR / "database" / "dermai.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{database_path.as_posix()}"


class Settings:
    backend_dir = BACKEND_DIR
    database_url = database_url_from_environment()
    # Never ship a reusable signing secret in source. Set SECRET_KEY explicitly
    # for deployments; local development gets a process-local random key.
    secret_key = os.getenv("SECRET_KEY") or secrets.token_urlsafe(48)
    token_minutes = int(os.getenv("TOKEN_MINUTES", "60"))
    configured_upload_dir = Path(os.getenv("UPLOAD_DIR", str(backend_dir / "data" / "uploads"))).expanduser()
    upload_dir = (configured_upload_dir if configured_upload_dir.is_absolute()
                  else backend_dir / configured_upload_dir).resolve()
    configured_model_dir = Path(os.getenv("MODEL_DIR", "./models")).expanduser()
    # Resolve model storage from the backend location, not the shell's current
    # directory. This keeps Uvicorn launches from the project root and IDEs
    # pointing at the same trained checkpoints.
    model_dir = (configured_model_dir if configured_model_dir.is_absolute()
                 else backend_dir / configured_model_dir).resolve()
    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "5"))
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
    chat_api_base_url = os.getenv("CHAT_API_BASE_URL", "").strip().rstrip("/")
    chat_api_key = os.getenv("CHAT_API_KEY", "").strip()
    chat_model = os.getenv("CHAT_MODEL", "").strip()
    chat_timeout_seconds = float(os.getenv("CHAT_TIMEOUT_SECONDS", "20"))


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.model_dir.mkdir(parents=True, exist_ok=True)
