from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.staticfiles import StaticFiles

from .config import settings
from .db import Base, SessionLocal, engine
from .models import User
from .routers import analysis, auth, cases, dashboard, registry
from .security import hash_pw
from .services.inference import predictor


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if settings.admin_email and settings.admin_password and not db.query(User).filter_by(email=settings.admin_email).first():
            db.add(User(email=settings.admin_email.lower(), name="Administrator", role="admin", hashed_password=hash_pw(settings.admin_password)))
            db.commit()
        registry.init_models(db)
    yield


app = FastAPI(title="DermAI API", version="1.0", lifespan=lifespan,
              description="Skin-lesion screening and decision support. Not a medical diagnostic system.")
api = APIRouter(prefix="/api")
for r in (auth.router, cases.router, analysis.router, dashboard.router, registry.router):
    api.include_router(r)


@api.get("/health")
def health():
    return {"status": "ok", "model": predictor.version, "simulated": predictor.demo}


app.include_router(api)
UI = Path(__file__).resolve().parents[2] / "frontend"
if not UI.exists():
    UI = Path("/app/frontend")
if UI.exists():
    app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
