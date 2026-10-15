import datetime as dt

import bcrypt
import jwt

from .config import settings


def hash_pw(p: str) -> str:
    return bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()


def verify_pw(p: str, h: str) -> bool:
    try:
        return bcrypt.checkpw(p.encode(), h.encode())
    except ValueError:
        return False


def _enc(payload: dict, minutes: int) -> str:
    payload["exp"] = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=minutes)
    return jwt.encode(payload, settings.secret_key, algorithm="HS256")


def make_token(uid: int, role: str, ver: int = 0) -> str:
    return _enc({"sub": str(uid), "role": role, "ver": ver}, settings.token_minutes)


def make_purpose_token(purpose: str, minutes: int, **kw) -> str:
    return _enc({"purpose": purpose, **kw}, minutes)


def read_token(tok: str) -> dict:
    return jwt.decode(tok, settings.secret_key, algorithms=["HS256"])
