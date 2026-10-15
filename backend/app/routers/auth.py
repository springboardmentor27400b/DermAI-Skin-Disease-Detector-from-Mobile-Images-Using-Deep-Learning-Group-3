import json
import secrets
import urllib.parse
import urllib.request

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import current_user
from ..models import User
from ..security import hash_pw, make_purpose_token, make_token, read_token, verify_pw
from ..services import mailer
from ..services.audit import audit

router = APIRouter(prefix="/auth", tags=["auth"])
SELF_ROLES = ("patient", "clinician", "researcher")  # ml_engineer and admin are assigned by an admin


class Register(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(default="", max_length=120)
    role: str = "patient"


class Login(BaseModel):
    email: EmailStr
    password: str


class Profile(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    role: str | None = None


class Password(BaseModel):
    current: str
    new: str = Field(min_length=8, max_length=128)


class Forgot(BaseModel):
    email: EmailStr


class Reset(BaseModel):
    token: str
    new: str = Field(min_length=8, max_length=128)


def tok(u):
    return make_token(u.id, u.role, u.token_version or 0)


def out(u):
    return {"id": u.id, "email": u.email, "name": u.name, "role": u.role}


@router.post("/register")
def register(b: Register, db: Session = Depends(get_db)):
    if b.role not in SELF_ROLES:
        raise HTTPException(400, f"Role must be one of {SELF_ROLES}")
    email = b.email.lower()
    if db.query(User).filter_by(email=email).first():
        raise HTTPException(409, "An account with this email already exists")
    u = User(email=email, name=b.name, role=b.role, hashed_password=hash_pw(b.password))
    db.add(u); db.flush()
    audit(db, u.id, "register", b.role); db.commit()
    return {"token": tok(u), "user": out(u)}


@router.post("/login")
def login(b: Login, db: Session = Depends(get_db)):
    u = db.query(User).filter_by(email=b.email.lower()).first()
    if not u or not u.active or not verify_pw(b.password, u.hashed_password):
        audit(db, u.id if u else None, "login_failed", b.email.lower()); db.commit()
        raise HTTPException(401, "Incorrect email or password")
    audit(db, u.id, "login"); db.commit()
    return {"token": tok(u), "user": out(u)}


@router.get("/me")
def me(u: User = Depends(current_user)):
    return out(u)


@router.patch("/me")
def update_me(b: Profile, u: User = Depends(current_user), db: Session = Depends(get_db)):
    if b.name is not None:
        u.name = b.name
    if b.role and b.role != u.role:
        if u.role not in SELF_ROLES or b.role not in SELF_ROLES:
            raise HTTPException(403, "This role change needs an administrator")
        u.role = b.role
    audit(db, u.id, "profile_update"); db.commit()
    return {"token": tok(u), "user": out(u)}


@router.post("/password")
def change_password(b: Password, u: User = Depends(current_user), db: Session = Depends(get_db)):
    if not verify_pw(b.current, u.hashed_password):
        raise HTTPException(400, "Current password is incorrect")
    u.hashed_password = hash_pw(b.new)
    u.token_version = (u.token_version or 0) + 1  # signs out every other session
    audit(db, u.id, "password_change"); db.commit()
    return {"ok": True, "token": tok(u)}


@router.post("/logout")
def logout(u: User = Depends(current_user), db: Session = Depends(get_db)):
    """Server-side logout: revokes every token issued to this account."""
    u.token_version = (u.token_version or 0) + 1
    audit(db, u.id, "logout"); db.commit()
    return {"ok": True}


@router.post("/refresh")
def refresh(u: User = Depends(current_user)):
    """Sliding session: exchange a still-valid token for a fresh one."""
    return {"token": tok(u), "user": out(u)}


@router.post("/forgot-password")
def forgot(b: Forgot, db: Session = Depends(get_db)):
    u = db.query(User).filter_by(email=b.email.lower()).first()
    if u and u.active:
        t = make_purpose_token("reset", 30, sub=str(u.id), ver=u.token_version or 0)
        mailer.send(u.email, "Reset your DermAI password", f"Open this link within 30 minutes:\n{settings.base_url}/#reset={t}\n\nIf you did not ask for this, ignore this email.")
        audit(db, u.id, "password_reset_requested"); db.commit()
    return {"ok": True}  # same answer whether or not the account exists


@router.post("/reset-password")
def reset(b: Reset, db: Session = Depends(get_db)):
    try:
        p = read_token(b.token)
        u = db.get(User, int(p["sub"]))
        if p.get("purpose") != "reset" or not u or p.get("ver") != (u.token_version or 0):
            raise ValueError
    except (jwt.PyJWTError, ValueError, KeyError):
        raise HTTPException(400, "This reset link is invalid or has expired")
    u.hashed_password = hash_pw(b.new)
    u.token_version = (u.token_version or 0) + 1  # also makes the link single-use
    audit(db, u.id, "password_reset"); db.commit()
    return {"ok": True}


@router.get("/providers")
def providers():
    return {"google": bool(settings.google_client_id and settings.google_client_secret)}


@router.get("/google/login")
def google_login():
    if not (settings.google_client_id and settings.google_client_secret):
        raise HTTPException(404, "Google sign-in is not configured")
    q = urllib.parse.urlencode({"client_id": settings.google_client_id, "redirect_uri": f"{settings.base_url}/api/auth/google/callback",
                                "response_type": "code", "scope": "openid email profile", "prompt": "select_account",
                                "state": make_purpose_token("oauth", 10, n=secrets.token_hex(8))})
    return RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + q)


def _post(url, data):
    req = urllib.request.Request(url, urllib.parse.urlencode(data).encode(), {"Content-Type": "application/x-www-form-urlencoded"})
    return json.load(urllib.request.urlopen(req, timeout=15))


@router.get("/google/callback")
def google_callback(code: str, state: str, db: Session = Depends(get_db)):
    """OAuth2 authorization-code flow. NOT tested against Google here (needs real client credentials)."""
    try:
        if read_token(state).get("purpose") != "oauth":
            raise ValueError
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(400, "Invalid sign-in state. Start again.")
    try:
        t = _post("https://oauth2.googleapis.com/token", {"code": code, "client_id": settings.google_client_id, "client_secret": settings.google_client_secret,
                                                          "redirect_uri": f"{settings.base_url}/api/auth/google/callback", "grant_type": "authorization_code"})
        req = urllib.request.Request("https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": "Bearer " + t["access_token"]})
        info = json.load(urllib.request.urlopen(req, timeout=15))
    except Exception:  # noqa: BLE001
        raise HTTPException(502, "Google sign-in failed. Try again or use email and password.")
    if not info.get("email_verified"):
        raise HTTPException(403, "Your Google email is not verified")
    email = info["email"].lower()
    u = db.query(User).filter_by(email=email).first()
    if not u:
        u = User(email=email, name=info.get("name", ""), role="patient", hashed_password=hash_pw(secrets.token_urlsafe(32)))
        db.add(u); db.flush()
    if not u.active:
        raise HTTPException(403, "Account disabled")
    audit(db, u.id, "login_google"); db.commit()
    return RedirectResponse(f"{settings.base_url}/#token={tok(u)}")
