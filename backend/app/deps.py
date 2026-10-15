import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .db import get_db
from .models import User
from .security import read_token

bearer = HTTPBearer(auto_error=False)


def current_user(cred: HTTPAuthorizationCredentials = Depends(bearer), db: Session = Depends(get_db)) -> User:
    if not cred:
        raise HTTPException(401, "Not authenticated")
    try:
        p = read_token(cred.credentials)
        if "purpose" in p:  # reset / oauth-state tokens are not session tokens
            raise KeyError
        uid = int(p["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(401, "Session expired or invalid. Sign in again.")
    user = db.get(User, uid)
    if not user or not user.active or p.get("ver", 0) != (user.token_version or 0):
        raise HTTPException(401, "Account not available")
    return user


def require(*roles):
    def dep(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(403, "Your role cannot access this resource")
        return user
    return dep
