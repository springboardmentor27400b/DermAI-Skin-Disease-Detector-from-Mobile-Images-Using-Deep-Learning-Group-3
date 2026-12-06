"""Short-lived, scoped URLs for browser-rendered private image assets."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import jwt
from fastapi import HTTPException
from fastapi.responses import FileResponse
from jwt import InvalidTokenError

from app.core.security import JWT_ALGORITHM, JWT_SECRET_KEY
from app.core.storage import ORIGINAL_DIR, PROCESSED_DIR, PROFILES_DIR

_MEDIA_TTL = timedelta(minutes=15)
_MEDIA_ROOTS = {
    "processed-images": PROCESSED_DIR,
    "original-images": ORIGINAL_DIR,
    "profile-photos": PROFILES_DIR,
}


def _media_url(scope: str, filename: str, user_id: int) -> str:
    if scope not in _MEDIA_ROOTS or Path(filename).name != filename:
        raise ValueError("Unsupported private media reference")
    expires = datetime.now(timezone.utc) + _MEDIA_TTL
    token = jwt.encode(
        {
            "sub": str(user_id),
            "purpose": "dermai:media",
            "scope": scope,
            "name": filename,
            "exp": expires,
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    return f"/images/assets/{quote(token, safe='')}"


def sign_asset_references(value, user_id: int):
    """Replace internal storage paths in an authorized response with signed URLs."""
    if isinstance(value, dict):
        return {key: sign_asset_references(item, user_id) for key, item in value.items()}
    if isinstance(value, list):
        return [sign_asset_references(item, user_id) for item in value]
    if isinstance(value, tuple):
        return tuple(sign_asset_references(item, user_id) for item in value)
    if not isinstance(value, str):
        return value

    for scope in _MEDIA_ROOTS:
        prefix = f"/{scope}/"
        if value.startswith(prefix):
            filename = value[len(prefix):].split("?", 1)[0]
            return _media_url(scope, filename, user_id)
    return value


def serve_signed_asset(token: str) -> FileResponse:
    try:
        claims = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub", "purpose", "scope", "name"]},
        )
    except InvalidTokenError:
        raise HTTPException(status_code=404, detail="Image asset not found.") from None

    scope = claims.get("scope")
    filename = claims.get("name")
    if (
        claims.get("purpose") != "dermai:media"
        or scope not in _MEDIA_ROOTS
        or not isinstance(filename, str)
        or Path(filename).name != filename
    ):
        raise HTTPException(status_code=404, detail="Image asset not found.")

    path = _MEDIA_ROOTS[scope] / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image asset not found.")
    media_type = "image/png" if path.suffix.lower() == ".png" else None
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )
