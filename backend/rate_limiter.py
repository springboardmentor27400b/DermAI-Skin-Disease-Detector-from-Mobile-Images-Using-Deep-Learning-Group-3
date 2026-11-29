"""
Rate Limiting Framework for DermAI Backend.
Provides client IP resolution with trusted proxy support, slowapi limiter instantiation,
standardized HTTP 429 response formatting with Retry-After headers, and audit log tracking.
"""

import os
import time
from typing import Optional, Set
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded


def get_trusted_proxies() -> Set[str]:
    """
    Returns the set of IP addresses of trusted upstream reverse proxies.
    Configured via the TRUSTED_PROXIES environment variable (comma-separated).
    """
    raw = os.getenv("TRUSTED_PROXIES", "").strip()
    if not raw:
        return set()
    return {ip.strip() for ip in raw.split(",") if ip.strip()}


def get_rate_limit_client_ip(request: Request) -> str:
    """
    Safely resolves client IP address for rate limiting.
    - If request.client is None, defaults to "127.0.0.1".
    - If the direct peer IP (request.client.host) is in TRUSTED_PROXIES and
      X-Forwarded-For is present, the leftmost client IP is used.
    - Otherwise, untrusted proxy headers are ignored and request.client.host is returned.
    """
    if request is None or not hasattr(request, "client") or request.client is None:
        return "127.0.0.1"

    peer_ip = getattr(request.client, "host", "127.0.0.1") or "127.0.0.1"
    trusted_proxies = get_trusted_proxies()

    if peer_ip in trusted_proxies:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            # Leftmost IP represents the initial client
            client_ip = forwarded_for.split(",")[0].strip()
            if client_ip:
                return client_ip

    return peer_ip


# Storage URL: Defaults to thread-safe in-memory sliding window ('memory://').
# In multi-worker production or container clusters, configure RATE_LIMIT_STORAGE_URL (e.g. redis://host:6379/0).
RATE_LIMIT_STORAGE_URL = os.getenv("RATE_LIMIT_STORAGE_URL", "memory://")

# Initialize slowapi Limiter
# Note: headers_enabled=False prevents slowapi from attempting to mutate Pydantic return models
# on HTTP 200 responses. Rate limit headers (including Retry-After) are injected into HTTP 429 responses
# by rate_limit_exceeded_handler.
limiter = Limiter(
    key_func=get_rate_limit_client_ip,
    headers_enabled=False,
    storage_uri=RATE_LIMIT_STORAGE_URL,
)

# Allow toggling rate limiting via environment variable (enabled by default)
limiter.enabled = os.getenv("RATE_LIMITING_ENABLED", "true").lower() in ("true", "1", "yes")


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """
    Custom exception handler for RateLimitExceeded.
    Returns HTTP 429 Too Many Requests with standard 'detail' message,
    injects Retry-After and X-RateLimit-* headers, and logs an audit event.
    """
    client_ip = get_rate_limit_client_ip(request)
    path = request.url.path if hasattr(request, "url") and request.url else "unknown"

    # Compute window stats / retry-after
    retry_after = 60
    limit_amount = None
    current_limit = getattr(request.state, "view_rate_limit", None)

    if current_limit and hasattr(request.app.state, "limiter"):
        try:
            window_stats = request.app.state.limiter.limiter.get_window_stats(
                current_limit[0], *current_limit[1]
            )
            reset_in = 1 + window_stats[0]
            retry_after = max(1, int(reset_in - time.time()))
            limit_amount = str(current_limit[0].amount)
        except Exception:
            retry_after = 60

    headers = {
        "Retry-After": str(retry_after),
    }
    if limit_amount:
        headers["X-RateLimit-Limit"] = limit_amount
        headers["X-RateLimit-Remaining"] = "0"

    content = {
        "detail": f"Too many requests. Rate limit exceeded ({exc.detail}). Please try again in {retry_after} seconds.",
        "retry_after": retry_after,
    }
    response = JSONResponse(
        content=content,
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers=headers,
    )

    # Audit logging for rate limit breach (never logs secrets)
    try:
        from database import get_db
        from main import log_audit_event

        db_override = getattr(request.app, "dependency_overrides", {}).get(get_db)
        if db_override:
            gen = db_override()
            db = next(gen)
            try:
                log_audit_event(
                    db=db,
                    user_id=None,
                    action="auth.rate_limit.exceeded",
                    details=f"Rate limit exceeded for endpoint: {request.method} {path} ({exc.detail})",
                    ip_address=client_ip,
                )
            finally:
                try:
                    next(gen)
                except StopIteration:
                    pass
        else:
            log_audit_event(
                db=None,
                user_id=None,
                action="auth.rate_limit.exceeded",
                details=f"Rate limit exceeded for endpoint: {request.method} {path} ({exc.detail})",
                ip_address=client_ip,
            )
    except Exception:
        pass  # Never allow audit logging errors to disrupt returning the 429 response

    return response
