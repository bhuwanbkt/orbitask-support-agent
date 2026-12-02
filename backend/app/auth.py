"""Zitadel ID-token validation.

The frontend signs the customer in with Zitadel (OIDC authorization code + PKCE),
then sends the ID token as ``Authorization: Bearer <token>``. We verify the
signature against Zitadel's JWKS, plus issuer, audience and expiry, and map
the claims, including user metadata (``workspace_id``), into the shape
``IdentityService.verify_with_claims`` expects.

Signing in is optional: guests can still verify in the conversation.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any

import jwt

from app.config import Settings

METADATA_CLAIM = "urn:zitadel:iam:user:metadata"


class AuthError(Exception):
    pass


@lru_cache(maxsize=4)
def _jwks_client(issuer: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{issuer.rstrip('/')}/oauth/v2/keys", cache_keys=True, lifespan=3600)


def _decode_metadata(raw: Any) -> dict[str, str]:
    """Zitadel returns metadata values base64-encoded."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in raw.items():
        try:
            out[str(key)] = base64.b64decode(str(value)).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            out[str(key)] = str(value)
    return out


def claims_from_token(token: str, settings: Settings) -> dict[str, Any]:
    if not settings.zitadel_issuer or not settings.zitadel_audience:
        raise AuthError("Portal sign-in isn't configured on this server.")
    try:
        key = _jwks_client(settings.zitadel_issuer).get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=settings.zitadel_audience,
            issuer=settings.zitadel_issuer.rstrip("/"),
            options={"require": ["exp", "iat", "sub"]},
            leeway=30,
        )
    except jwt.PyJWTError as exc:
        raise AuthError(f"invalid token: {exc}") from exc
    return {
        "sub": payload["sub"],
        "email": payload.get("email", ""),
        "email_verified": bool(payload.get("email_verified", False)),
        "name": payload.get("name"),
        "metadata": _decode_metadata(payload.get(METADATA_CLAIM)),
    }


def optional_claims(authorization: str | None, settings: Settings) -> dict[str, Any] | None:
    """Return validated claims, or ``None`` for guests. An invalid token is treated as a guest."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    try:
        return claims_from_token(authorization.split(" ", 1)[1].strip(), settings)
    except AuthError:
        return None
