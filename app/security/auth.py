
import os
from typing import Any

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from app.retrieval.vector_store import SUPPORTED_ROLES


load_dotenv()

# This local training implementation deliberately supports HS256 only.
JWT_ALGORITHM = "HS256"

JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ISSUER = os.getenv("JWT_ISSUER", "agentic-rag-training")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "agentic-rag-api")

security = HTTPBearer(auto_error=False)


def validate_jwt_configuration() -> None:
    """
    Validate the local JWT configuration.

    HS256 requires a sufficiently strong shared secret.
    Production deployments should use an external identity provider
    and managed signing keys.
    """
    if not JWT_SECRET:
        raise RuntimeError("JWT_SECRET is not configured.")

    if len(JWT_SECRET.encode("utf-8")) < 32:
        raise RuntimeError(
            "JWT_SECRET must contain at least 32 bytes for HS256."
        )

    if not JWT_ISSUER or not JWT_AUDIENCE:
        raise RuntimeError(
            "JWT_ISSUER and JWT_AUDIENCE must be configured."
        )


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> dict[str, Any]:

    if credentials is None:
        raise unauthorized("Authentication credentials are required.")

    try:
        validate_jwt_configuration()
    except RuntimeError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT authentication is not configured correctly.",
        )

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
            options={
                "require": [
                    "exp",
                    "iat",
                    "sub",
                    "role",
                    "iss",
                    "aud",
                ]
            },
        )

    except jwt.ExpiredSignatureError:
        raise unauthorized("Access token has expired.")

    except jwt.InvalidTokenError:
        raise unauthorized("Invalid access token.")

    user_id = payload.get("sub")
    user_role = payload.get("role")

    if not isinstance(user_id, str) or not user_id.strip():
        raise unauthorized("Invalid user identity in access token.")

    if not isinstance(user_role, str):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User does not have a supported application role.",
        )

    if user_role not in SUPPORTED_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User does not have a supported application role.",
        )

    return {
        "user_id": user_id,
        "role": user_role,
    }
