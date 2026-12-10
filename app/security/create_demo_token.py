
import os
import sys
import jwt

from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from app.retrieval.vector_store import SUPPORTED_ROLES


load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_ISSUER = os.getenv("JWT_ISSUER", "agentic-rag-training")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "agentic-rag-api")


def create_demo_token(role: str) -> str:
    if not JWT_SECRET:
        raise ValueError("JWT_SECRET is missing from .env")

    if role not in SUPPORTED_ROLES:
        raise ValueError(
            f"Unsupported role. Allowed roles: {SUPPORTED_ROLES}"
        )

    now = datetime.now(timezone.utc)

    payload = {
        "sub": "local-demo-user",
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=15),
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: python -m app.security.create_demo_token "
            "<role>"
        )
        sys.exit(1)

    try:
        token = create_demo_token(sys.argv[1])
        print("\nDemo access token:\n")
        print(token)
        print("\nToken expires in 15 minutes.")

    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
