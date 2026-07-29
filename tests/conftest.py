from datetime import datetime, timedelta, timezone

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa


@pytest.fixture(scope="session")
def rsa_keys() -> tuple[str, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_pem, public_pem


@pytest.fixture
def make_token(rsa_keys):
    private_pem, _ = rsa_keys

    def factory(
        *,
        subject: str = "usuario",
        issuer: str = "spring-security-jwt",
        expires_delta: timedelta = timedelta(minutes=15),
        algorithm: str = "RS256",
        key: str | None = None,
    ) -> str:
        now = datetime.now(timezone.utc)
        return jwt.encode(
            {
                "sub": subject,
                "iss": issuer,
                "iat": now,
                "exp": now + expires_delta,
            },
            key or private_pem,
            algorithm=algorithm,
        )

    return factory
