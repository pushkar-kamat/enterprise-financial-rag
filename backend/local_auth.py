"""Local-only authentication for the original enterprise UI; no email service."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
import os
import re
import secrets

import jwt
from pwdlib import PasswordHash
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import ForeignKey, String, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from backend.models import Base, User, UserRole
from backend.db import get_db

ROOT = Path(__file__).resolve().parents[1] / "data" / "northstar_full_local"
ISSUER = "northstar-local"
AUDIENCE = "northstar-local-ui"
hasher = PasswordHash.recommended()
DUMMY_HASH = hasher.hash(secrets.token_urlsafe(24))
bearer = HTTPBearer(auto_error=False)
router = APIRouter(prefix="/api/local-auth", tags=["Local authentication"])


class LocalCredential(Base):
    __tablename__ = "local_credentials"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)


def secret() -> str:
    # No default, no embedded secret. Created once by the local launcher.
    value = (ROOT / "jwt-secret").read_text().strip()
    if len(value) < 43:
        raise RuntimeError("Invalid local JWT secret.")
    return value


def invalid():
    return HTTPException(401, "Invalid credentials or expired session.",
                         headers={"WWW-Authenticate": "Bearer"})


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=128)


class Signup(Login):
    name: str = Field(min_length=1, max_length=255)


def normalized(email):
    email = email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(400, "Enter a valid email address.")
    return email


def create_user(db, name, email, password, *, admin=False):
    email = normalized(email)
    name = name.strip()
    if not name or not 8 <= len(password) <= 128 or not all(re.search(p, password) for p in
            (r"[A-Z]", r"[a-z]", r"[0-9]", r"[^A-Za-z0-9]")):
        raise HTTPException(400, "Name and password requirements not met.")
    user = User(auth_subject="local:" + uuid4().hex, email=email, name=name,
                role=UserRole.ADMIN.value if admin else UserRole.USER.value)
    try:
        db.add(user)
        db.flush()
        db.add(LocalCredential(user_id=user.id, password_hash=hasher.hash(password)))
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Account already exists.") from None
    return user


def issue(user):
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub":user.auth_subject, "iss":ISSUER, "aud":AUDIENCE,
                       "iat":now, "exp":now + timedelta(hours=8)}, secret(), algorithm="HS256")


def require_local_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                       db: Session = Depends(get_db)):
    if credentials is None:
        raise invalid()
    try:
        claims = jwt.decode(credentials.credentials, secret(), algorithms=["HS256"],
                            issuer=ISSUER, audience=AUDIENCE,
                            options={"require":["sub","iss","aud","iat","exp"]})
    except jwt.InvalidTokenError:
        raise invalid() from None
    user = db.scalar(select(User).where(User.auth_subject == claims["sub"]))
    if user is None or db.get(LocalCredential, user.id) is None:
        raise invalid()
    if not user.is_active:
        raise HTTPException(403, "User account is inactive.")
    return user


def require_local_admin(user: User = Depends(require_local_user)):
    if user.role != UserRole.ADMIN.value:
        raise HTTPException(403, "Administrator access required.")
    return user


@router.post("/signup", status_code=201)
def signup(body: Signup, db: Session = Depends(get_db)):
    user = create_user(db, body.name, body.email, body.password)
    return {"email":user.email, "verified":False}


@router.post("/login")
def login(body: Login, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    credential = db.get(LocalCredential, user.id) if user else None
    valid = hasher.verify(body.password, credential.password_hash if credential else DUMMY_HASH)
    if not user or not credential or not valid:
        raise invalid()
    if not user.is_active:
        raise HTTPException(403, "User account is inactive.")
    return {"access_token":issue(user), "email":user.email, "name":user.name}
