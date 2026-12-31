"""Run original Northstar application using a separate local database and vector store.

  uv run python -m backend.local_full --init-admin
  uv run python -m backend.local_full
"""
import argparse
import getpass
import os
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parents[1] / "data" / "northstar_full_local"


def configure():
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = ROOT / "jwt-secret"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(48))
    except FileExistsError:
        pass
    os.environ.update(
        NORTHSTAR_FULL_LOCAL="1",
        DATABASE_URL="sqlite:///" + str(ROOT / "northstar.db"),
        COGNITO_ISSUER="http://invalid.local", COGNITO_CLIENT_ID="local-mode",
        S3_BUCKET_NAME="unused-local-mode", QDRANT_URL="http://localhost:6333",
        QDRANT_API_KEY="local-mode", FINANCIAL_RAG_GUARDED_MODE="1",
    )


def initialize():
    from backend.models import Base
    from backend.db import engine
    from backend import document_acl, local_auth  # register both tables
    Base.metadata.create_all(engine)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-admin", action="store_true")
    args=parser.parse_args()
    configure()
    initialize()
    if args.init_admin:
        from backend.db import SessionLocal
        from backend.local_auth import create_user
        from backend.models import User
        from sqlalchemy import select
        from fastapi import HTTPException
        with SessionLocal() as db:
            if db.scalar(select(User).where(User.role == "admin")):
                raise SystemExit("An administrator already exists. No changes.")
            email=input("Local admin email: ").strip()
            password=getpass.getpass("Password (8+ chars, upper/lower/digit/symbol): ")
            if password != getpass.getpass("Confirm password: "):
                raise SystemExit("Passwords do not match.")
            try:
                create_user(db, "Local Administrator", email, password, admin=True)
            except HTTPException as exc:
                raise SystemExit(str(exc.detail)) from None
        print("Local administrator created. No AWS or LLM calls.")
        return
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from backend.main import app
    from backend.auth import require_authenticated_user, require_admin
    from backend.local_auth import router, require_local_user, require_local_admin

    app.include_router(router)
    from backend.local_conversations import router as conversations_router
    app.include_router(conversations_router)
    app.dependency_overrides[require_authenticated_user] = require_local_user
    app.dependency_overrides[require_admin] = require_local_admin
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.client is None or request.client.host not in {"127.0.0.1","::1"}:
            return JSONResponse({"detail":"Loopback only."},status_code=403)
        origin=request.headers.get("origin")
        if origin is not None and origin not in {"http://127.0.0.1:5173","http://localhost:5173"}:
            return JSONResponse({"detail":"Origin not allowed."},status_code=403)
        return await call_next(request)

    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, proxy_headers=False)


if __name__ == "__main__":
    main()
