"""Administrative grant management; admin status alone does not grant document reading."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import select
from backend.auth import require_admin
from backend.db import get_db
from backend.models import AuditLog, Document, User
from backend.document_acl import DocumentAccessGrant

router = APIRouter(prefix="/api/admin/document-access", tags=["Document access"])


@router.get("/{document_id}")
def list_grants(document_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    if db.get(Document, document_id) is None:
        raise HTTPException(404, "Document not found.")
    grants = db.scalars(select(DocumentAccessGrant).where(
        DocumentAccessGrant.document_id == document_id)).all()
    return {"document_id": document_id, "user_ids": sorted(g.user_id for g in grants)}


@router.post("/{document_id}/users/{user_id}")
def grant(document_id: int, user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    doc, user = db.get(Document, document_id), db.get(User, user_id)
    if doc is None or doc.status != "ready" or user is None or not user.is_active:
        raise HTTPException(404, "Ready document or active user not found.")
    if db.get(DocumentAccessGrant, (document_id, user_id)) is None:
        db.add(DocumentAccessGrant(document_id=document_id, user_id=user_id))
        db.add(AuditLog(user_id=admin.id, action="document.access.grant",
                        resource_type="document_user", resource_id=f"{document_id}:{user_id}"))
        db.commit()
    return {"status": "granted", "document_id": document_id, "user_id": user_id}


@router.delete("/{document_id}/users/{user_id}")
def revoke(document_id: int, user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    existing = db.get(DocumentAccessGrant, (document_id, user_id))
    if existing is not None:
        db.delete(existing)
        db.add(AuditLog(user_id=admin.id, action="document.access.revoke",
                        resource_type="document_user", resource_id=f"{document_id}:{user_id}"))
        db.commit()
    return {"status": "revoked", "document_id": document_id, "user_id": user_id}
