"""Deny-by-default per-user document grants (separate from admin RBAC)."""
from datetime import datetime
import json

from sqlalchemy import DateTime, ForeignKey, Integer, select
from sqlalchemy.orm import Mapped, mapped_column, Session
from backend.models import Base, Document, User, utc_now


class DocumentAccessGrant(Base):
    __tablename__ = "document_access_grants"
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, index=True)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


def permitted_document_ids(db: Session, user_id: int) -> set[int]:
    # No implicit document grant, even for an admin. Failed/unregistered/deleted docs excluded.
    stmt = (
        select(Document.id)
        .join(DocumentAccessGrant, DocumentAccessGrant.document_id == Document.id)
        .join(User, User.id == DocumentAccessGrant.user_id)
        .where(DocumentAccessGrant.user_id == user_id,
               User.is_active.is_(True), Document.status == "ready")
    )
    return set(db.scalars(stmt).all())


def provenance(document_ids: set[int] | list[int]) -> str:
    return json.dumps({"schema": "document_acl_v1", "document_ids": sorted(set(document_ids))})


def visible_message(message, permitted: set[int]) -> bool:
    if message.role == "user":
        return True
    if message.role != "assistant":
        return False
    # Legacy assistant answers cannot establish provenance; withhold, never delete.
    try:
        data = json.loads(message.sources or "")
        ids = data["document_ids"]
        return (data["schema"] == "document_acl_v1" and isinstance(ids, list)
                and all(type(i) is int and i > 0 for i in ids)
                and set(ids).issubset(permitted))
    except (ValueError, TypeError, KeyError):
        return False
