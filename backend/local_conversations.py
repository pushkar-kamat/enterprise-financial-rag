"""Persistence for the original UI's rename, pin and delete controls in local mode."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.db import get_db
from backend.local_auth import require_local_user
from backend.models import Conversation, User, utc_now

router = APIRouter(prefix="/api/local-conversations", tags=["Local conversations"])

class Update(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = Field(default=None, min_length=1, max_length=255)
    is_pinned: bool | None = None

def owned(db, uid, cid):
    item = db.scalar(select(Conversation).where(Conversation.id == cid, Conversation.user_id == uid))
    if item is None:
        raise HTTPException(404, "Conversation not found.")
    return item

@router.patch("/{cid}")
def update(cid: int, body: Update, user: User = Depends(require_local_user), db: Session = Depends(get_db)):
    item = owned(db, user.id, cid)
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise HTTPException(400, "Title cannot be empty.")
        item.title = title
    if body.is_pinned is not None:
        item.is_pinned = body.is_pinned
    item.updated_at = utc_now()
    db.commit()
    return {"id":item.id,"title":item.title,"is_pinned":item.is_pinned}

@router.delete("/{cid}")
def delete(cid: int, user: User = Depends(require_local_user), db: Session = Depends(get_db)):
    item = owned(db, user.id, cid)
    db.delete(item)
    db.commit()
    return {"status":"deleted"}
