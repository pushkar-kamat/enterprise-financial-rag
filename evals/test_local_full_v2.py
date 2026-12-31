"""Isolated SQLite/auth regression checks (no real database, AWS, vectors or LLM)."""
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

os.environ.update(DATABASE_URL="sqlite:///:memory:", QDRANT_URL="unused", QDRANT_API_KEY="unused",
                  COGNITO_ISSUER="unused", COGNITO_CLIENT_ID="unused", S3_BUCKET_NAME="unused")
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from backend import local_auth as auth
from backend.models import Base, Document, User
from backend.document_acl import DocumentAccessGrant, permitted_document_ids, visible_message, provenance


class Tests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        @event.listens_for(self.engine, "connect")
        def fk(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.secret = patch.object(auth, "secret", return_value="test-key-" * 8)
        self.secret.start()
        self.admin = auth.create_user(self.db, "Admin", "admin@example.test", "Strong!123", admin=True)
        self.user = auth.create_user(self.db, "User", "user@example.test", "Strong!123")
    def tearDown(self):
        self.secret.stop()
        self.db.close()
        self.engine.dispose()
    def credentials(self,user):
        return HTTPAuthorizationCredentials(scheme="Bearer",credentials=auth.issue(user))
    def test_login_and_roles(self):
        r=auth.login(auth.Login(email=self.user.email,password="Strong!123"),self.db)
        self.assertEqual(auth.require_local_user(HTTPAuthorizationCredentials(
            scheme="Bearer",credentials=r["access_token"]), self.db).id,self.user.id)
        with self.assertRaises(HTTPException) as e:
            auth.require_local_admin(self.user)
        self.assertEqual(e.exception.status_code,403)
        self.assertEqual(auth.require_local_admin(self.admin).id,self.admin.id)
    def test_wrong_credentials(self):
        for email,password in ((self.user.email,"bad"),("absent@example.test","bad")):
            with self.assertRaises(HTTPException):
                auth.login(auth.Login(email=email,password=password),self.db)
    def test_invalid_and_inactive(self):
        with self.assertRaises(HTTPException):
            auth.require_local_user(HTTPAuthorizationCredentials(scheme="Bearer",credentials="fake"),self.db)
        token=self.credentials(self.user)
        self.user.is_active=False
        self.db.commit()
        with self.assertRaises(HTTPException) as e:
            auth.require_local_user(token,self.db)
        self.assertEqual(e.exception.status_code,403)
    def test_acl_denial_grant_revoke(self):
        doc=Document(filename="fixture.docx",storage_key="documents/fixture",status="ready",uploaded_by=self.admin.id)
        self.db.add(doc); self.db.commit()
        self.assertEqual(permitted_document_ids(self.db,self.admin.id),set())
        self.assertEqual(permitted_document_ids(self.db,self.user.id),set())
        grant=DocumentAccessGrant(document_id=doc.id,user_id=self.user.id)
        self.db.add(grant); self.db.commit()
        self.assertEqual(permitted_document_ids(self.db,self.user.id),{doc.id})
        self.db.delete(grant); self.db.commit()
        message=SimpleNamespace(role="assistant",sources=provenance([doc.id]))
        self.assertFalse(visible_message(message,permitted_document_ids(self.db,self.user.id)))
    def test_document_ids_not_reused(self):
        doc=Document(filename="a",storage_key="a",status="ready",uploaded_by=self.admin.id)
        self.db.add(doc); self.db.commit(); old=doc.id
        self.db.delete(doc); self.db.commit()
        doc=Document(filename="b",storage_key="b",status="ready",uploaded_by=self.admin.id)
        self.db.add(doc); self.db.commit()
        self.assertGreater(doc.id,old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
