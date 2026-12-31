"""Add the grant table only. Existing documents are not automatically granted."""
from backend.db import get_db
from backend.document_acl import DocumentAccessGrant


def main():
    session_generator = get_db()
    db = next(session_generator)
    try:
        DocumentAccessGrant.__table__.create(bind=db.get_bind(), checkfirst=True)
        print("DOCUMENT ACCESS GRANT TABLE READY")
        print("No existing grants or documents were changed.")
    finally:
        session_generator.close()


if __name__ == "__main__":
    main()
