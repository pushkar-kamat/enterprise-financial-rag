
from pathlib import Path

from financial_rag.ingestion.ingest import ingest_document
from financial_rag.vectorstore.qdrant import (
    COLLECTION_NAME,
    delete_document_vectors,
    qdrant_client,
)

DATA_DIR = Path("data/raw/docx")

DOCUMENTS = [
    (1, "01_Credit_Risk_Policy_CRP-001_v2.0.docx"),
    (2, "02_Credit_Exception_Procedure_CEP-006_v1.3.docx"),
    (3, "03_Credit_Delegated_Authority_Schedule_CDAS-007_v2.1.docx"),
    (4, "04_Loan_Origination_Policy_LOP-002_v2.3.docx"),
]


def main():
    total_chunks = 0

    try:
        for document_id, filename in DOCUMENTS:
            file_path = DATA_DIR / filename

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            print(f"\nIngesting: {filename}")

            # Remove previous vectors for this document.
            delete_document_vectors(document_id)

            result = ingest_document(
                file_path=file_path,
                document_id=document_id,
            )

            total_chunks += result["chunk_count"]

            print(f"Chunks created: {result['chunk_count']}")

        count = qdrant_client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        print("\nINGESTION COMPLETE")
        print(f"Documents: {len(DOCUMENTS)}")
        print(f"Chunks created this run: {total_chunks}")
        print(f"Total Qdrant points: {count}")

    finally:
        qdrant_client.close()


if __name__ == "__main__":
    main()
