from pathlib import Path

from financial_rag.ingestion.ingest import ingest_document
from financial_rag.vectorstore.qdrant import (
    COLLECTION_NAME,
    COLLECTION_V2_NAME,
    delete_document_vectors,
    ensure_collection,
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
    try:
        ensure_collection(COLLECTION_V2_NAME)

        total_chunks = 0

        for document_id, filename in DOCUMENTS:
            file_path = DATA_DIR / filename

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            print(f"\nIngesting: {filename}")

            # Delete only from V2, never from the baseline.
            delete_document_vectors(
                document_id,
                collection_name=COLLECTION_V2_NAME,
            )

            result = ingest_document(
                file_path=file_path,
                document_id=document_id,
                collection_name=COLLECTION_V2_NAME,
            )

            total_chunks += result["chunk_count"]

            print(f"Chunks created: {result['chunk_count']}")

        v2_count = qdrant_client.count(
            collection_name=COLLECTION_V2_NAME,
            exact=True,
        ).count

        baseline_count = qdrant_client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

        print("\nV2 INGESTION COMPLETE")
        print(f"Chunks created: {total_chunks}")
        print(f"V2 points: {v2_count}")
        print(f"Baseline points: {baseline_count}")

        if v2_count != 281:
            raise RuntimeError(
                f"Expected 281 V2 points, found {v2_count}."
            )

        if baseline_count != 279:
            raise RuntimeError(
                f"Baseline changed unexpectedly: {baseline_count}."
            )

        print("\nPASS: Both collections verified.")

    finally:
        qdrant_client.close()


if __name__ == "__main__":
    main()