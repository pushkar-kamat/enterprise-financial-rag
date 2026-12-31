from pathlib import Path
import os

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    VectorParams,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
QDRANT_PATH = (PROJECT_ROOT / "data" / "northstar_full_local" / "qdrant"
               if os.getenv("NORTHSTAR_FULL_LOCAL") == "1"
               else PROJECT_ROOT / "data" / "qdrant_local")
COLLECTION_NAME = "financial_policies_bge_large"
COLLECTION_V2_NAME = "financial_policies_bge_large_v2"
VECTOR_SIZE = 1024

QDRANT_PATH.mkdir(parents=True, exist_ok=True)
qdrant_client = QdrantClient(path=str(QDRANT_PATH))


if not qdrant_client.collection_exists(COLLECTION_NAME):
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )
else:
    vectors = qdrant_client.get_collection(COLLECTION_NAME).config.params.vectors
    if (
        not isinstance(vectors, VectorParams)
        or vectors.size != VECTOR_SIZE
        or vectors.distance != Distance.COSINE
    ):
        raise ValueError("Existing collection has incompatible vector settings.")



def ensure_collection(collection_name: str) -> None:
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
    else:
        vectors = qdrant_client.get_collection(collection_name).config.params.vectors

        if (
            not isinstance(vectors, VectorParams)
            or vectors.size != VECTOR_SIZE
            or vectors.distance != Distance.COSINE
        ):
            raise ValueError(
                f"Collection {collection_name} has incompatible vector settings."
            )



def delete_document_vectors(
    document_id: int,
    collection_name: str = COLLECTION_NAME,
) -> None:
    if document_id <= 0:
        raise ValueError("document_id must be a positive integer.")

    qdrant_client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        ),
        wait=True,
    )
