import hashlib
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance,
    SparseVectorParams,
    SparseVector,
)

from ingestion.loader import load_document
from ingestion.splitter import split_documents
from ingestion.embeder import (
    get_dense_embeddings,
    get_sparse_embeddings,
)


def ingest_file(
    file_path: str,
    tenant_id: str,
    collection_name: str,
    qdrant_client: QdrantClient,
):
    # -------------------------
    # Load document
    # -------------------------

    docs = load_document(file_path)

    chunks = split_documents(docs)

    texts = [chunk.page_content for chunk in chunks]

    if len(texts) == 0:
        raise Exception("No text extracted from document.")

    # -------------------------
    # Detect embedding dimension
    # -------------------------

    sample_embedding = get_dense_embeddings([texts[0]])[0]

    embedding_dim = len(sample_embedding)

    print(f"Embedding dimension = {embedding_dim}")

    # -------------------------
    # Recreate collection
    # -------------------------

    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()
        },
    )
    
    # Create payload index on tenant_id for filtering (handle gracefully if it fails)
    try:
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="tenant_id",
            field_schema="keyword",
        )
    except Exception as e:
        print(f"Index creation note: {e}")

    # -------------------------
    # Batch embeddings
    # -------------------------

    dense_embeddings = get_dense_embeddings(
        texts,
        batch_size=100,
    )

    sparse_embeddings = get_sparse_embeddings(
        texts,
        batch_size=100,
    )

    # -------------------------
    # Stable document id
    # -------------------------

    document_id = hashlib.sha256(
        file_path.encode()
    ).hexdigest()

    points: List[PointStruct] = []

    for i, (
        chunk,
        dense,
        sparse,
    ) in enumerate(
        zip(
            chunks,
            dense_embeddings,
            sparse_embeddings,
        )
    ):

        point_id = hashlib.sha256(
            (
                tenant_id
                + document_id
                + str(i)
            ).encode()
        ).hexdigest()
        
        # Convert hex string to unsigned integer for valid Qdrant point ID
        point_id = int(point_id[:16], 16)  # Use first 16 hex chars to get a valid int64

        payload = {
            "text": chunk.page_content,
            "document_id": document_id,
            "tenant_id": tenant_id,
            "chunk_index": i,
        }

        point = PointStruct(
            id=point_id,
            vector={
                "dense": dense,
                "sparse": SparseVector(
                    indices=sparse["indices"],
                    values=sparse["values"],
                ),
            },
            payload=payload,
        )

        points.append(point)

    # -------------------------
    # Batch upsert
    # -------------------------

    batch_size = 100

    for i in range(
        0,
        len(points),
        batch_size,
    ):

        qdrant_client.upsert(
            collection_name=collection_name,
            points=points[
                i : i + batch_size
            ],
        )

    print(
        f"Successfully ingested {len(points)} chunks"
    )

    return {
        "document_id": document_id,
        "chunks": len(points),
        "tenant_id": tenant_id,
        "collection": collection_name,
    }