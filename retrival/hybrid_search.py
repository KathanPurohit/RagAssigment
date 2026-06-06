from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Prefetch, FusionQuery

# Import embedders to generate query vectors
from ingestion.embeder import get_dense_embeddings, get_sparse_embeddings

def hybrid_search(query_text: str, tenant_id: str, collection_name: str, qdrant_client: QdrantClient, limit: int = 5):
    """
    Executes a hybrid search (dense + sparse) on Qdrant, fusing results via RRF.
    Mandatory filter on tenant_id ensures isolation between subsidiaries.
    """
    # 1. Obtain dense and sparse vectors for the query
    dense_vector = get_dense_embeddings([query_text], batch_size=1)[0]
    sparse_vector_data = get_sparse_embeddings([query_text], batch_size=1)[0]

    # 2. Define the mandatory filter for tenant_id
    tenant_filter = Filter(
        must=[
            FieldCondition(
                key="tenant_id",
                match=MatchValue(value=tenant_id)
            )
        ]
    )

    # 3. Perform prefetch for both dense and sparse, and use RRF for fusion
    results = qdrant_client.query_points(
        collection_name=collection_name,
        prefetch=[
            # Dense search prefetch
            Prefetch(
                query=dense_vector,
                using="dense",
                filter=tenant_filter,
                limit=limit * 2 # Fetch more candidates for better fusion
            ),
            # Sparse search prefetch
            Prefetch(
                query={
                    "indices": sparse_vector_data["indices"],
                    "values": sparse_vector_data["values"]
                },
                using="sparse",
                filter=tenant_filter,
                limit=limit * 2
            )
        ],
        query=FusionQuery(fusion="rrf"),
        limit=limit
    )

    # 4. Format and return results with payload
    formatted_results = []
    for point in results.points:
        formatted_results.append({
            "id": point.id,
            "score": point.score,
            "text": point.payload.get("text"),
            "metadata": point.payload.get("metadata", {}),
            "tenant_id": point.payload.get("tenant_id")
        })
        
    return formatted_results
