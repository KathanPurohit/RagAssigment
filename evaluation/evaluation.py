import os
import json
from dotenv import load_dotenv
from retrival.hybrid_search import hybrid_search
from graph.graph import build_graph
from qdrant_client import QdrantClient

# Load variables from .env file
load_dotenv()

def export_graph_png(output_path: str = "graph_architecture.png"):
    """
    Exports the LangGraph compiled graph to a PNG using Mermaid.
    """
    app = build_graph()
    try:
        png_image = app.get_graph().draw_mermaid_png()
        with open(output_path, "wb") as f:
            f.write(png_image)
        print(f"Graph architecture exported to {output_path}")
    except Exception as e:
        print(f"Failed to generate PNG (may require extra dependencies): {e}")

def evaluate_recall_at_k(golden_set_path: str, k: int = 5):
    """
    Measures recall@k using the golden set.
    """
    with open(golden_set_path, "r") as f:
        golden_set = json.load(f)
        
    # Configure Qdrant Client to use env variables
    qdrant_url = os.getenv("QDRANT_URL", ":memory:")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    
    tenant_id = "subsidiary-a"
    collection_name = "hr_policies"
    
    hits = 0
    total = len(golden_set)
    
    for item in golden_set:
        question = item["question"]
        expected_doc_id = item["expected_doc_id"]
        
        try:
            results = hybrid_search(question, tenant_id, collection_name, client, limit=k)
            # Assuming the expected_doc_id maps to 'document_id' in our payload
            retrieved_doc_ids = [res.get("metadata", {}).get("document_id") for res in results]
            
            if expected_doc_id in retrieved_doc_ids:
                hits += 1
        except Exception as e:
            # Catch exceptions when collection doesn't exist during dry-run testing
            print(f"Error during retrieval for '{question}': {e}")
            
    recall = hits / total if total > 0 else 0
    print(f"Recall@{k}: {recall:.2f} ({hits}/{total})")
    return recall

if __name__ == "__main__":
    # 1. Export graph PNG
    export_graph_png()
    
    # 2. Evaluate Recall@k
    evaluate_recall_at_k("evaluation/golden_set.json", k=5)
