from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional
import os
import shutil
from graph.graph import build_graph
from ingestion.ingest import ingest_file
from qdrant_client import QdrantClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(
    title="HR Policy Chatbot API",
    description="API for querying the multi-tenant HR Policy Chatbot.",
    version="1.0.0"
)

# Initialize the LangGraph app
chatbot_graph = build_graph()

# Initialize Qdrant Client
qdrant_url = os.getenv("QDRANT_URL", ":memory:")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

# Create uploads directory if it doesn't exist
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class ChatRequest(BaseModel):
    query: str
    tenant_id: str
    collection_name: Optional[str] = "hr_policies"

class ChatResponse(BaseModel):
    answer: str
    tenant_id: str

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    message: str
    tenant_id: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the HR Policy Chatbot API."}

@app.post("/chat", response_model=ChatResponse)
def chat_with_bot(request: ChatRequest):
    try:
        # Prepare the initial state
        initial_state = {
            "raw_question": request.query,
            "tenant_id": request.tenant_id,
            "collection_name": request.collection_name,
            "attempt_counter": 0,
            "messages": []
        }
        
        # Invoke the LangGraph pipeline
        result = chatbot_graph.invoke(initial_state)
        
        # Extract the final answer
        final_answer = result.get("final_answer", "I could not generate an answer.")
        
        return ChatResponse(
            answer=final_answer,
            tenant_id=request.tenant_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...), tenant_id: str = "subsidiary-a", collection_name: str = "hr_policies"):
    """
    Upload and ingest a document (PDF, DOCX, or Markdown) into Qdrant.
    Supports multi-tenancy with tenant_id parameter.
    """
    try:
        # Validate file type
        allowed_extensions = {".pdf", ".docx", ".doc", ".md"}
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_ext}. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save file to uploads directory
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Ingest file to Qdrant
        ingest_result = ingest_file(file_path, tenant_id, collection_name, qdrant_client)
        
        return UploadResponse(
            document_id=ingest_result["document_id"],
            filename=file.filename,
            message=f"Successfully ingested {file.filename} into {collection_name} for tenant {tenant_id}. {ingest_result['chunks']} chunks processed.",
            tenant_id=tenant_id
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run the server locally
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
