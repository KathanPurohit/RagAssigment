import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from retrival.hybrid_search import hybrid_search
from graph.state import GraphState
from qdrant_client import QdrantClient

# Load variables from .env file
load_dotenv()

# Global or injected client for Qdrant using environment variables
qdrant_url = os.getenv("QDRANT_URL", ":memory:")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

def rewrite_node(state: GraphState) -> dict:
    print("---NODE: REWRITE---")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    
    raw_question = state.get("raw_question")
    attempt = state.get("attempt_counter", 0)
    
    if attempt == 0:
        rewritten = raw_question
    else:
        # Refine the question on subsequent attempts
        prompt = f"Rewrite the following question to be more specific and queryable based on failed retrieval: {raw_question}"
        response = llm.invoke([HumanMessage(content=prompt)])
        rewritten = response.content
        
    return {"rewritten_question": rewritten}

def retrieve_node(state: GraphState) -> dict:
    print("---NODE: RETRIEVE---")
    question = state["rewritten_question"]
    tenant_id = state["tenant_id"]
    collection_name = state["collection_name"]
    
    # Retrieve documents using hybrid search
    docs = hybrid_search(question, tenant_id, collection_name, qdrant_client, limit=5)
    return {"retrieved_documents": docs}

class Grade(BaseModel):
    binary_score: str = Field(description="Relevance score 'yes' or 'no'")

def grade_node(state: GraphState) -> dict:
    print("---NODE: GRADE---")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    structured_llm_grader = llm.with_structured_output(Grade)
    
    question = state["rewritten_question"]
    docs = state.get("retrieved_documents", [])
    
    if not docs:
        return {"grade": "weak"}
        
    # Combine context to grade relevance
    context = "\n\n".join([doc["text"] for doc in docs if doc.get("text")])
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a grader assessing relevance of a retrieved document to a user question. "
                       "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. "
                       "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ]
    )
    
    chain = prompt | structured_llm_grader
    res = chain.invoke({"question": question, "document": context})
    
    if res.binary_score.lower() == "yes":
        return {"grade": "strong"}
    else:
        return {"grade": "weak"}

def generate_node(state: GraphState) -> dict:
    print("---NODE: GENERATE---")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    question = state["rewritten_question"]
    docs = state.get("retrieved_documents", [])
    
    context = "\n\n".join([doc["text"] for doc in docs if doc.get("text")])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an internal HR Policy Chatbot. Answer using ONLY the provided context. "
                   "If you do not know the answer based on the context, say so gracefully. "
                   "Cite each fact with the relevant context."),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}")
    ])
    
    chain = prompt | llm
    res = chain.invoke({"context": context, "question": question})
    
    return {
        "final_answer": res.content,
        "messages": [AIMessage(content=res.content)]
    }
