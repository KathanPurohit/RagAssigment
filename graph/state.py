from typing import TypedDict, List, Annotated
import operator
from langchain_core.messages import BaseMessage

class GraphState(TypedDict):
    """
    State for the LangGraph chat pipeline.
    """
    raw_question: str
    rewritten_question: str
    retrieved_documents: List[dict]
    grade: str
    attempt_counter: int
    tenant_id: str
    collection_name: str
    messages: Annotated[List[BaseMessage], operator.add]
    final_answer: str
