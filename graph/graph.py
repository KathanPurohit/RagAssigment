from langgraph.graph import StateGraph, END
from graph.state import GraphState
from graph.nodes import rewrite_node, retrieve_node, grade_node, generate_node

def route_after_grade(state: GraphState):
    print("---ROUTE AFTER GRADE---")
    grade = state.get("grade")
    attempt = state.get("attempt_counter", 0)
    
    if grade == "strong":
        return "generate"
    elif attempt >= 2:
        print("---MAX ATTEMPTS REACHED, FORCING GENERATE---")
        return "generate" 
    else:
        return "rewrite"

def increment_attempt(state: GraphState):
    return {"attempt_counter": state.get("attempt_counter", 0) + 1}

def build_graph():
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("increment", increment_attempt)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("generate", generate_node)
    
    # Add edges
    workflow.set_entry_point("rewrite")
    workflow.add_edge("rewrite", "increment")
    workflow.add_edge("increment", "retrieve")
    workflow.add_edge("retrieve", "grade")
    
    # Conditional edge after grade
    workflow.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite"
        }
    )
    
    workflow.add_edge("generate", END)
    
    app = workflow.compile()
    return app
