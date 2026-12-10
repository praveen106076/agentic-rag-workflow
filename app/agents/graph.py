
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.nodes import (
    validate_request,
    retrieve_node,
    grade_documents,
    retry_retrieval,
    generate_answer,
    verify_answer,
    fallback_answer,
    MAX_RETRIEVAL_ATTEMPTS,
)


def decide_after_grading(state: AgentState) -> str:
    if state.get("is_relevant", False):
        return "generate"

    attempts = state.get("retrieval_attempts", 0)

    if attempts < MAX_RETRIEVAL_ATTEMPTS:
        return "retry"

    return "fallback"


def decide_after_verification(state: AgentState) -> str:
    if state.get("is_answer_supported") is True:
        return "success"

    return "fallback"


def mark_success(state: AgentState) -> dict:
    return {
        "status": "success",
    }


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("validate", validate_request)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_documents)
    workflow.add_node("retry", retry_retrieval)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("verify", verify_answer)
    workflow.add_node("success", mark_success)
    workflow.add_node("fallback", fallback_answer)

    workflow.add_edge(START, "validate")
    workflow.add_edge("validate", "retrieve")
    workflow.add_edge("retrieve", "grade")

    workflow.add_conditional_edges(
        "grade",
        decide_after_grading,
        {
            "generate": "generate",
            "retry": "retry",
            "fallback": "fallback",
        },
    )

    workflow.add_edge("retry", "retrieve")
    workflow.add_edge("generate", "verify")

    workflow.add_conditional_edges(
        "verify",
        decide_after_verification,
        {
            "success": "success",
            "fallback": "fallback",
        },
    )

    workflow.add_edge("success", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


agent_graph = build_agent_graph()
