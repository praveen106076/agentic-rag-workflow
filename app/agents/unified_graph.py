
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.nodes import (
    validate_request,
    classify_intent,
    run_rag_node,
    run_tool_node,
    run_combined_node,
    out_of_scope_node,
)


def decide_route(state: AgentState) -> str:
    intent = state.get("intent", "out_of_scope")

    if intent in {"rag", "tool", "both", "out_of_scope"}:
        return intent

    return "out_of_scope"


def build_unified_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("validate", validate_request)
    workflow.add_node("classify", classify_intent)
    workflow.add_node("rag", run_rag_node)
    workflow.add_node("tool", run_tool_node)
    workflow.add_node("both", run_combined_node)
    workflow.add_node("out_of_scope", out_of_scope_node)

    workflow.add_edge(START, "validate")
    workflow.add_edge("validate", "classify")

    workflow.add_conditional_edges(
        "classify",
        decide_route,
        {
            "rag": "rag",
            "tool": "tool",
            "both": "both",
            "out_of_scope": "out_of_scope",
        },
    )

    workflow.add_edge("rag", END)
    workflow.add_edge("tool", END)
    workflow.add_edge("both", END)
    workflow.add_edge("out_of_scope", END)

    return workflow.compile()


unified_agent_graph = build_unified_agent_graph()
