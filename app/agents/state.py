
from typing import TypedDict, Any


class AgentState(TypedDict, total=False):
    # Request and identity
    question: str
    search_query: str
    user_role: str

    # Intent routing
    intent: str
    intent_reason: str

    # RAG retrieval
    retrieved_documents: list[dict[str, Any]]
    is_relevant: bool
    grade_reason: str
    retrieval_attempts: int

    # MCP execution
    tool_result: str

    # Combined workflow
    rag_answer: str
    rag_status: str

    # Final response
    final_answer: str
    cited_chunk_ids: list[str]
    generation_error: str

    # Verification
    is_answer_supported: bool
    verification_reason: str
    unsupported_claims: list[str]

    # Workflow status
    status: str
    error: str
