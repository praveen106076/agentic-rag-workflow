
from prometheus_client import Counter, Histogram, Gauge


# HTTP request metrics

HTTP_REQUESTS_TOTAL = Counter(
    "agentic_rag_http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "agentic_rag_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)

ACTIVE_REQUESTS = Gauge(
    "agentic_rag_active_requests",
    "Number of HTTP requests currently being processed",
)


# Agent workflow metrics

AGENT_EXECUTIONS_TOTAL = Counter(
    "agentic_rag_agent_executions_total",
    "Total number of Agentic RAG executions",
    ["status"],
)

AGENT_EXECUTION_DURATION = Histogram(
    "agentic_rag_agent_execution_duration_seconds",
    "Agent execution duration in seconds",
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
)

RETRIEVAL_RESULTS_TOTAL = Counter(
    "agentic_rag_retrieval_results_total",
    "Total number of documents returned by retrieval",
)


# LLM observability metrics

LLM_CALLS_TOTAL = Counter(
    "agentic_rag_llm_calls_total",
    "Total number of LLM calls",
    ["model", "operation", "status"],
)

LLM_CALL_DURATION = Histogram(
    "agentic_rag_llm_call_duration_seconds",
    "LLM call duration in seconds",
    ["model", "operation"],
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
)

LLM_TOKENS_TOTAL = Counter(
    "agentic_rag_llm_tokens_total",
    "Total number of tokens consumed by LLM calls",
    ["model", "token_type"],
)


# MCP observability metrics

MCP_TOOL_CALLS_TOTAL = Counter(
    "agentic_rag_mcp_tool_calls_total",
    "Total number of MCP tool calls",
    ["tool_name", "status"],
)

MCP_TOOL_CALL_DURATION = Histogram(
    "agentic_rag_mcp_tool_call_duration_seconds",
    "MCP tool execution duration in seconds",
    ["tool_name"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
