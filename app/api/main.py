
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.agents.unified_graph import unified_agent_graph
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.observability.metrics import (
    ACTIVE_REQUESTS,
    AGENT_EXECUTIONS_TOTAL,
    AGENT_EXECUTION_DURATION,
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION,
    RETRIEVAL_RESULTS_TOTAL,
)
from app.security.auth import get_current_user


class JSONFormatter(logging.Formatter):
    """Format application logs as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        optional_fields = (
            "request_id",
            "trace_id",
            "method",
            "endpoint",
            "status_code",
            "duration_seconds",
            "user_role",
            "workflow_status",
            "retrieved_documents",
            "citation_count",
            "error_type",
        )

        for field in optional_fields:
            value = getattr(record, field, None)
            if value is not None:
                log_entry[field] = value

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())

    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
        force=True,
    )


configure_logging()

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Unified Banking Agentic AI API",
    description=(
        "Secure banking assistant using LangGraph, RAG, MCP tools "
        "and local LLMs."
    ),
    version="2.2.0",
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    trace_id = uuid.uuid4().hex

    request.state.request_id = request_id
    request.state.trace_id = trace_id

    start_time = time.perf_counter()
    method = request.method

    ACTIVE_REQUESTS.inc()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"

        return response

    except Exception:
        logger.exception(
            "Unhandled HTTP exception",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "method": method,
            },
        )
        raise

    finally:
        duration = time.perf_counter() - start_time

        # Use the route template rather than the raw URL to avoid
        # high-cardinality metric labels.
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        HTTP_REQUESTS_TOTAL.labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=method,
            endpoint=endpoint,
        ).observe(duration)

        ACTIVE_REQUESTS.dec()

        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "method": method,
                "endpoint": endpoint,
                "status_code": status_code,
                "duration_seconds": round(duration, 4),
            },
        )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check():
    return HealthResponse(
        status="healthy",
        service="unified-banking-agentic-ai",
    )


@app.get(
    "/metrics",
    tags=["Monitoring"],
    include_in_schema=False,
)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    tags=["Unified Agentic AI"],
)
async def chat(
    request: ChatRequest,
    http_request: Request,
    current_user: dict = Depends(get_current_user),
):
    start_time = time.perf_counter()

    request_id = getattr(
        http_request.state,
        "request_id",
        "unknown",
    )
    trace_id = getattr(
        http_request.state,
        "trace_id",
        "unknown",
    )

    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Question cannot be empty.",
            )

        logger.info(
            "Unified agent execution started",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "user_role": current_user["role"],
            },
        )

        # Pass correlation metadata into LangGraph.
        # This allows downstream graph nodes and callbacks to
        # associate execution events with this HTTP request.
        graph_config = {
            "metadata": {
                "request_id": request_id,
                "trace_id": trace_id,
                "user_role": current_user["role"],
            },
            "configurable": {
                "thread_id": request_id,
            },
        }

        result = await unified_agent_graph.ainvoke(
            {
                "question": question,
                "user_role": current_user["role"],
            },
            config=graph_config,
        )

        workflow_status = result.get(
            "status",
            "insufficient_information",
        )

        answer = result.get("final_answer", "")
        cited_chunk_ids = result.get("cited_chunk_ids", [])
        retrieved_documents = result.get("retrieved_documents", [])

        RETRIEVAL_RESULTS_TOTAL.inc(len(retrieved_documents))

        AGENT_EXECUTIONS_TOTAL.labels(
            status=workflow_status,
        ).inc()

        logger.info(
            "Unified agent execution completed",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "workflow_status": workflow_status,
                "retrieved_documents": len(retrieved_documents),
                "citation_count": len(cited_chunk_ids),
                "user_role": current_user["role"],
            },
        )

        return ChatResponse(
            answer=answer,
            status=workflow_status,
            retrieval_attempts=result.get("retrieval_attempts", 0),
            cited_chunk_ids=cited_chunk_ids,
            user_role=current_user["role"],
        )

    except HTTPException:
        raise

    except (ValueError, PermissionError) as exc:
        AGENT_EXECUTIONS_TOTAL.labels(
            status="rejected",
        ).inc()

        logger.warning(
            "Agent request rejected",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    except Exception as exc:
        AGENT_EXECUTIONS_TOTAL.labels(
            status="error",
        ).inc()

        logger.exception(
            "Unified agent execution failed",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI service is temporarily unavailable.",
        )

    finally:
        duration = time.perf_counter() - start_time

        AGENT_EXECUTION_DURATION.observe(duration)

        logger.info(
            "Agent request duration recorded",
            extra={
                "request_id": request_id,
                "trace_id": trace_id,
                "duration_seconds": round(duration, 4),
            },
        )
