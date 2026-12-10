
import logging
import os
import threading
import time
from functools import lru_cache

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama

from app.agents.schemas import (
    RelevanceResult,
    AnswerResult,
    VerificationResult,
)
from app.observability.metrics import (
    LLM_CALLS_TOTAL,
    LLM_CALL_DURATION,
    LLM_TOKENS_TOTAL,
)


load_dotenv()

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)

OLLAMA_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
)

LLM_MAX_ATTEMPTS = int(
    os.getenv("LLM_MAX_ATTEMPTS", "3")
)

LLM_MAX_TOKENS = int(
    os.getenv("LLM_MAX_TOKENS", "800")
)


if OLLAMA_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "OLLAMA_TIMEOUT_SECONDS must be greater than zero."
    )

if LLM_MAX_ATTEMPTS < 1:
    raise ValueError("LLM_MAX_ATTEMPTS must be at least 1.")

if LLM_MAX_TOKENS < 1:
    raise ValueError("LLM_MAX_TOKENS must be at least 1.")


def extract_token_usage(response) -> dict[str, int]:
    """
    Extract prompt and completion token counts from a LangChain
    LLMResult.

    Ollama/LangChain versions may expose token usage in different
    response fields. Missing usage is treated as unavailable, not zero.
    """

    usage = {}

    llm_output = getattr(response, "llm_output", None) or {}

    token_usage = llm_output.get("token_usage", {})

    if isinstance(token_usage, dict):
        prompt_tokens = (
            token_usage.get("prompt_tokens")
            or token_usage.get("input_tokens")
        )

        completion_tokens = (
            token_usage.get("completion_tokens")
            or token_usage.get("output_tokens")
        )

        if prompt_tokens is not None:
            usage["prompt"] = int(prompt_tokens)

        if completion_tokens is not None:
            usage["completion"] = int(completion_tokens)

    for generation_list in getattr(response, "generations", []):
        for generation in generation_list:
            message = getattr(generation, "message", None)

            if message is None:
                continue

            message_usage = getattr(
                message,
                "usage_metadata",
                None,
            )

            if not isinstance(message_usage, dict):
                continue

            input_tokens = message_usage.get("input_tokens")
            output_tokens = message_usage.get("output_tokens")

            if input_tokens is not None:
                usage["prompt"] = int(input_tokens)

            if output_tokens is not None:
                usage["completion"] = int(output_tokens)

    return usage


class LLMObservabilityCallback(BaseCallbackHandler):
    """
    Collect LLM latency, success/failure and token usage.

    Prometheus labels intentionally use only bounded values.
    Request IDs and trace IDs are retained in logs, not metric labels.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._runs = {}

    @staticmethod
    def _get_operation(tags=None, metadata=None) -> str:
        for tag in tags or []:
            if isinstance(tag, str) and tag.startswith("operation:"):
                return tag.split(":", 1)[1]

        if isinstance(metadata, dict):
            operation = metadata.get("operation")
            if isinstance(operation, str) and operation:
                return operation

        return "unspecified"

    @staticmethod
    def _get_context(metadata=None) -> dict:
        if not isinstance(metadata, dict):
            return {}

        context = {}

        for field in ("request_id", "trace_id"):
            value = metadata.get(field)
            if value is not None:
                context[field] = value

        return context

    def _start_run(
        self,
        run_id,
        tags=None,
        metadata=None,
    ):
        operation = self._get_operation(tags, metadata)
        context = self._get_context(metadata)

        with self._lock:
            self._runs[str(run_id)] = {
                "start_time": time.perf_counter(),
                "operation": operation,
                "context": context,
            }

    def on_llm_start(
        self,
        serialized,
        prompts,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ):
        self._start_run(run_id, tags, metadata)

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ):
        self._start_run(run_id, tags, metadata)

    def on_llm_end(
        self,
        response,
        *,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        run = self._finish_run(run_id)

        if run is None:
            return

        duration = time.perf_counter() - run["start_time"]
        operation = run["operation"]
        context = run["context"]

        LLM_CALLS_TOTAL.labels(
            model=MODEL_NAME,
            operation=operation,
            status="success",
        ).inc()

        LLM_CALL_DURATION.labels(
            model=MODEL_NAME,
            operation=operation,
        ).observe(duration)

        token_usage = extract_token_usage(response)

        for token_type, count in token_usage.items():
            LLM_TOKENS_TOTAL.labels(
                model=MODEL_NAME,
                token_type=token_type,
            ).inc(count)

        logger.info(
            "LLM call completed",
            extra={
                "operation": operation,
                "duration_seconds": round(duration, 4),
                "prompt_tokens": token_usage.get("prompt"),
                "completion_tokens": token_usage.get("completion"),
                **context,
            },
        )

    def on_llm_error(
        self,
        error,
        *,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        run = self._finish_run(run_id)

        if run is None:
            return

        duration = time.perf_counter() - run["start_time"]
        operation = run["operation"]
        context = run["context"]

        LLM_CALLS_TOTAL.labels(
            model=MODEL_NAME,
            operation=operation,
            status="error",
        ).inc()

        LLM_CALL_DURATION.labels(
            model=MODEL_NAME,
            operation=operation,
        ).observe(duration)

        logger.error(
            "LLM call failed",
            extra={
                "operation": operation,
                "duration_seconds": round(duration, 4),
                "error_type": type(error).__name__,
                **context,
            },
        )

    def _finish_run(self, run_id):
        with self._lock:
            return self._runs.pop(str(run_id), None)


llm_observability_callback = LLMObservabilityCallback()


@lru_cache(maxsize=1)
def get_llm():
    """
    Create and cache the local Ollama chat model.

    The callback handler instruments actual model calls, including
    calls made through structured-output chains and the ReAct agent.
    """

    print("\nLoading local Ollama LLM...")

    llm = ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        num_predict=LLM_MAX_TOKENS,
        client_kwargs={
            "timeout": OLLAMA_TIMEOUT_SECONDS,
        },
        async_client_kwargs={
            "timeout": OLLAMA_TIMEOUT_SECONDS,
        },
        callbacks=[llm_observability_callback],
    )

    print("Local Ollama LLM initialized.")

    return llm


def get_structured_llm(schema):
    """
    Return a structured-output model with bounded retry handling.

    Retries are limited to transient HTTP transport failures.
    """

    structured_llm = get_llm().with_structured_output(schema)

    return structured_llm.with_retry(
        retry_if_exception_type=(httpx.TransportError,),
        stop_after_attempt=LLM_MAX_ATTEMPTS,
        wait_exponential_jitter=True,
    )


@lru_cache(maxsize=1)
def get_relevance_grader():
    return get_structured_llm(RelevanceResult)


@lru_cache(maxsize=1)
def get_answer_generator():
    return get_structured_llm(AnswerResult)


@lru_cache(maxsize=1)
def get_answer_verifier():
    return get_structured_llm(VerificationResult)
