
import asyncio
import logging
import time

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import create_react_agent

from app.agents.llm import get_llm
from app.mcp_client.client import get_banking_tools
from app.observability.metrics import (
    MCP_TOOL_CALLS_TOTAL,
    MCP_TOOL_CALL_DURATION,
)


logger = logging.getLogger(__name__)

TOOL_AGENT_TIMEOUT_SECONDS = 90
TOOL_AGENT_RECURSION_LIMIT = 6


def instrument_mcp_tool(tool):
    """
    Wrap an asynchronous MCP tool with latency and outcome metrics.

    Preserve the original MCP tool's argument schema and forward
    LangChain callback configuration to maintain tracing.
    """

    original_name = tool.name

    async def monitored_tool_call(
        config: RunnableConfig,
        **arguments,
    ):
        start_time = time.perf_counter()

        try:
            result = await tool.ainvoke(
                arguments,
                config=config,
            )

            duration = time.perf_counter() - start_time

            MCP_TOOL_CALLS_TOTAL.labels(
                tool_name=original_name,
                status="success",
            ).inc()

            logger.info(
                "MCP tool call completed",
                extra={
                    "tool_name": original_name,
                    "duration_seconds": round(duration, 4),
                },
            )

            return result

        except Exception as exc:
            duration = time.perf_counter() - start_time

            MCP_TOOL_CALLS_TOTAL.labels(
                tool_name=original_name,
                status="error",
            ).inc()

            logger.exception(
                "MCP tool call failed",
                extra={
                    "tool_name": original_name,
                    "duration_seconds": round(duration, 4),
                    "error_type": type(exc).__name__,
                },
            )

            raise

        finally:
            duration = time.perf_counter() - start_time

            MCP_TOOL_CALL_DURATION.labels(
                tool_name=original_name,
            ).observe(duration)

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        coroutine=monitored_tool_call,
    )


async def create_tool_agent():
    """
    Discover MCP tools, instrument them and create a LangGraph ReAct agent.
    """

    discovered_tools = await get_banking_tools()

    if not discovered_tools:
        raise RuntimeError("No MCP tools available.")

    monitored_tools = [
        instrument_mcp_tool(tool)
        for tool in discovered_tools
    ]

    llm = get_llm()

    return create_react_agent(
        model=llm,
        tools=monitored_tools,
        prompt=(
            "You are a banking assistant for fictional training scenarios. "
            "Use the available MCP tools when the user requests a mortgage "
            "calculation or a mortgage document checklist. "
            "Do not invent tool results or numerical values. "
            "If a tool fails, clearly explain that the requested operation "
            "could not be completed. Never pretend that a failed tool call "
            "succeeded. "
            "Clearly identify estimates and assumptions. "
            "Never claim that a customer is approved for a loan. "
            "Do not claim that the fictional checklist represents actual "
            "bank policy. "
            "For banking policy questions, do not invent policy details."
        ),
    )


async def run_tool_agent(
    question: str,
    config: RunnableConfig | None = None,
) -> str:
    """
    Execute the MCP-enabled agent with an overall timeout.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        agent = await create_tool_agent()

        execution_config = dict(config or {})

        execution_config["recursion_limit"] = (
            TOOL_AGENT_RECURSION_LIMIT
        )

        existing_tags = execution_config.get("tags", [])
        execution_config["tags"] = list(existing_tags) + [
            "operation:mcp_agent"
        ]

        result = await asyncio.wait_for(
            agent.ainvoke(
                {
                    "messages": [
                        HumanMessage(content=question.strip())
                    ]
                },
                config=execution_config,
            ),
            timeout=TOOL_AGENT_TIMEOUT_SECONDS,
        )

    except asyncio.TimeoutError as exc:
        logger.error(
            "Banking tool agent timed out",
            extra={
                "timeout_seconds": TOOL_AGENT_TIMEOUT_SECONDS,
            },
        )

        raise RuntimeError(
            "Banking tool agent execution timed out."
        ) from exc

    messages = result.get("messages", [])

    for message in reversed(messages):
        if getattr(message, "type", None) == "ai":
            content = message.content

            if isinstance(content, str) and content.strip():
                return content

            if isinstance(content, list):
                text_parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict)
                    and item.get("type") == "text"
                ]

                answer = "\n".join(
                    part for part in text_parts if part.strip()
                )

                if answer:
                    return answer

    raise RuntimeError(
        "The banking tool agent did not return a valid answer."
    )
