
import asyncio
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MCP_DISCOVERY_TIMEOUT_SECONDS = 20
MCP_DISCOVERY_MAX_ATTEMPTS = 2


def get_mcp_client() -> MultiServerMCPClient:
    """
    Create the MCP client for the local banking tool server.
    """
    return MultiServerMCPClient(
        {
            "banking": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    "-m",
                    "app.mcp_server.banking_tools",
                ],
                "cwd": str(PROJECT_ROOT),
            }
        }
    )


async def get_banking_tools():
    """
    Discover banking MCP tools with a bounded timeout.

    Retries tool discovery once if the discovery operation fails.
    """
    last_error = None

    for attempt in range(1, MCP_DISCOVERY_MAX_ATTEMPTS + 1):
        try:
            client = get_mcp_client()

            tools = await asyncio.wait_for(
                client.get_tools(),
                timeout=MCP_DISCOVERY_TIMEOUT_SECONDS,
            )

            if not tools:
                raise RuntimeError(
                    "No tools were discovered from the banking MCP server."
                )

            required_tools = {
                "calculate_mortgage_loan",
                "get_mortgage_document_checklist",
            }

            discovered_names = {tool.name for tool in tools}
            missing_tools = required_tools - discovered_names

            if missing_tools:
                raise RuntimeError(
                    "Required MCP tools are missing: "
                    + ", ".join(sorted(missing_tools))
                )

            return tools

        except asyncio.TimeoutError as exc:
            last_error = RuntimeError(
                "Banking MCP tool discovery timed out."
            )
            last_error.__cause__ = exc

        except Exception as exc:
            last_error = exc

        if attempt < MCP_DISCOVERY_MAX_ATTEMPTS:
            await asyncio.sleep(1)

    raise RuntimeError(
        f"Unable to discover banking MCP tools after "
        f"{MCP_DISCOVERY_MAX_ATTEMPTS} attempts."
    ) from last_error
