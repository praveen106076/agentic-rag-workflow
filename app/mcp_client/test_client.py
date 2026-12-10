
import asyncio

from app.mcp_client.client import get_banking_tools


async def main():
    print("\n========== MCP CLIENT TEST ==========")

    tools = await get_banking_tools()

    print("\nDiscovered MCP tools:")

    for tool in tools:
        print(f"- {tool.name}: {tool.description}")

    tool_lookup = {
        tool.name: tool
        for tool in tools
    }

    calculator = tool_lookup.get("calculate_mortgage_loan")
    checklist = tool_lookup.get("get_mortgage_document_checklist")

    if calculator is None or checklist is None:
        raise RuntimeError("Expected banking MCP tools were not found.")

    print("\n========== TEST 1: MORTGAGE CALCULATOR ==========")

    calculator_result = await calculator.ainvoke(
        {
            "annual_income": 75000,
            "monthly_debts": 500,
            "annual_interest_rate": 4.0,
            "loan_term_years": 30,
        }
    )

    print(calculator_result)

    print("\n========== TEST 2: DOCUMENT CHECKLIST ==========")

    checklist_result = await checklist.ainvoke(
        {
            "applicant_type": "self_employed"
        }
    )

    print(checklist_result)

    print("\n========== MCP CLIENT TEST COMPLETED ==========")


if __name__ == "__main__":
    asyncio.run(main())
