
import asyncio

from app.agents.tool_agent import run_tool_agent


async def main():
    questions = [
        "Calculate the estimated mortgage amount for annual income "
        "of 75000 euros, monthly debts of 500 euros, "
        "4 percent annual interest and a 30-year term.",

        "What documents are required for a self-employed "
        "mortgage applicant?",
    ]

    for question in questions:
        print("\n======================================")
        print("QUESTION:", question)
        print("======================================")

        answer = await run_tool_agent(question)

        print("\nAGENT ANSWER:")
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
