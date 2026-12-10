import asyncio

from app.agents.unified_graph import unified_agent_graph


async def main():
    questions = [
        {
            "question": (
                "Calculate the estimated mortgage amount for annual "
                "income of 75000 euros, monthly debts of 500 euros, "
                "4 percent annual interest and a 30-year term."
            ),
            "role": "mortgage_advisor",
        },
        {
            "question": (
                "What documents are required for a self-employed "
                "mortgage applicant, and calculate my estimated "
                "mortgage amount using annual income of 75000 euros, "
                "monthly debts of 500 euros, 4 percent interest "
                "and a 30-year term."
            ),
            "role": "mortgage_advisor",
        },
        {
            "question": "What is the Eiffel Tower?",
            "role": "mortgage_advisor",
        },
    ]

    for item in questions:
        print("\n======================================")
        print("QUESTION:", item["question"])
        print("======================================")

        result = await unified_agent_graph.ainvoke({
            "question": item["question"],
            "user_role": item["role"],
        })

        print("ROUTE:", result.get("intent"))
        print("REASON:", result.get("intent_reason"))
        print("STATUS:", result.get("status"))
        print("ANSWER:")
        print(result.get("final_answer"))
        print("CITATIONS:", result.get("cited_chunk_ids", []))


if __name__ == "__main__":
    asyncio.run(main())