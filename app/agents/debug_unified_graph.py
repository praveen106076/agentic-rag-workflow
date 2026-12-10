
import asyncio
from pprint import pprint

from app.agents.unified_graph import unified_agent_graph


async def main():
    print("\n========== UNIFIED GRAPH DIAGNOSTIC ==========")

    inputs = {
        "question": "What documents are required for self-employed mortgage applicants?",
        "user_role": "mortgage_advisor",
    }

    try:
        print("\nStarting asynchronous graph execution...")

        result = await asyncio.wait_for(
            unified_agent_graph.ainvoke(inputs),
            timeout=180,
        )

        print("\n========== FINAL RESULT ==========")
        print("STATUS:", result.get("status"))
        print("SUPPORTED:", result.get("is_answer_supported"))
        print("VERIFICATION:", result.get("verification_reason"))
        print("UNSUPPORTED:", result.get("unsupported_claims"))
        print("CITATIONS:", result.get("cited_chunk_ids"))
        print("\nFINAL ANSWER:")
        print(result.get("final_answer"))

        print("\n========== COMPLETE STATE ==========")
        pprint(result)

    except asyncio.TimeoutError:
        print("\nERROR: Graph execution exceeded 180 seconds.")
        print("Check whether Ollama is responding.")

    except Exception as exc:
        print("\nGRAPH EXECUTION FAILED:")
        print(type(exc).__name__, str(exc))
        raise


if __name__ == "__main__":
    asyncio.run(main())
