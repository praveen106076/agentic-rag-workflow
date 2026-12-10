
from app.agents.graph import agent_graph


def ask_agent(
    question: str,
    user_role: str
) -> dict:
    """
    Execute the Agentic RAG workflow.
    """

    initial_state = {
        "question": question,
        "user_role": user_role
    }

    result = agent_graph.invoke(initial_state)

    return result


def main():

    print("\n===================================")
    print("BANKING AGENTIC RAG ASSISTANT")
    print("===================================")

    question = input(
        "\nEnter your question: "
    ).strip()

    user_role = input(
        "Enter your role: "
    ).strip()

    try:

        result = ask_agent(
            question=question,
            user_role=user_role
        )

        print("\n===================================")
        print("FINAL AGENT RESPONSE")
        print("===================================")

        print(result.get("final_answer", "No answer generated"))

        print("\nWorkflow status:")
        print(result.get("status", "unknown"))

        print("\nRetrieval attempts:")
        print(result.get("retrieval_attempts", 0))

    except (ValueError, PermissionError) as error:

        print("\nRequest rejected:")
        print(error)

    except Exception as error:

        print("\nUnexpected application error:")
        print(error)


if __name__ == "__main__":
    main()
