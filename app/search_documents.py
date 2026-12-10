
from app.retrieval.retriever import (
    retrieve_documents,
    display_retrieval_results
)


def main():

    print("\n========== SECURE DOCUMENT SEARCH ==========")

    question = input(
        "\nEnter your question: "
    ).strip()

    user_role = input(
        "Enter your role: "
    ).strip()

    try:

        results = retrieve_documents(
            question=question,
            user_role=user_role,
            top_k=3
        )

        display_retrieval_results(results)

    except (ValueError, PermissionError) as error:

        print("\nRequest rejected:")
        print(error)


if __name__ == "__main__":
    main()
