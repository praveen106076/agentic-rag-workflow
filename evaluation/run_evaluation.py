
import json
from pathlib import Path

from app.retrieval.retriever import retrieve_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CASES_FILE = PROJECT_ROOT / "evaluation" / "test_cases.json"

TOP_K = 3


def calculate_recall_at_k(
    retrieved_document_ids: list[str],
    expected_document_ids: list[str],
) -> float:
    if not expected_document_ids:
        return 0.0

    retrieved = set(retrieved_document_ids)
    expected = set(expected_document_ids)

    relevant_found = len(retrieved.intersection(expected))

    return relevant_found / len(expected)


def calculate_reciprocal_rank(
    retrieved_document_ids: list[str],
    expected_document_ids: list[str],
) -> float:
    expected = set(expected_document_ids)

    for rank, document_id in enumerate(
        retrieved_document_ids,
        start=1,
    ):
        if document_id in expected:
            return 1.0 / rank

    return 0.0


def run_evaluation():
    with open(TEST_CASES_FILE, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    recall_scores = []
    reciprocal_rank_scores = []

    print("\n========== RETRIEVAL EVALUATION ==========")

    for index, test_case in enumerate(test_cases, start=1):
        question = test_case["question"]
        role = test_case["role"]
        expected_ids = test_case["expected_document_ids"]

        print(f"\nTest case {index}")
        print("Question:", question)
        print("Role:", role)

        results = retrieve_documents(
            question=question,
            user_role=role,
            top_k=TOP_K,
        )

        retrieved_ids = [
            document.metadata.get("document_id")
            for document, score in results
        ]

        recall = calculate_recall_at_k(
            retrieved_ids,
            expected_ids,
        )

        reciprocal_rank = calculate_reciprocal_rank(
            retrieved_ids,
            expected_ids,
        )

        recall_scores.append(recall)
        reciprocal_rank_scores.append(reciprocal_rank)

        print("Expected documents:", expected_ids)
        print("Retrieved documents:", retrieved_ids)
        print(f"Recall@{TOP_K}: {recall:.4f}")
        print(f"MRR: {reciprocal_rank:.4f}")

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0.0
    )

    average_mrr = (
        sum(reciprocal_rank_scores) / len(reciprocal_rank_scores)
        if reciprocal_rank_scores else 0.0
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Test cases: {len(test_cases)}")
    print(f"Average Recall@{TOP_K}: {average_recall:.4f}")
    print(f"Mean Reciprocal Rank: {average_mrr:.4f}")
    print("\n========== EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    run_evaluation()
