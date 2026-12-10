
from evaluation.run_evaluation import (
    calculate_recall_at_k,
    calculate_reciprocal_rank,
)


def test_recall_at_k_all_relevant_documents_found():
    retrieved = ["MORT-001", "LOAN-001", "ONB-001"]
    expected = ["MORT-001", "ONB-001"]

    result = calculate_recall_at_k(retrieved, expected)

    assert result == 1.0


def test_recall_at_k_partial_relevant_documents_found():
    retrieved = ["MORT-001", "LOAN-001"]
    expected = ["MORT-001", "ONB-001"]

    result = calculate_recall_at_k(retrieved, expected)

    assert result == 0.5


def test_recall_at_k_no_relevant_documents_found():
    retrieved = ["LOAN-001"]
    expected = ["MORT-001"]

    result = calculate_recall_at_k(retrieved, expected)

    assert result == 0.0


def test_reciprocal_rank_first_result():
    retrieved = ["MORT-001", "LOAN-001"]
    expected = ["MORT-001"]

    result = calculate_reciprocal_rank(retrieved, expected)

    assert result == 1.0


def test_reciprocal_rank_second_result():
    retrieved = ["LOAN-001", "MORT-001"]
    expected = ["MORT-001"]

    result = calculate_reciprocal_rank(retrieved, expected)

    assert result == 0.5


def test_reciprocal_rank_no_relevant_result():
    retrieved = ["LOAN-001"]
    expected = ["MORT-001"]

    result = calculate_reciprocal_rank(retrieved, expected)

    assert result == 0.0
