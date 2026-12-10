
from unittest.mock import Mock

import pytest

from app.agents.nodes import (
    validate_request,
    grade_documents,
    retry_retrieval,
    generate_answer,
    verify_answer,
    fallback_answer,
)
from app.agents.schemas import (
    RelevanceResult,
    AnswerResult,
    VerificationResult,
)
from app.agents.graph import (
    build_agent_graph,
    decide_after_grading,
    decide_after_verification,
)


def make_verification_state(
    question,
    answer,
    evidence,
    chunk_id="MORT-001-CHUNK-0",
):
    return {
        "question": question,
        "final_answer": answer,
        "cited_chunk_ids": [chunk_id],
        "retrieved_documents": [
            {
                "content": evidence,
                "metadata": {
                    "chunk_id": chunk_id,
                },
            }
        ],
    }


def mock_supported_verifier(monkeypatch):
    mock_verifier = Mock()

    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=True,
        reason="The answer is supported by the cited evidence.",
        unsupported_claims=[],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    return mock_verifier


def test_validate_request():
    state = {
        "question": "What is mortgage eligibility?",
        "user_role": "mortgage_advisor",
    }

    result = validate_request(state)

    assert result["status"] == "validated"
    assert result["search_query"] == state["question"]
    assert result["retrieval_attempts"] == 0


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        validate_request({
            "question": "",
            "user_role": "mortgage_advisor",
        })


def test_invalid_role_is_rejected():
    with pytest.raises(PermissionError):
        validate_request({
            "question": "What is mortgage eligibility?",
            "user_role": "administrator",
        })


def test_relevant_documents_are_accepted(monkeypatch):
    mock_grader = Mock()

    mock_grader.invoke.return_value = RelevanceResult(
        is_relevant=True,
        reason="The evidence explains mortgage eligibility.",
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_relevance_grader",
        lambda: mock_grader,
    )

    result = grade_documents({
        "question": "What is mortgage eligibility?",
        "retrieved_documents": [
            {
                "content": "Mortgage eligibility requirements.",
                "metadata": {},
            }
        ],
    })

    assert result["is_relevant"] is True


def test_empty_documents_are_rejected():
    result = grade_documents({
        "question": "What is mortgage eligibility?",
        "retrieved_documents": [],
    })

    assert result["is_relevant"] is False


def test_relevant_documents_go_to_generation():
    assert decide_after_grading({
        "is_relevant": True,
        "retrieval_attempts": 0,
    }) == "generate"


def test_irrelevant_documents_trigger_retry():
    assert decide_after_grading({
        "is_relevant": False,
        "retrieval_attempts": 0,
    }) == "retry"


def test_max_attempts_trigger_fallback():
    assert decide_after_grading({
        "is_relevant": False,
        "retrieval_attempts": 2,
    }) == "fallback"


def test_retry_preserves_original_question():
    question = "What is the history of the Eiffel Tower?"

    result = retry_retrieval({
        "question": question,
        "retrieval_attempts": 0,
    })

    assert result["search_query"] == question
    assert result["retrieval_attempts"] == 1


def test_answer_generation_and_citations(monkeypatch):
    mock_generator = Mock()

    mock_generator.invoke.return_value = AnswerResult(
        answer="Applicants must provide income documents.",
        cited_chunk_ids=["MORT-001-CHUNK-0"],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_generator",
        lambda: mock_generator,
    )

    result = generate_answer({
        "question": "Which documents are required?",
        "retrieved_documents": [
            {
                "content": "Applicants must provide income documents.",
                "metadata": {
                    "source": "mortgage_policy.txt",
                    "document_id": "MORT-001",
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["final_answer"] == "Applicants must provide income documents."
    assert result["cited_chunk_ids"] == ["MORT-001-CHUNK-0"]


def test_unknown_citations_reject_entire_answer(monkeypatch):
    mock_generator = Mock()

    mock_generator.invoke.return_value = AnswerResult(
        answer="Applicants must provide income documents.",
        cited_chunk_ids=["MORT-001-CHUNK-0", "FAKE-CHUNK"],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_generator",
        lambda: mock_generator,
    )

    result = generate_answer({
        "question": "Which documents are required?",
        "retrieved_documents": [
            {
                "content": "Applicants must provide income documents.",
                "metadata": {
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["final_answer"] == ""
    assert result["cited_chunk_ids"] == []
    assert result["generation_error"] == "Answer or citations failed validation."


def test_duplicate_citations_reject_answer(monkeypatch):
    mock_generator = Mock()

    mock_generator.invoke.return_value = AnswerResult(
        answer="Applicants must provide income documents.",
        cited_chunk_ids=[
            "MORT-001-CHUNK-0",
            "MORT-001-CHUNK-0",
        ],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_generator",
        lambda: mock_generator,
    )

    result = generate_answer({
        "question": "Which documents are required?",
        "retrieved_documents": [
            {
                "content": "Applicants must provide income documents.",
                "metadata": {
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["final_answer"] == ""
    assert result["cited_chunk_ids"] == []


def test_supported_answer_passes_verification(monkeypatch):
    mock_verifier = Mock()

    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=True,
        reason="The answer is supported by the cited evidence.",
        unsupported_claims=[],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    result = verify_answer({
        "question": "Which documents are required?",
        "final_answer": "Applicants must provide income documents.",
        "cited_chunk_ids": ["MORT-001-CHUNK-0"],
        "retrieved_documents": [
            {
                "content": "Applicants must provide income documents.",
                "metadata": {
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["is_answer_supported"] is True


def test_unsupported_answer_fails_verification(monkeypatch):
    mock_verifier = Mock()

    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=False,
        reason="The evidence does not support this claim.",
        unsupported_claims=[
            "Annual financial statements are mandatory for all applicants."
        ],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    result = verify_answer({
        "question": "Which documents are required?",
        "final_answer": "Annual financial statements are mandatory for all applicants.",
        "cited_chunk_ids": ["MORT-001-CHUNK-0"],
        "retrieved_documents": [
            {
                "content": (
                    "Annual financial statements may be requested "
                    "when income is variable."
                ),
                "metadata": {
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["is_answer_supported"] is False
    assert len(result["unsupported_claims"]) == 1


def test_verification_rejects_missing_question_gracefully(monkeypatch):
    mock_verifier = Mock()

    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=True,
        reason="The answer is supported.",
        unsupported_claims=[],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    result = verify_answer({
        "final_answer": "Applicants must provide income documents.",
        "cited_chunk_ids": ["MORT-001-CHUNK-0"],
        "retrieved_documents": [
            {
                "content": "Applicants must provide income documents.",
                "metadata": {
                    "chunk_id": "MORT-001-CHUNK-0",
                },
            }
        ],
    })

    assert result["is_answer_supported"] is True


def test_verification_rejects_unknown_citation():
    result = verify_answer({
        "question": "Which documents are required?",
        "final_answer": "Applicants must provide income documents.",
        "cited_chunk_ids": ["UNKNOWN-CHUNK"],
        "retrieved_documents": [],
    })

    assert result["is_answer_supported"] is False


def test_verification_rejects_missing_citations():
    result = verify_answer({
        "question": "Which documents are required?",
        "final_answer": "Applicants must provide income documents.",
        "cited_chunk_ids": [],
        "retrieved_documents": [],
    })

    assert result["is_answer_supported"] is False


def test_conditional_self_employed_requirement_passes(monkeypatch):
    mock_verifier = mock_supported_verifier(monkeypatch)

    state = make_verification_state(
        question="What documents are required for self-employed applicants?",
        answer=(
            "Self-employed applicants may be required to provide "
            "annual financial statements for the previous three years."
        ),
        evidence=(
            "Self-employed applicants may be required to provide "
            "their annual financial statements for the previous three years."
        ),
    )

    result = verify_answer(state)

    assert result["is_answer_supported"] is True
    mock_verifier.invoke.assert_called_once()


def test_conditional_requirement_cannot_become_mandatory(monkeypatch):
    mock_verifier = mock_supported_verifier(monkeypatch)

    state = make_verification_state(
        question="What documents are required for self-employed applicants?",
        answer=(
            "Self-employed applicants must provide annual financial "
            "statements for the previous three years."
        ),
        evidence=(
            "Self-employed applicants may be required to provide "
            "their annual financial statements for the previous three years."
        ),
    )

    result = verify_answer(state)

    assert result["is_answer_supported"] is False
    assert result["unsupported_claims"]
    mock_verifier.invoke.assert_not_called()


def test_general_checklist_cannot_be_attributed_to_self_employed_applicants(
    monkeypatch,
):
    mock_verifier = mock_supported_verifier(monkeypatch)

    state = make_verification_state(
        question="What documents are required for self-employed applicants?",
        answer=(
            "Self-employed applicants must provide identity verification "
            "documents, income statements and employment contracts."
        ),
        evidence=(
            "Self-employed applicants may be required to provide "
            "annual financial statements for the previous three years.\n\n"
            "General document requirements may include identity "
            "verification documents, income statements and employment contracts."
        ),
    )

    result = verify_answer(state)

    assert result["is_answer_supported"] is False
    assert result["unsupported_claims"]
    mock_verifier.invoke.assert_not_called()


def test_unsupported_document_claim_is_rejected(monkeypatch):
    mock_verifier = mock_supported_verifier(monkeypatch)

    state = make_verification_state(
        question="What documents are required for self-employed applicants?",
        answer=(
            "Self-employed applicants may be required to provide "
            "annual financial statements and tax clearance certificates."
        ),
        evidence=(
            "Self-employed applicants may be required to provide "
            "annual financial statements for the previous three years."
        ),
    )

    result = verify_answer(state)

    assert result["is_answer_supported"] is False
    assert result["unsupported_claims"]
    mock_verifier.invoke.assert_not_called()


def test_supported_answer_goes_to_success():
    assert decide_after_verification({
        "is_answer_supported": True,
    }) == "success"


def test_unsupported_answer_goes_to_fallback():
    assert decide_after_verification({
        "is_answer_supported": False,
    }) == "fallback"


def test_fallback_response():
    result = fallback_answer({})

    assert result["status"] == "insufficient_information"
    assert "could not find" in result["final_answer"].lower()


def test_graph_can_be_compiled():
    graph = build_agent_graph()

    assert graph is not None
