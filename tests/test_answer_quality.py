
from unittest.mock import Mock

from app.agents.nodes import generate_answer, verify_answer
from app.agents.schemas import AnswerResult, VerificationResult


def sample_documents():
    return [
        {
            "content": (
                "Self-employed applicants must provide identity "
                "verification and income statements. Annual financial "
                "statements may be requested when income is variable "
                "or financial information is incomplete."
            ),
            "metadata": {
                "document_id": "MORT-001",
                "chunk_id": "MORT-001-CHUNK-0",
                "source": "mortgage_policy.txt",
            },
        }
    ]


def test_valid_answer_and_citation(monkeypatch):
    mock_generator = Mock()
    mock_generator.invoke.return_value = AnswerResult(
        answer=(
            "Applicants must provide identity verification "
            "and income statements. Annual financial statements "
            "may be requested when income is variable or "
            "financial information is incomplete."
        ),
        cited_chunk_ids=["MORT-001-CHUNK-0"],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_generator",
        lambda: mock_generator,
    )

    result = generate_answer({
        "question": "What documents are required?",
        "retrieved_documents": sample_documents(),
    })

    assert result["final_answer"]
    assert result["cited_chunk_ids"] == ["MORT-001-CHUNK-0"]


def test_invalid_citation_rejects_answer(monkeypatch):
    mock_generator = Mock()
    mock_generator.invoke.return_value = AnswerResult(
        answer="Applicants must provide income statements.",
        cited_chunk_ids=["FAKE-CHUNK"],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_generator",
        lambda: mock_generator,
    )

    result = generate_answer({
        "question": "What documents are required?",
        "retrieved_documents": sample_documents(),
    })

    assert result["final_answer"] == ""
    assert result["cited_chunk_ids"] == []


def test_duplicate_citations_reject_answer(monkeypatch):
    mock_generator = Mock()
    mock_generator.invoke.return_value = AnswerResult(
        answer="Applicants must provide income statements.",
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
        "question": "What documents are required?",
        "retrieved_documents": sample_documents(),
    })

    assert result["final_answer"] == ""
    assert result["cited_chunk_ids"] == []


def test_verifier_rejects_unsupported_claims(monkeypatch):
    mock_verifier = Mock()
    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=False,
        reason="Annual financial statements are conditional, not mandatory.",
        unsupported_claims=[
            "Annual financial statements are mandatory for all applicants."
        ],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    result = verify_answer({
        "question": "What documents are required?",
        "final_answer": (
            "All applicants must provide annual financial statements."
        ),
        "cited_chunk_ids": ["MORT-001-CHUNK-0"],
        "retrieved_documents": sample_documents(),
    })

    assert result["is_answer_supported"] is False
    assert len(result["unsupported_claims"]) == 1


def test_verifier_accepts_supported_answer(monkeypatch):
    mock_verifier = Mock()
    mock_verifier.invoke.return_value = VerificationResult(
        is_supported=True,
        reason="All claims are supported by the cited evidence.",
        unsupported_claims=[],
    )

    monkeypatch.setattr(
        "app.agents.nodes.get_answer_verifier",
        lambda: mock_verifier,
    )

    result = verify_answer({
        "question": "What documents are required?",
        "final_answer": (
            "Applicants must provide identity verification "
            "and income statements."
        ),
        "cited_chunk_ids": ["MORT-001-CHUNK-0"],
        "retrieved_documents": sample_documents(),
    })

    assert result["is_answer_supported"] is True


def test_verification_rejects_missing_citations():
    result = verify_answer({
        "question": "What documents are required?",
        "final_answer": "Applicants must provide income statements.",
        "cited_chunk_ids": [],
        "retrieved_documents": sample_documents(),
    })

    assert result["is_answer_supported"] is False


def test_verification_rejects_unknown_citation():
    result = verify_answer({
        "question": "What documents are required?",
        "final_answer": "Applicants must provide income statements.",
        "cited_chunk_ids": ["UNKNOWN-CHUNK"],
        "retrieved_documents": sample_documents(),
    })

    assert result["is_answer_supported"] is False
