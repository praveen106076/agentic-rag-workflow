
from langchain_core.documents import Document

from app.retrieval.hybrid_search import (
    tokenize,
    reciprocal_rank_fusion
)


def create_document(chunk_id, content):

    return Document(
        page_content=content,
        metadata={
            "chunk_id": chunk_id
        }
    )


def test_tokenize_converts_to_lowercase():

    result = tokenize("Mortgage ELIGIBILITY Documents")

    assert result == [
        "mortgage",
        "eligibility",
        "documents"
    ]


def test_rrf_combines_ranked_lists():

    document_a = create_document(
        "CHUNK-A",
        "Mortgage eligibility"
    )

    document_b = create_document(
        "CHUNK-B",
        "Income verification"
    )

    document_c = create_document(
        "CHUNK-C",
        "Customer onboarding"
    )

    vector_results = [
        document_a,
        document_b
    ]

    bm25_results = [
        document_a,
        document_c
    ]

    results = reciprocal_rank_fusion(
        ranked_lists=[
            vector_results,
            bm25_results
        ]
    )

    chunk_ids = [
        document.metadata["chunk_id"]
        for document, score in results
    ]

    # CHUNK-A appears in both result lists,
    # so it should rank first after fusion.
    assert chunk_ids[0] == "CHUNK-A"

    assert len(chunk_ids) == 3


def test_rrf_scores_are_descending():

    document_a = create_document(
        "CHUNK-A",
        "Mortgage eligibility"
    )

    document_b = create_document(
        "CHUNK-B",
        "Income verification"
    )

    results = reciprocal_rank_fusion(
        ranked_lists=[
            [document_a, document_b],
            [document_a]
        ]
    )

    scores = [
        score
        for document, score in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_rrf_removes_duplicate_documents():

    document_a = create_document(
        "CHUNK-A",
        "Mortgage eligibility"
    )

    results = reciprocal_rank_fusion(
        ranked_lists=[
            [document_a],
            [document_a]
        ]
    )

    assert len(results) == 1
