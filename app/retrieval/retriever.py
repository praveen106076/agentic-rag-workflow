
from langchain_core.documents import Document

from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank_documents
from app.retrieval.vector_store import SUPPORTED_ROLES


def retrieve_documents(
    question: str,
    user_role: str,
    top_k: int = 3
) -> list[tuple[Document, float]]:
    """
    Complete retrieval pipeline:

    1. Hybrid vector + BM25 search
    2. Reciprocal Rank Fusion
    3. Cross-encoder reranking
    4. Return the top-ranked documents

    Authorization is enforced in both vector search
    and the BM25 corpus.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if user_role not in SUPPORTED_ROLES:
        raise PermissionError(
            f"Unsupported user role: {user_role}"
        )

    if top_k < 1 or top_k > 10:
        raise ValueError(
            "top_k must be between 1 and 10"
        )

    print("\n========== RETRIEVAL PIPELINE ==========")

    # Step 1: Hybrid search with RRF
    candidates = hybrid_search(
        question=question,
        user_role=user_role,
        top_k=max(top_k * 3, 10)
    )

    if not candidates:
        print("No authorized candidates found.")
        return []

    candidate_documents = [
        document
        for document, rrf_score in candidates
    ]

    # Step 2: Cross-encoder reranking
    print("\n[Reranker] Evaluating candidate documents")

    reranked_results = rerank_documents(
        question=question,
        documents=candidate_documents,
        top_k=top_k
    )

    print(
        f"[Reranker] Final results: "
        f"{len(reranked_results)}"
    )

    for index, (document, score) in enumerate(
        reranked_results,
        start=1
    ):
        print(
            f"Result {index}: "
            f"chunk={document.metadata.get('chunk_id')}, "
            f"rerank_score={score:.4f}"
        )

    print("\n========== RETRIEVAL COMPLETED ==========")

    return reranked_results


def display_retrieval_results(
    results: list[tuple[Document, float]]
) -> None:
    """
    Display reranked documents and source metadata.
    """

    if not results:
        print("\nNo authorized documents found.")
        return

    print("\n========== RERANKED RESULTS ==========")

    for index, (document, score) in enumerate(
        results,
        start=1
    ):

        metadata = document.metadata

        print(f"\nResult {index}")
        print("----------------------------------")

        print(
            "Document ID:",
            metadata.get("document_id")
        )

        print(
            "Chunk ID:",
            metadata.get("chunk_id")
        )

        print(
            "Source:",
            metadata.get("source")
        )

        print(
            "Category:",
            metadata.get("category")
        )

        print(
            "Reranker score:",
            round(float(score), 4)
        )

        print("\nContent:")
        print(document.page_content)

    print("\n========== END OF RESULTS ==========")
