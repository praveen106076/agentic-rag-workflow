
import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.retrieval.vector_store import (
    get_vector_store,
    SUPPORTED_ROLES,
)


VECTOR_SEARCH_K = 10
BM25_SEARCH_K = 10
RRF_CONSTANT = 60


def validate_role(user_role: str) -> None:
    if user_role not in SUPPORTED_ROLES:
        raise PermissionError(
            f"Unsupported user role: {user_role}"
        )


def validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_constant: int = RRF_CONSTANT,
) -> list[tuple[Document, float]]:
    if rrf_constant < 1:
        raise ValueError("rrf_constant must be at least 1")

    fused_scores = {}
    document_lookup = {}

    for ranked_list in ranked_lists:
        for rank, document in enumerate(ranked_list, start=1):
            chunk_id = document.metadata.get("chunk_id")

            if not chunk_id:
                continue

            document_lookup[chunk_id] = document
            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (rrf_constant + rank)
            )

    ranked_results = [
        (document_lookup[chunk_id], score)
        for chunk_id, score in fused_scores.items()
    ]

    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked_results


def get_authorized_documents(
    user_role: str,
) -> list[Document]:
    validate_role(user_role)

    vector_store = get_vector_store()

    access_filter = {
        f"acl_{user_role}": True
    }

    result = vector_store.get(
        where=access_filter,
        include=["documents", "metadatas"],
    )

    return [
        Document(
            page_content=content,
            metadata=metadata,
        )
        for content, metadata in zip(
            result["documents"],
            result["metadatas"],
        )
    ]


def vector_search(
    question: str,
    user_role: str,
    top_k: int = VECTOR_SEARCH_K,
) -> list[Document]:
    validate_role(user_role)
    validate_top_k(top_k)

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    vector_store = get_vector_store()

    access_filter = {
        f"acl_{user_role}": True
    }

    return vector_store.similarity_search(
        query=question,
        k=top_k,
        filter=access_filter,
    )


def bm25_search(
    question: str,
    user_role: str,
    top_k: int = BM25_SEARCH_K,
) -> list[Document]:
    validate_role(user_role)
    validate_top_k(top_k)

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    authorized_documents = get_authorized_documents(user_role)

    if not authorized_documents:
        return []

    tokenized_corpus = [
        tokenize(document.page_content)
        for document in authorized_documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for index in ranked_indices[:top_k]:
        if scores[index] <= 0:
            continue

        results.append(authorized_documents[index])

    return results


def hybrid_search(
    question: str,
    user_role: str,
    top_k: int = 10,
) -> list[tuple[Document, float]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    validate_role(user_role)
    validate_top_k(top_k)

    print("\n[Hybrid Search] Starting vector search")

    vector_results = vector_search(
        question=question,
        user_role=user_role,
    )

    print(
        f"[Hybrid Search] Vector results: "
        f"{len(vector_results)}"
    )

    print("\n[Hybrid Search] Starting BM25 search")

    bm25_results = bm25_search(
        question=question,
        user_role=user_role,
    )

    print(
        f"[Hybrid Search] BM25 results: "
        f"{len(bm25_results)}"
    )

    print("\n[Hybrid Search] Applying RRF fusion")

    fused_results = reciprocal_rank_fusion(
        ranked_lists=[
            vector_results,
            bm25_results,
        ]
    )

    print(
        f"[Hybrid Search] Fused results: "
        f"{len(fused_results)}"
    )

    return fused_results[:top_k]
