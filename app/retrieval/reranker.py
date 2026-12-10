
from functools import lru_cache

from sentence_transformers import CrossEncoder


RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker():
    """
    Load the cross-encoder model once per application process.
    """

    print("\nLoading cross-encoder reranker...")

    model = CrossEncoder(
        RERANKER_MODEL_NAME,
        device="cpu"
    )

    print("Reranker loaded successfully.")

    return model


def rerank_documents(
    question: str,
    documents: list,
    top_k: int = 3
) -> list[tuple]:

    """
    Score each question-document pair and return
    the highest-scoring documents.

    Scores are raw model scores, not probabilities.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    if not documents:
        return []

    model = get_reranker()

    pairs = [
        [question, document.page_content]
        for document in documents
    ]

    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    ranked_results = []

    for document, score in zip(documents, scores):
        ranked_results.append(
            (document, float(score))
        )

    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results[:top_k]
