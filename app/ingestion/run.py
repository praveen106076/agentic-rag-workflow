
from pathlib import Path

from app.ingestion.pipeline import ingest_documents
from app.retrieval.vector_store import index_documents


# Project root: agentic_rag_workflow/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIRECTORY = PROJECT_ROOT / "data"
CHROMA_DIRECTORY = PROJECT_ROOT / "storage" / "chroma_db"


def main():
    print("\n===================================")
    print("BANKING DOCUMENT VECTOR INDEXING")
    print("===================================")

    if not DATA_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Document directory not found: {DATA_DIRECTORY}"
        )

    print(f"\nDocument directory: {DATA_DIRECTORY}")

    print("\nStep 1: Loading and processing documents")

    chunks = ingest_documents(str(DATA_DIRECTORY))

    if not chunks:
        raise ValueError("No document chunks were generated.")

    print(f"\nTotal document chunks received: {len(chunks)}")

    print("\nStep 2: Generating embeddings and indexing")

    indexed_count = index_documents(chunks)

    print("\n===================================")
    print("VECTOR INDEXING COMPLETED")
    print("===================================")

    print(f"Total chunks indexed: {indexed_count}")
    print(f"Vector database: {CHROMA_DIRECTORY}")


if __name__ == "__main__":
    main()
