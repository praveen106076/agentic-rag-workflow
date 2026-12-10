
from app.ingestion.pipeline import ingest_documents
from app.retrieval.vector_store import index_documents


def main():

    print("\n===================================")
    print("BANKING DOCUMENT VECTOR INDEXING")
    print("===================================")

    # Step 1: Run Phase 2 ingestion
    print("\nStep 1: Loading and processing documents")

    chunks = ingest_documents("data")

    print(
        f"\nTotal document chunks received: {len(chunks)}"
    )

    # Step 2: Generate embeddings and index documents
    print("\nStep 2: Generating embeddings and indexing")

    indexed_count = index_documents(chunks)

    # Step 3: Display results
    print("\n===================================")
    print("VECTOR INDEXING COMPLETED")
    print("===================================")

    print(
        f"Total chunks indexed: {indexed_count}"
    )

    print(
        "Vector database: storage/chroma_db"
    )


if __name__ == "__main__":
    main()
