
from pathlib import Path

from app.ingestion.loader import load_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.chunker import split_documents


def ingest_documents(
    data_directory: str
):
    """
    Complete document ingestion pipeline.

    1. Load documents.
    2. Clean document text.
    3. Split documents into chunks.
    4. Validate the processed chunks.
    """

    print("\nStarting document ingestion...")

    # Step 1: Load documents
    documents = load_documents(data_directory)

    print(f"Documents loaded: {len(documents)}")

    # Step 2: Clean documents
    cleaned_documents = clean_documents(documents)

    print(
        f"Documents cleaned: {len(cleaned_documents)}"
    )

    # Step 3: Split documents
    chunks = split_documents(cleaned_documents)

    print(f"Total chunks created: {len(chunks)}")

    # Step 4: Validate chunks
    chunk_ids = set()

    for chunk in chunks:

        required_fields = [
            "document_id",
            "chunk_id",
            "category",
            "classification",
            "allowed_roles"
        ]

        for field in required_fields:
            if field not in chunk.metadata:
                raise ValueError(
                    f"Missing metadata field: {field}"
                )

        if not chunk.page_content.strip():
            raise ValueError("Empty chunk detected")

        if not isinstance(
            chunk.metadata["allowed_roles"], list
        ):
            raise ValueError(
                "Invalid access-control metadata"
            )

        chunk_id = chunk.metadata["chunk_id"]

        if chunk_id in chunk_ids:
            raise ValueError(
                f"Duplicate chunk ID: {chunk_id}"
            )

        chunk_ids.add(chunk_id)

    print("Chunk validation successful!")

    return chunks
