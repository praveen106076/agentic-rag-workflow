
from pathlib import Path

from langchain_core.documents import Document

from app.ingestion.config import DOCUMENT_CONFIG


def load_documents(data_directory: str) -> list[Document]:
    """
    Load text documents and attach document metadata.
    """

    directory = Path(data_directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {directory}"
        )

    documents = []

    for file_path in sorted(directory.glob("*.txt")):

        filename = file_path.name

        # Fail closed for unknown documents.
        if filename not in DOCUMENT_CONFIG:
            raise ValueError(
                f"No approved metadata configuration for {filename}"
            )

        text = file_path.read_text(encoding="utf-8")

        if not text.strip():
            print(f"Skipping empty document: {filename}")
            continue

        metadata = DOCUMENT_CONFIG[filename].copy()

        metadata.update({
            "source": filename,
            "source_type": "text",
            "file_path": str(file_path)
        })

        document = Document(
            page_content=text,
            metadata=metadata
        )

        documents.append(document)

        print(f"Loaded document: {filename}")

    if not documents:
        raise ValueError("No valid documents were found.")

    return documents
