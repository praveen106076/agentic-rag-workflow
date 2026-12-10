
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.ingestion.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def split_documents(
    documents: list[Document]
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    processed_chunks = []

    for index, chunk in enumerate(chunks):

        metadata = chunk.metadata.copy()

        document_id = metadata["document_id"]

        # Create a deterministic unique chunk ID.
        content_hash = hashlib.sha256(
            chunk.page_content.encode("utf-8")
        ).hexdigest()[:12]

        chunk_id = (
            f"{document_id}-CHUNK-{index}-{content_hash}"
        )

        metadata.update({
            "chunk_id": chunk_id,
            "chunk_index": index,
            "chunk_length": len(chunk.page_content)
        })

        processed_chunk = Document(
            page_content=chunk.page_content,
            metadata=metadata
        )

        processed_chunks.append(processed_chunk)

    return processed_chunks
