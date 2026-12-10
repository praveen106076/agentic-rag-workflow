
import re

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """
    Normalize document text.
    """

    # Normalize Windows and Unix line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters.
    text = text.replace("\x00", "")

    # Remove trailing spaces from each line.
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Replace excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_documents(
    documents: list[Document]
) -> list[Document]:

    cleaned_documents = []

    for document in documents:

        cleaned_content = clean_text(
            document.page_content
        )

        if not cleaned_content:
            continue

        cleaned_document = Document(
            page_content=cleaned_content,
            metadata=document.metadata.copy()
        )

        cleaned_documents.append(cleaned_document)

    return cleaned_documents
