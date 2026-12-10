
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.retrieval.embeddings import get_embedding_model


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Persistent ChromaDB storage directory
CHROMA_DIRECTORY = PROJECT_ROOT / "storage" / "chroma_db"

# Collection name inside ChromaDB
COLLECTION_NAME = "banking_policy_documents"

# Roles supported by this demonstration
SUPPORTED_ROLES = [
    "mortgage_advisor",
    "loan_advisor",
    "customer_service",
    "compliance_officer"
]


def prepare_metadata(metadata: dict) -> dict:
    """
    Convert document metadata into ChromaDB-compatible values.

    Adds Boolean ACL fields so authorization can be applied
    directly during vector database retrieval.
    """

    prepared = {}

    for key, value in metadata.items():

        # ChromaDB metadata should not contain Python lists.
        if key == "allowed_roles":

            if not isinstance(value, list):
                raise ValueError(
                    "allowed_roles must be a list"
                )

            prepared["allowed_roles"] = ",".join(value)

            for role in SUPPORTED_ROLES:
                prepared[f"acl_{role}"] = role in value

        elif isinstance(value, (str, int, float, bool)):
            prepared[key] = value

        else:
            raise ValueError(
                f"Unsupported metadata value for {key}: "
                f"{type(value).__name__}"
            )

    return prepared


def get_vector_store():
    """
    Create or load the persistent ChromaDB collection.
    """

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIRECTORY)
    )

    return vector_store


def index_documents(documents: list[Document]) -> int:
    """
    Convert document chunks into embeddings and store them.

    ChromaDB upserts documents using their IDs, allowing
    the same chunk to be indexed again without creating
    a duplicate record.
    """

    if not documents:
        raise ValueError("No documents provided for indexing")

    vector_store = get_vector_store()

    prepared_documents = []
    document_ids = []

    for document in documents:

        metadata = prepare_metadata(
            document.metadata
        )

        chunk_id = metadata.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Document is missing chunk_id metadata"
            )

        if not document.page_content.strip():
            raise ValueError(
                f"Empty content found in chunk: {chunk_id}"
            )

        prepared_documents.append(
            Document(
                page_content=document.page_content,
                metadata=metadata
            )
        )

        document_ids.append(chunk_id)

    if len(document_ids) != len(set(document_ids)):
        raise ValueError(
            "Duplicate chunk IDs detected during indexing"
        )

    vector_store.add_documents(
        documents=prepared_documents,
        ids=document_ids
    )

    print(
        f"Successfully indexed {len(prepared_documents)} chunks"
    )

    return len(prepared_documents)
