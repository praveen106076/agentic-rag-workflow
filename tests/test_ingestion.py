
from pathlib import Path

from app.ingestion.pipeline import ingest_documents
from app.ingestion.cleaner import clean_text


def get_data_directory():
    project_root = Path(__file__).resolve().parents[1]
    return project_root / "data"


def test_documents_are_ingested():

    chunks = ingest_documents(
        str(get_data_directory())
    )

    assert len(chunks) > 0


def test_chunk_ids_are_unique():

    chunks = ingest_documents(
        str(get_data_directory())
    )

    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_security_metadata_is_preserved():

    chunks = ingest_documents(
        str(get_data_directory())
    )

    for chunk in chunks:

        assert "allowed_roles" in chunk.metadata

        assert isinstance(
            chunk.metadata["allowed_roles"],
            list
        )

        assert len(
            chunk.metadata["allowed_roles"]
        ) > 0


def test_chunk_content_is_not_empty():

    chunks = ingest_documents(
        str(get_data_directory())
    )

    for chunk in chunks:
        assert chunk.page_content.strip()


def test_clean_text():

    raw_text = "Hello\r\n\r\n\r\nWorld\x00   "

    cleaned = clean_text(raw_text)

    assert cleaned == "Hello\n\nWorld"
