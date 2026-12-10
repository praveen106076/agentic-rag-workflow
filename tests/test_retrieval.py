
import pytest

from app.retrieval.vector_store import (
    prepare_metadata,
    SUPPORTED_ROLES
)

from app.retrieval.retriever import retrieve_documents


def test_metadata_contains_role_permissions():

    metadata = {
        "document_id": "MORT-001",
        "allowed_roles": [
            "mortgage_advisor",
            "compliance_officer"
        ]
    }

    prepared = prepare_metadata(metadata)

    assert prepared["acl_mortgage_advisor"] is True
    assert prepared["acl_compliance_officer"] is True
    assert prepared["acl_loan_advisor"] is False


def test_allowed_roles_are_stored_as_string():

    metadata = {
        "document_id": "MORT-001",
        "allowed_roles": [
            "mortgage_advisor",
            "compliance_officer"
        ]
    }

    prepared = prepare_metadata(metadata)

    assert prepared["allowed_roles"] == (
        "mortgage_advisor,compliance_officer"
    )


def test_unsupported_role_is_rejected():

    with pytest.raises(PermissionError):

        retrieve_documents(
            question="What is the mortgage policy?",
            user_role="administrator"
        )


def test_empty_question_is_rejected():

    with pytest.raises(ValueError):

        retrieve_documents(
            question="",
            user_role="mortgage_advisor"
        )


def test_invalid_top_k_is_rejected():

    with pytest.raises(ValueError):

        retrieve_documents(
            question="What is mortgage eligibility?",
            user_role="mortgage_advisor",
            top_k=0
        )


def test_supported_roles_are_defined():

    assert "mortgage_advisor" in SUPPORTED_ROLES
    assert "loan_advisor" in SUPPORTED_ROLES
    assert "customer_service" in SUPPORTED_ROLES
    assert "compliance_officer" in SUPPORTED_ROLES
