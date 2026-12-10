
DOCUMENT_CONFIG = {
    "mortgage_policy.txt": {
        "document_id": "MORT-001",
        "category": "mortgage",
        "classification": "confidential",
        "allowed_roles": [
            "mortgage_advisor",
            "compliance_officer"
        ],
        "version": "1.0"
    },

    "personal_loan_policy.txt": {
        "document_id": "LOAN-001",
        "category": "personal_loan",
        "classification": "internal",
        "allowed_roles": [
            "loan_advisor",
            "compliance_officer"
        ],
        "version": "1.0"
    },

    "customer_onboarding.txt": {
        "document_id": "ONB-001",
        "category": "customer_onboarding",
        "classification": "internal",
        "allowed_roles": [
            "customer_service",
            "compliance_officer"
        ],
        "version": "1.0"
    }
}

# Document splitting configuration

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
