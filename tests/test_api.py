
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.api.main import app
from app.security.auth import get_current_user


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_chat_requires_authentication():
    app.dependency_overrides.clear()

    response = client.post(
        "/api/v1/chat",
        json={"question": "What documents are required?"},
    )

    assert response.status_code == 401


def test_chat_rejects_extra_user_role_field():
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "mortgage_advisor",
    }

    try:
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What documents are required?",
                "user_role": "compliance_officer",
            },
        )

        assert response.status_code == 422

    finally:
        app.dependency_overrides.clear()


def test_chat_rejects_empty_question():
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "mortgage_advisor",
    }

    try:
        response = client.post(
            "/api/v1/chat",
            json={"question": ""},
        )

        assert response.status_code == 422

    finally:
        app.dependency_overrides.clear()


def test_chat_uses_authenticated_role(monkeypatch):
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "mortgage_advisor",
    }

    async def mock_agent_invoke(state, config=None):
        assert state["user_role"] == "mortgage_advisor"
        assert state["question"] == "What documents are required?"

        assert config is not None
        assert "request_id" in config["metadata"]
        assert "trace_id" in config["metadata"]

        return {
            "final_answer": "Applicants must provide income documents.",
            "status": "success",
            "retrieval_attempts": 0,
            "cited_chunk_ids": ["MORT-001-CHUNK-0"],
            "retrieved_documents": [],
        }

    mock_graph = AsyncMock()
    mock_graph.ainvoke.side_effect = mock_agent_invoke

    monkeypatch.setattr(
        "app.api.main.unified_agent_graph",
        mock_graph,
    )

    try:
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What documents are required?",
            },
        )

        assert response.status_code == 200

        response_data = response.json()

        assert response_data["status"] == "success"
        assert response_data["user_role"] == "mortgage_advisor"
        assert response_data["answer"] == (
            "Applicants must provide income documents."
        )
        assert response_data["cited_chunk_ids"] == [
            "MORT-001-CHUNK-0"
        ]

        assert mock_graph.ainvoke.await_count == 1

    finally:
        app.dependency_overrides.clear()


def test_chat_handles_agent_execution_error(monkeypatch):
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "test-user",
        "role": "mortgage_advisor",
    }

    mock_graph = AsyncMock()
    mock_graph.ainvoke.side_effect = RuntimeError(
        "Simulated agent failure"
    )

    monkeypatch.setattr(
        "app.api.main.unified_agent_graph",
        mock_graph,
    )

    try:
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What documents are required?",
            },
        )

        assert response.status_code == 503
        assert response.json()["detail"] == (
            "The AI service is temporarily unavailable."
        )

    finally:
        app.dependency_overrides.clear()


def test_metrics_endpoint():
    response = client.get("/metrics")

    assert response.status_code == 200
    assert (
        "agentic_rag" in response.text
        or "python_info" in response.text
    )
