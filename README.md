
# Agentic RAG Workflow – Banking Training Assistant

A locally runnable Agentic AI application combining Retrieval-Augmented Generation (RAG), hybrid search, LangGraph orchestration, MCP tools, JWT authentication, and production-oriented observability.

This project demonstrates how to build a secure, role-aware AI assistant that can retrieve information from authorized documents, invoke external tools, and verify generated answers against supporting evidence.

> **Important:** This is an interview-training project. All banking policies and calculations are fictional. It is not an actual banking system and must not be used for financial decisions.

## 1. Key Features

### Agentic RAG
- Document ingestion, cleaning, and chunking.
- Local embeddings using Sentence Transformers.
- ChromaDB vector storage.
- Hybrid retrieval using vector search and BM25.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Relevance grading and retrieval retries.
- Grounded answer generation with citations.
- Answer verification and fail-closed fallback behavior.

### Agent orchestration
- LangGraph workflow orchestration.
- Intent classification and conditional routing.
- RAG-only, tool-only, combined, and out-of-scope workflows.
- Structured LLM outputs.
- Bounded execution and error handling.

### MCP integration
- MCP server exposing banking training tools.
- Mortgage calculation tool.
- Mortgage document checklist tool.
- MCP client integration with the agent.
- Tool input validation, timeouts, and instrumentation.

### Security
- JWT bearer authentication.
- HS256 token validation.
- Issuer and audience validation.
- Expiration and required-claim validation.
- Role-based document access control.
- User role derived from the authenticated token.
- Request validation and fail-closed behavior.

### Observability and evaluation
- Structured JSON logging.
- Request and trace IDs.
- Prometheus metrics.
- Retrieval evaluation using Recall@K and MRR.
- MCP tool call metrics.
- Automated unit, integration, and security tests.

## 2. Architecture

```mermaid
flowchart TD
    A[Client] --> B[FastAPI]
    B --> C[JWT Authentication]
    C --> D[Request Validation]
    D --> E[LangGraph Orchestrator]

    E --> F{Intent Router}

    F -->|Knowledge question| G[RAG Workflow]
    F -->|Calculation or checklist| H[MCP Tool Agent]
    F -->|Combined request| I[Combined Workflow]
    F -->|Unsupported| J[Out of Scope]

    G --> K[Role-Aware Retrieval]
    K --> L[Vector Search]
    K --> M[BM25 Search]
    L --> N[RRF Fusion]
    M --> N
    N --> O[Cross-Encoder Reranking]
    O --> P[Relevance Grading]
    P --> Q[Answer Generation]
    Q --> R[Deterministic and LLM Verification]

    H --> S[MCP Client]
    S --> T[MCP Banking Tools]

    R --> U[Verified Response]
    T --> U
    J --> U

    U --> V[API Response]

    W[ChromaDB] --> L
    X[Ollama Local LLM] --> Q
    X --> F
    Y[Prometheus and JSON Logs] -.-> B
    Y -.-> E
