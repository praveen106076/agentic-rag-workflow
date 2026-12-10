
from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question for the banking policy assistant.",
    )


class ChatResponse(BaseModel):
    answer: str
    status: str
    retrieval_attempts: int
    cited_chunk_ids: list[str]
    user_role: str


class HealthResponse(BaseModel):
    status: str
    service: str
