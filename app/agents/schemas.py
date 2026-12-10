
from pydantic import BaseModel, Field


class RelevanceResult(BaseModel):
    is_relevant: bool = Field(
        description="Whether the evidence can help answer the user's question."
    )
    reason: str = Field(
        description="Brief explanation of the relevance decision."
    )


class AnswerResult(BaseModel):
    answer: str = Field(
        description="A concise answer supported only by the supplied evidence."
    )
    cited_chunk_ids: list[str] = Field(
        description="Chunk IDs that directly support the answer."
    )


class VerificationResult(BaseModel):
    is_supported: bool = Field(
        description="Whether every factual claim is supported by the cited evidence."
    )
    reason: str = Field(
        description="Brief explanation of the verification decision."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Specific claims that are unsupported or contradicted by the evidence."
    )
