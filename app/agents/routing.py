from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["rag", "tool", "both", "out_of_scope"] = Field(
        description=(
            "The workflow route: rag for banking policy questions, "
            "tool for calculations or structured tool requests, "
            "both when both are needed, and out_of_scope for unrelated questions."
        )
    )

    reason: str = Field(
        description="A brief explanation for selecting the route."
    )