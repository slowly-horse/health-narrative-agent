from typing import Any

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Cau hoi nghien cuu y khoa cua nguoi dung.",
        examples=["Does low ferritin cause hair loss in adult women?"],
    )
    user_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Thong tin ca nhan/lab/symptom de agent ca nhan hoa research.",
        examples=[{"ferritin": 22, "hrv_trend": -18}],
    )
    max_results: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="So ket qua PubMed toi da agent nen lay tu Exa.",
    )
