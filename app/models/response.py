from pydantic import BaseModel, Field


class StudyCitation(BaseModel):
    title: str = ""
    url: str = ""
    published_date: str | None = None
    highlights: list[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    answer: str
    citations: list[StudyCitation] = Field(default_factory=list)
    model: str
