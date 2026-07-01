from fastapi import APIRouter, HTTPException, status

from app.models.request import ResearchRequest
from app.models.response import ResearchResponse
from app.services.research_agent import run_research_agent


router = APIRouter()


@router.post("/research/pubmed", response_model=ResearchResponse)
async def research_pubmed(request: ResearchRequest) -> ResearchResponse:
    """Nhan request cua user va chay LangChain agent research tren PubMed bang Exa."""
    try:
        return await run_research_agent(request)
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
