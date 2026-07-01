"""Application settings loaded from environment variables."""

from functools import lru_cache
import os


class Settings:
    exa_api_key: str | None
    ollama_model: str
    ollama_base_url: str
    use_mock_exa: bool
    pubmed_exa_num_results: int
    trusted_research_domains: list[str]

    def __init__(self) -> None:
        self.exa_api_key = os.getenv("EXA_API_KEY")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.use_mock_exa = os.getenv("USE_MOCK_EXA", "true").lower() == "true"
        self.pubmed_exa_num_results = int(os.getenv("PUBMED_EXA_NUM_RESULTS", "8"))
        self.trusted_research_domains = _parse_csv_env(
            "TRUSTED_RESEARCH_DOMAINS",
            (
                "pubmed.ncbi.nlm.nih.gov,nejm.org,thelancet.com,nature.com,"
                "science.org,cell.com,bmj.com,jamanetwork.com,nobelprize.org"
            ),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _parse_csv_env(name: str, default: str) -> list[str]:
    return [
        value.strip()
        for value in os.getenv(name, default).split(",")
        if value.strip()
    ]
