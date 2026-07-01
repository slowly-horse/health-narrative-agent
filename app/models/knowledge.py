from pydantic import BaseModel, Field


class Source(BaseModel):
    # Tieu de tai lieu nguon, vi du PubMed title.
    title: str = ""

    # Link nguon that. Field nay nen duoc lay tu Exa result, khong de model bia.
    url: str = ""

    # PubMed ID neu parse duoc tu URL hoac Exa result.
    pmid: str | None = None


class KnowledgeNode(BaseModel):
    # ID ngan gon de sau nay update/rerank node qua nhieu turn.
    id: str

    # Ten node nguoi dung se thay trong ban do tri thuc.
    title: str

    # Giai thich ngan gon node nay noi ve gia thuyet/co che nao.
    summary: str

    # Vi du: strong, moderate, weak, unclear.
    evidence_strength: str = "unclear"

    # Vi du: high, possible, low, needs_more_info.
    relevance_to_user: str = "needs_more_info"

    # Cac nguon lien quan den node nay.
    sources: list[Source] = Field(default_factory=list)

    # Cau hoi follow-up de tinh chinh node.
    follow_up_questions: list[str] = Field(default_factory=list)


class KnowledgeMap(BaseModel):
    # Chu de tong quan cua ban do tri thuc.
    topic: str

    # Danh sach node tri thuc duoc trich xuat tu evidence.
    nodes: list[KnowledgeNode] = Field(default_factory=list)
