"""Research graph that always searches Exa before asking the model.

LangGraph UI tro vao:
    ./app/services/research_agent.py:agent
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph

from app.core.config import get_settings
from app.models.knowledge import KnowledgeMap, KnowledgeNode, Source
from app.prompts.research_agent import SYSTEM_PROMPT


settings = get_settings()
EXA_LOG_PATH = Path("logs/exa_research.log")


class ResearchState(MessagesState):
    """State của graph: messages của chat + evidence lấy từ Exa."""

    # Router gắn True/False để quyết định có nên research y tế hay không.
    is_medical_question: bool

    # LangGraph sẽ giữ field này trong state sau node research.
    research_evidence: str

    # Knowledge map được extract từ evidence trước khi viết câu trả lời.
    knowledge_map: dict[str, Any]


NON_MEDICAL_RESPONSE = (
    "Tôi là một Agent hỗ trợ kiến thức y học. Vấn đề bạn đang hỏi không thuộc về lĩnh vực của tôi. Bạn hãy tham khảo những AI khác nhé. Yêu bạn "
)


def route_question(state: ResearchState) -> dict[str, bool]:
    """Node 1: dung LLM de phan loai latest user message."""
    # Router đọc raw conversation gần đây để hiểu các câu có tính ambigous như "một trong hai cái đó".
    router_messages = _recent_router_messages(state["messages"])

    # Prompt này yêu cầu model chỉ trả về "medical" hoặc "non_medical" mà không giải thích.
    router_response = model.invoke(
        [
            SystemMessage(
                content=(
                    "You are a router for a biomedical research assistant.\n"
                    "Classify whether the assistant should handle the latest user turn "
                    "as a health/medical/biomedical question.\n\n"
                    "Use the conversation context to interpret short or ambiguous latest "
                    "questions. If the latest question refers back to prior symptoms, "
                    "health concerns, labs, treatment, medication, physiology, wellness, "
                    "or mental health, classify it as medical.\n\n"
                    "Previous assistant messages are conversation context only. "
                    "Do not treat them as verified medical facts.\n\n"
                    "If the latest question clearly switches to a non-medical topic "
                    "(jobs, housing, travel, coding, finance, general trivia, etc.), "
                    "classify it as non_medical even if earlier context was medical.\n\n"
                    "Return exactly one word:\n"
                    "- medical\n"
                    "- non_medical\n\n"
                    "Do not explain."
                )
            ),
            *router_messages,
        ]
    )

    # Tách parser ra hàm riêng để thực hiện unit test mà không cần gọi LLM.
    is_medical_question = _parse_router_classification(
        str(router_response.content)
    )

    # Lưu kết quả route vào state để conditional edge dùng.
    return {"is_medical_question": is_medical_question}


def route_after_classification(state: ResearchState) -> str:
    """Choose the next node based on router result."""
    if state["is_medical_question"]:
        return "force_exa_research"
    return "reject_non_medical"


def _parse_router_classification(text: str) -> bool:
    """Parse LLM router output into True=medical, False=non-medical."""
    # Lowercase để "Medical", "MEDICAL", "medical" đều được đọc như nhau.
    classification = text.strip().lower()

    # Check non-medical trước, vì chữ "medical" nằm bên trong "non-medical".
    if re.search(r"\bnon[-_\s]?medical\b", classification):
        return False

    # Match đúng từ "medical", tránh match nhầm trong các từ dài hơn như biomedical.
    if re.search(r"\bmedical\b", classification):
        return True

    # Nếu model output không rõ ràng, mặc định là non_medical để an toàn.
    return False


def reject_non_medical(state: ResearchState) -> dict[str, list[AIMessage]]:
    """Node từ chối khi câu hỏi không thuộc miền y tế/sức khỏe."""
    return {"messages": [AIMessage(content=NON_MEDICAL_RESPONSE)]}


def search_pubmed_with_exa(question: str) -> str:
    """Always run this before the model answers."""
    # Dev mode: dùng mock để test flow mà không cần gọi Exa request.
    if settings.use_mock_exa:
        return json.dumps(_mock_exa_result(question), ensure_ascii=False)

    # Import ở đây để mock mode không cần load Exa SDK.
    from exa_py import Exa

    # Real mode: gọi Exa API thật bằng EXA_API_KEY trong .env.
    exa = Exa(api_key=settings.exa_api_key)

    # Search giới hạn trong các website domain được cấu hình trong .env.
    result = exa.search(
        question,
        type="deep",
        num_results=settings.pubmed_exa_num_results,
        include_domains=settings.trusted_research_domains,
        contents={"highlights": True, "summary": True},
    )

    # Trả về JSON string để đưa vào prompt cho model đọc.
    return json.dumps(_to_jsonable(result), ensure_ascii=False)


def force_exa_research(state: ResearchState) -> dict[str, str]:
    """Node 1: đóng gói conversation context và bắt buộc search Exa."""
    # Tạo query có cấu trúc để Exa thay được context cũ + câu hỏi mới nhất.
    # Đoạn này nên suy nghĩ thêm là liệu query kiểu này được gửi cho Exa thì nó có xử lý tốt hay không?
    # Cấu trúc query mẫu đang được gửi cho Exa có dạng sau:
    """
        "Research the latest biomedical question using the conversation context.\n\n"
        "Conversation context:\n"
        "- Tôi bị rụng tóc nhiều\n"
        "- Tôi ăn ít đạm gần đây\n"
    )
    Latest research question:
    Stress có liên quan không?"""
    # Cấu trúc này giúp Exa hiểu được câu hỏi mới nhất và các context trước đó
    # Tuy nhiên, nó cũng chưa hẳn là search query tối ưu
    # Search query tốt thường ngắn, rõ, có keyword y sinh. Ví dụ: telogen effluvium psychological stress hair loss PubMed
    question = _research_query_from_messages(state["messages"])

    # Gọi Exa/mock Exa trước khi model được phép trả lời.
    evidence = search_pubmed_with_exa(question)

    # Ghi lại query + evidence để mình nhìn thấy Exa trả về kết quả gì.
    _write_exa_log(question, evidence)

    # Lưu evidence vào state để node tiếp theo sử dụng.
    return {"research_evidence": evidence}


def extract_knowledge_nodes(state: ResearchState) -> dict[str, dict[str, Any]]:
    """Node 2: extract KnowledgeNode[] từ Exa evidence."""
    # Dua LLM vao vai tro extractor: chi tao JSON, khong viet cau tra loi cho user.
    extraction_response = model.invoke(
        [
            SystemMessage(
                content=(
                    "You extract a health knowledge map from verified research evidence.\n"
                    "Use only the evidence provided. Do not invent sources.\n"
                    "Return valid JSON only, no markdown.\n\n"
                    "JSON shape:\n"
                    "{\n"
                    '  "topic": "short topic",\n'
                    '  "nodes": [\n'
                    "    {\n"
                    '      "id": "snake_case_id",\n'
                    '      "title": "knowledge node title",\n'
                    '      "summary": "1-2 sentence explanation",\n'
                    '      "evidence_strength": "strong|moderate|weak|unclear",\n'
                    '      "relevance_to_user": "high|possible|low|needs_more_info",\n'
                    '      "source_indexes": [0],\n'
                    '      "follow_up_questions": ["question"]\n'
                    "    }\n"
                    "  ]\n"
                    "}\n"
                )
            ),
            SystemMessage(
                content=(
                    "Verified Exa evidence JSON:\n"
                    f"{state['research_evidence']}"
                )
            ),
        ]
    )

    # Parse source list bang code de URL/PMID khong phu thuoc model tu copy lai.
    sources = _sources_from_evidence(state["research_evidence"])

    # Parse JSON LLM tra ve va gan source that vao tung node.
    knowledge_map = _knowledge_map_from_model_output(
        str(extraction_response.content),
        sources,
    )

    return {"knowledge_map": knowledge_map.model_dump()}


def answer_with_research(state: ResearchState) -> dict[str, list]:
    """Node 3: goi model de viet cau tra loi tu knowledge map."""
    # Dua knowledge map da co source vao system context de model viet cau tra loi.
    system_context = (
        f"{SYSTEM_PROMPT}\n\n"
        "Verified knowledge map. Use these nodes and sources in your answer:\n"
        f"{json.dumps(state['knowledge_map'], indent=2, ensure_ascii=False)}"
    )

    # Model nhan system context + history chat that cua user/assistant.
    response = model.invoke(
        [
            SystemMessage(content=system_context),
            *state["messages"],
        ]
    )

    # Tra response ve messages de LangGraph UI hien thi assistant answer.
    return {"messages": [response]}


def _mock_exa_result(question: str) -> dict[str, Any]:
    """Fake Exa response for testing the agent without spending Exa requests."""
    return {
        "query": question,
        "mock": True,
        "results": [
            {
                "title": "Serum ferritin levels: a clinical guide in patients with hair loss",
                "url": "https://pubmed.ncbi.nlm.nih.gov/20021982/",
                "pmid": "20021982",
                "published_date": "2010-01-01",
                "summary": (
                    "This mock result represents a PubMed-indexed clinical discussion "
                    "about ferritin assessment in patients with hair loss."
                ),
                "highlights": [
                    "Low iron stores may be evaluated in diffuse hair shedding.",
                    "The evidence is mixed and ferritin thresholds vary across studies.",
                ],
            },
            {
                "title": "Iron deficiency and nonscarring alopecia in women",
                "url": "https://pubmed.ncbi.nlm.nih.gov/14708596/",
                "pmid": "14708596",
                "published_date": "2003-12-01",
                "summary": (
                    "This mock result represents research discussing associations "
                    "between iron deficiency and some forms of nonscarring alopecia."
                ),
                "highlights": [
                    "Some studies report lower ferritin in women with diffuse hair loss.",
                    "Association does not prove causation, and study quality differs.",
                ],
            },
        ],
    }


def _write_exa_log(query: str, evidence: str) -> None:
    """Write the Exa query and raw evidence so we can inspect the research step."""
    EXA_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXA_LOG_PATH.open("a", encoding="utf-8") as file:
        file.write("\n" + "=" * 70 + "\n")
        file.write("EXA RESEARCH\n")
        file.write(f"Timestamp: {datetime.now(timezone.utc).isoformat()}\n\n")
        file.write("--- QUERY SENT TO EXA ---\n")
        file.write(query + "\n\n")
        file.write("--- RAW EXA RESULT ---\n")
        file.write(_format_json_text(evidence) + "\n")
        file.write("=" * 70 + "\n")


def _format_json_text(text: str) -> str:
    """Pretty-print JSON text when possible; otherwise return the original text."""
    try:
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return text


def _sources_from_evidence(evidence: str) -> list[Source]:
    """Parse Exa result thanh danh sach Source co title/url/pmid."""
    try:
        parsed = json.loads(evidence)
    except json.JSONDecodeError:
        return []

    results = parsed.get("results", [])
    sources = []
    for result in results:
        if not isinstance(result, dict):
            continue

        url = str(result.get("url") or "")
        sources.append(
            Source(
                title=str(result.get("title") or ""),
                url=url,
                pmid=_pmid_from_url(url),
            )
        )
    return sources


def _knowledge_map_from_model_output(output: str, sources: list[Source]) -> KnowledgeMap:
    """Parse extractor JSON va attach source objects bang source_indexes."""
    data = _extract_json_object(output)

    nodes = []
    for raw_node in data.get("nodes", []):
        if not isinstance(raw_node, dict):
            continue

        # Model chi duoc chon source_indexes; code lay Source that tu Exa.
        source_indexes = raw_node.get("source_indexes", [])
        node_sources = [
            sources[index]
            for index in source_indexes
            if isinstance(index, int) and 0 <= index < len(sources)
        ]

        nodes.append(
            KnowledgeNode(
                id=str(raw_node.get("id") or "unknown"),
                title=str(raw_node.get("title") or "Untitled knowledge node"),
                summary=str(raw_node.get("summary") or ""),
                evidence_strength=str(raw_node.get("evidence_strength") or "unclear"),
                relevance_to_user=str(raw_node.get("relevance_to_user") or "needs_more_info"),
                sources=node_sources,
                follow_up_questions=[
                    str(question)
                    for question in raw_node.get("follow_up_questions", [])
                    if question
                ],
            )
        )

    return KnowledgeMap(
        topic=str(data.get("topic") or "Health research"),
        nodes=nodes,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract first JSON object tu model output, ke ca khi bi boc markdown."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {"topic": "Health research", "nodes": []}

    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {"topic": "Health research", "nodes": []}


def _pmid_from_url(url: str) -> str | None:
    """Parse PMID tu URL PubMed neu co."""
    marker = "pubmed.ncbi.nlm.nih.gov/"
    if marker not in url:
        return None

    tail = url.split(marker, 1)[1]
    pmid = tail.strip("/").split("/", 1)[0]
    return pmid or None


def _research_query_from_messages(messages: list[Any]) -> str:
    """Build a structured Exa query from conversation context + latest question."""
    # Chi lay user messages, vi assistant messages co the chua thong tin model tu suy dien.
    user_messages = []
    for message in messages:
        # LangGraph thuong dua vao BaseMessage object, nhung test/input co the la dict.
        role = _message_role(message)
        if role in {"human", "user"}:
            content = _message_content(message).strip()
            if content:
                user_messages.append(content)

    # Neu chua co user message thi tra query rong de flow khong crash.
    if not user_messages:
        return ""

    # Message cu la context nen Exa khong mat symptom/background truoc do.
    context_messages = user_messages[:-1]

    # Message moi nhat la cau hoi dang can research.
    latest_question = user_messages[-1]

    # Giu context gan day nhat de query khong phinh qua dai khi chat lau.
    recent_context = context_messages[-5:]

    # Format co cau truc tot hon viec noi tat ca thanh mot cuc text.
    if recent_context:
        context_text = "\n".join(f"- {item}" for item in recent_context)
    else:
        context_text = "- No prior user context."

    return (
        "Research the latest biomedical question using the conversation context.\n\n"
        "Conversation context:\n"
        f"{context_text}\n\n"
        "Latest research question:\n"
        f"{latest_question}"
    )


def _recent_router_messages(messages: list[Any]) -> list[Any]:
    """Keep recent user/assistant messages with their original chat roles."""
    router_messages = []
    for message in messages:
        # Router chi can conversation that, khong can system/tool/internal state.
        role = _message_role(message)
        if role not in {"human", "user", "ai", "assistant"}:
            continue

        content = _message_content(message).strip()
        if not content:
            continue

        # Neu message da la LangChain message thi giu nguyen role goc.
        if not isinstance(message, dict):
            router_messages.append(message)
            continue

        # Neu input la dict, convert ve LangChain message de model.invoke doc on dinh.
        if role in {"human", "user"}:
            router_messages.append(HumanMessage(content=content))
        else:
            router_messages.append(AIMessage(content=content))

    # Giu cua so gan day de router khong phai doc context qua dai.
    return router_messages[-8:]


def _message_role(message: Any) -> str | None:
    """Read role from either a LangChain message object or a plain dict."""
    if isinstance(message, dict):
        return message.get("type") or message.get("role")
    return getattr(message, "type", None) or getattr(message, "role", None)


def _message_content(message: Any) -> str:
    """Read content from either a LangChain message object or a plain dict."""
    if isinstance(message, dict):
        return _content_to_text(message.get("content", ""))
    return _content_to_text(getattr(message, "content", ""))


def _content_to_text(content: Any) -> str:
    """Convert plain text or LangGraph text blocks into readable text."""
    if isinstance(content, str):
        return content

    # LangGraph Studio can send content as [{"type": "text", "text": "..."}].
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            else:
                text_parts.append(str(item))
        return "\n".join(part for part in text_parts if part)

    return str(content)


def _to_jsonable(value: Any) -> Any:
    """Convert Exa SDK objects into JSON-friendly dict/list primitives."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _to_jsonable(value.model_dump())
    if hasattr(value, "__dict__"):
        return _to_jsonable(value.__dict__)
    return str(value)


model = ChatOllama(
    model=settings.ollama_model,
    base_url=settings.ollama_base_url,
    temperature=0,
)


# Build LangGraph manually de khong phu thuoc vao LLM tu quyet dinh tool call.
graph = StateGraph(ResearchState)

# Node dau tien: router phan loai cau hoi.
graph.add_node("route_question", route_question)

# Node tu choi khi cau hoi ngoai mien y te/suc khoe.
graph.add_node("reject_non_medical", reject_non_medical)

# Node research: bat buoc lay evidence tu Exa/mock Exa neu cau hoi lien quan y te.
graph.add_node("force_exa_research", force_exa_research)

# Node extract: bien Exa evidence thanh knowledge map co source links.
graph.add_node("extract_knowledge_nodes", extract_knowledge_nodes)

# Node answer: dua knowledge map vao LLM de tao answer.
graph.add_node("answer_with_research", answer_with_research)

# START -> route -> research hoac reject.
graph.add_edge(START, "route_question")
graph.add_conditional_edges(
    "route_question",
    route_after_classification,
    {
        "force_exa_research": "force_exa_research",
        "reject_non_medical": "reject_non_medical",
    },
)
graph.add_edge("force_exa_research", "extract_knowledge_nodes")
graph.add_edge("extract_knowledge_nodes", "answer_with_research")
graph.add_edge("answer_with_research", END)
graph.add_edge("reject_non_medical", END)

# Bien nay duoc langgraph.json expose ra LangGraph Studio.
agent = graph.compile()
