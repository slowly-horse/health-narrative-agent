"""Simple Ollama proxy for learning what LangChain sends to the model.

Run:
    venv/bin/python scripts/ollama_proxy.py

Then run LangGraph with:
    OLLAMA_BASE_URL=http://127.0.0.1:11435 venv/bin/langgraph dev
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response


# Ollama thật thường chạy ở port 11434.
OLLAMA_TARGET_URL = os.getenv("OLLAMA_TARGET_URL", "http://127.0.0.1:11434")

# Proxy của mình chạy ở port 11435 để đứng giữa LangChain và Ollama.
PROXY_HOST = os.getenv("OLLAMA_PROXY_HOST", "127.0.0.1")
PROXY_PORT = int(os.getenv("OLLAMA_PROXY_PORT", "11435"))
LOG_PATH = Path(os.getenv("OLLAMA_PROXY_LOG_PATH", "logs/ollama_proxy.log"))

app = FastAPI(title="Simple Ollama Proxy")


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy_to_ollama(path: str, request: Request) -> Response:
    """Receive LangChain's request, print it, forward it to Ollama, print response."""
    body = await request.body()
    target_url = f"{OLLAMA_TARGET_URL}/{path}"

    print_request(request, body, target_url)
    write_request(request, body, target_url)

    async with httpx.AsyncClient(timeout=None) as client:
        ollama_response = await client.request(
            method=request.method,
            url=target_url,
            params=request.query_params,
            headers=forward_headers(request),
            content=body,
        )

    print_response(ollama_response)
    write_response(ollama_response)

    return Response(
        content=ollama_response.content,
        status_code=ollama_response.status_code,
        headers=response_headers(ollama_response),
        media_type=ollama_response.headers.get("content-type"),
    )


def print_request(request: Request, body: bytes, target_url: str) -> None:
    print("\n" + "=" * 70)
    print("OLLAMA REQUEST")
    print(f"Method: {request.method}")
    print(f"URL from client: {request.url}")
    print(f"Forward to: {target_url}")

    print("\n--- HEADERS ---")
    for key, value in request.headers.items():
        print(f"{key}: {value}")

    print("\n--- BODY ---")
    print(format_body(body))
    print("=" * 70 + "\n")


def print_response(response: httpx.Response) -> None:
    print("\n" + "-" * 70)
    print("OLLAMA RESPONSE")
    print(f"Status: {response.status_code}")

    print("\n--- HEADERS ---")
    for key, value in response.headers.items():
        print(f"{key}: {value}")

    print("\n--- BODY ---")
    print(format_ollama_response_body(response.content))
    print("-" * 70 + "\n")


def write_request(request: Request, body: bytes, target_url: str) -> None:
    write_log_block(
        "OLLAMA REQUEST",
        [
            f"Method: {request.method}",
            f"URL from client: {request.url}",
            f"Forward to: {target_url}",
            "",
            "--- HEADERS ---",
            *[f"{key}: {value}" for key, value in request.headers.items()],
            "",
            "--- BODY ---",
            format_body(body),
        ],
        marker="=",
    )


def write_response(response: httpx.Response) -> None:
    write_log_block(
        "OLLAMA RESPONSE",
        [
            f"Status: {response.status_code}",
            "",
            "--- HEADERS ---",
            *[f"{key}: {value}" for key, value in response.headers.items()],
            "",
            "--- BODY ---",
            format_ollama_response_body(response.content),
        ],
        marker="-",
    )


def write_log_block(title: str, lines: list[str], marker: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    divider = marker * 70
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(f"\n{divider}\n")
        file.write(f"{title}\n")
        file.write("\n".join(lines))
        file.write(f"\n{divider}\n")


def format_body(body: bytes) -> str:
    if not body:
        return "<empty>"

    text = body.decode("utf-8", errors="replace")

    try:
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        # Ollama streaming responses are often newline-delimited JSON.
        formatted_lines = []
        for line in text.splitlines():
            try:
                parsed_line = json.loads(line)
                formatted_lines.append(json.dumps(parsed_line, indent=2, ensure_ascii=False))
            except json.JSONDecodeError:
                formatted_lines.append(line)
        return "\n".join(formatted_lines)


def format_ollama_response_body(body: bytes) -> str:
    if not body:
        return "<empty>"

    text = body.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return format_body(body)

    content_chunks = []
    thinking_chunks = []
    tool_calls = []
    final_payload = None

    for line in lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return format_body(body)

        final_payload = payload
        message = payload.get("message")
        if isinstance(message, dict):
            if isinstance(message.get("thinking"), str):
                thinking_chunks.append(message["thinking"])
            if isinstance(message.get("reasoning"), str):
                thinking_chunks.append(message["reasoning"])
            if isinstance(message.get("content"), str):
                content_chunks.append(message["content"])
            if isinstance(message.get("tool_calls"), list):
                tool_calls.extend(message["tool_calls"])

        if isinstance(payload.get("thinking"), str):
            thinking_chunks.append(payload["thinking"])
        if isinstance(payload.get("reasoning"), str):
            thinking_chunks.append(payload["reasoning"])
        if isinstance(payload.get("response"), str):
            content_chunks.append(payload["response"])

    if not content_chunks and not thinking_chunks:
        return format_body(body)

    content = "".join(content_chunks)
    inline_thinking, content_without_thinking = split_inline_thinking(content)
    if inline_thinking:
        thinking_chunks.insert(0, inline_thinking)
        content = content_without_thinking

    summary = {
        "streamed": True,
        "model_returned_tool_calls": bool(tool_calls),
        "tool_calls": tool_calls,
        "content_chunks": len(content_chunks),
        "thinking_chunks": len(thinking_chunks),
        "thinking": "".join(thinking_chunks),
        "content": content,
        "done": final_payload.get("done") if isinstance(final_payload, dict) else None,
        "model": final_payload.get("model") if isinstance(final_payload, dict) else None,
    }
    return json.dumps(summary, indent=2, ensure_ascii=False)


def split_inline_thinking(content: str) -> tuple[str, str]:
    start_tag = "<think>"
    end_tag = "</think>"
    start = content.find(start_tag)
    end = content.find(end_tag)
    if start == -1 or end == -1 or end < start:
        return "", content

    thinking_start = start + len(start_tag)
    thinking = content[thinking_start:end].strip()
    answer = (content[:start] + content[end + len(end_tag) :]).strip()
    return thinking, answer


def forward_headers(request: Request) -> dict[str, str]:
    """Forward useful headers, but let httpx calculate host/content-length."""
    skip = {"host", "content-length", "connection"}
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in skip
    }


def response_headers(response: httpx.Response) -> dict[str, str]:
    """Return headers that are safe to send back from this proxy."""
    skip = {"content-length", "transfer-encoding", "connection", "content-encoding"}
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in skip
    }


if __name__ == "__main__":
    write_log_block(
        "OLLAMA PROXY STARTED",
        [
            f"Proxy: http://{PROXY_HOST}:{PROXY_PORT}",
            f"Forwarding to: {OLLAMA_TARGET_URL}",
            "Response formatter: streaming chunks are summarized into one content field.",
        ],
        marker="*",
    )
    uvicorn.run(app, host=PROXY_HOST, port=PROXY_PORT)
