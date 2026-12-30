"""Unit tests for GrokClient dual-protocol Responses/Chat execution and auto-downgrade."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from grok_search_mcp.config import AppConfig, GrokConfig, RetryConfig
from grok_search_mcp.grok_client import GrokClient, clear_capability_cache


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_capability_cache()


def _make_config(
    api_url: str = "https://api.example.com/v1",
    model: str = "grok-search",
    api_mode: str = "auto",
) -> AppConfig:
    return AppConfig(
        grok=GrokConfig(
            api_url=api_url,
            api_key="sk-test-key-1234",
            model=model,
            api_mode=api_mode,  # type: ignore[arg-type]
            enable_web_search=True,
            enable_x_search=True,
        ),
        retry=RetryConfig(max_attempts=2, multiplier=0.01, max_wait=1),
    )


@pytest.mark.asyncio
async def test_responses_sse_stream_parses_text_citations_and_stats() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        completed_response = {
            "id": "resp_1",
            "object": "response",
            "model": "grok-4.7-build-fast",
            "status": "completed",
            "output": [
                {
                    "type": "web_search_call",
                    "action": {
                        "type": "open_page",
                        "url": "https://github.com/astral-sh/uv/releases/latest",
                    },
                },
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "uv latest is 0.14.0.",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url": "https://github.com/astral-sh/uv/releases/latest",
                                    "start_index": 0,
                                    "end_index": 20,
                                    "title": "Release 0.14.0",
                                }
                            ],
                        }
                    ],
                },
            ],
            "usage": {
                "server_side_tool_usage_details": {
                    "web_search_calls": 3,
                    "x_search_calls": 1,
                    "x_posts_fetched": 5,
                }
            },
        }
        sse_body = (
            'data: {"type":"response.output_text.delta","delta":"uv latest "}\n\n'
            'data: {"type":"response.output_text.delta","delta":"is 0.14.0."}\n\n'
            f'data: {json.dumps({"type": "response.completed", "response": completed_response})}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse_body, headers={"Content-Type": "text/event-stream"})

    client = GrokClient(_make_config(), transport=httpx.MockTransport(handler))
    res = await client.search(
        query="uv latest version",
        platform="GitHub",
        allowed_domains=["github.com", "docs.astral.sh"],
    )

    assert captured_payload["tools"] == [
        {"type": "web_search", "allowed_domains": ["github.com", "docs.astral.sh"]},
        {"type": "x_search"},
    ]
    assert res.api_mode_used == "responses"
    assert res.model_echo == "grok-4.7-build-fast"
    assert res.answer == "uv latest is 0.14.0."
    assert res.web_search_calls == 3
    assert res.x_search_calls == 1
    assert res.x_posts_fetched == 5
    assert res.sources == [
        {
            "url": "https://github.com/astral-sh/uv/releases/latest",
            "title": "Release 0.14.0",
            "provider": "grok_citation",
        }
    ]


@pytest.mark.asyncio
async def test_auto_downgrade_x_search_to_web_only() -> None:
    calls: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        tools = body.get("tools", [])
        calls.append(tools)
        if any(t.get("type") == "x_search" for t in tools):
            return httpx.Response(400, json={"error": {"message": "unsupported tool type: x_search"}})
        return httpx.Response(
            200,
            json={
                "object": "response",
                "model": "grok-4.7",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "web-only ok"}]}],
            },
        )

    client = GrokClient(_make_config(), transport=httpx.MockTransport(handler))
    res1 = await client.search("test query")
    assert res1.answer == "web-only ok"
    assert res1.tools_requested == ["web_search"]
    assert len(calls) == 2

    # Second call remembers responses_web_only and skips x_search immediately
    res2 = await client.search("second query")
    assert res2.answer == "web-only ok"
    assert len(calls) == 3
    assert calls[2] == [{"type": "web_search"}]


@pytest.mark.asyncio
async def test_auto_downgrade_responses_404_to_chat() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/v1/responses":
            return httpx.Response(404, text="Not Found")
        sse = (
            'data: {"model":"grok-reverse","choices":[{"delta":{"content":"Answer body\\n\\n## Sources\\n- [A](https://a.example)"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})

    client = GrokClient(_make_config(), transport=httpx.MockTransport(handler))
    res1 = await client.search("test")
    assert res1.api_mode_used == "chat"
    assert res1.answer == "Answer body"
    assert res1.sources == [{"url": "https://a.example", "title": "A", "provider": "grok_chat"}]
    assert paths == ["/v1/responses", "/v1/chat/completions"]

    # Second call goes directly to chat via cache
    res2 = await client.search("test 2")
    assert res2.api_mode_used == "chat"
    assert paths == ["/v1/responses", "/v1/chat/completions", "/v1/chat/completions"]


@pytest.mark.asyncio
async def test_openrouter_prefers_chat_with_online_suffix() -> None:
    seen_model = ""
    seen_path = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_model, seen_path
        seen_path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        seen_model = body["model"]
        return httpx.Response(
            200,
            json={
                "model": seen_model,
                "choices": [{"message": {"content": "OpenRouter answer"}}],
                "citations": ["https://docs.python.org/3/"],
            },
        )

    cfg = _make_config(api_url="https://openrouter.ai/api/v1", model="x-ai/grok-4", api_mode="auto")
    client = GrokClient(cfg, transport=httpx.MockTransport(handler))
    res = await client.search("python docs")
    assert seen_path == "/api/v1/chat/completions"
    assert seen_model == "x-ai/grok-4:online"
    assert res.api_mode_used == "chat"
    assert res.sources == [{"url": "https://docs.python.org/3/", "provider": "grok_citation"}]


@pytest.mark.asyncio
async def test_retry_on_429_and_list_models() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "grok-search"}, {"id": "grok-4.7"}]})
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "object": "response",
                "model": "grok-4.7",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "recovered"}]}],
            },
        )

    client = GrokClient(_make_config(api_mode="responses"), transport=httpx.MockTransport(handler))
    models, elapsed_ms, err = await client.list_models()
    assert err is None
    assert models == ["grok-search", "grok-4.7"]
    assert elapsed_ms >= 0

    res = await client.search("retry test")
    assert attempts == 2
    assert res.answer == "recovered"
