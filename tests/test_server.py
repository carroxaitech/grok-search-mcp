"""Unit tests for FetchClient (Tavily + Firecrawl) and MCP server tools."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from grok_search_mcp import server
from grok_search_mcp.config import (
    CONFIG_ENV_VAR,
    AppConfig,
    FirecrawlConfig,
    GrokConfig,
    RetryConfig,
    TavilyConfig,
)
from grok_search_mcp.fetch_client import FetchClient
from grok_search_mcp.grok_client import clear_capability_cache


@pytest.fixture(autouse=True)
def _reset_server_state() -> None:
    clear_capability_cache()
    server._AVAILABLE_MODELS_CACHE.clear()
    server._GROK_TRANSPORT = None
    server._FETCH_TRANSPORT = None


@pytest.mark.asyncio
async def test_fetch_client_fallback_and_balanced_extra_sources() -> None:
    firecrawl_attempts = 0
    seen_limits: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal firecrawl_attempts
        body = json.loads(request.content.decode("utf-8"))
        host = request.url.host
        path = request.url.path

        if host == "api.tavily.com" and path == "/extract":
            return httpx.Response(500, text="tavily down")
        if host == "api.firecrawl.dev" and path == "/v2/scrape":
            firecrawl_attempts += 1
            if firecrawl_attempts == 1:
                return httpx.Response(200, json={"data": {"markdown": ""}})
            return httpx.Response(200, json={"data": {"markdown": "# Scraped OK"}})
        if host == "api.tavily.com" and path == "/map":
            return httpx.Response(
                200,
                json={"base_url": body["url"], "results": ["https://docs.example.com/a"], "response_time": 0.4},
            )
        if host == "api.firecrawl.dev" and path == "/v2/search":
            seen_limits["firecrawl"] = body["limit"]
            return httpx.Response(
                200,
                json={"data": {"web": [{"url": "https://fc.example/1", "title": "FC1", "description": "d1"}]}},
            )
        if host == "api.tavily.com" and path == "/search":
            seen_limits["tavily"] = body["max_results"]
            return httpx.Response(
                200,
                json={"results": [{"url": "https://tv.example/1", "title": "TV1", "content": "c1"}]},
            )
        return httpx.Response(404)

    cfg = AppConfig(
        grok=GrokConfig(),
        tavily=TavilyConfig(enabled=True, api_key="tvly-test"),
        firecrawl=FirecrawlConfig(enabled=True, api_key="fc-test"),
        retry=RetryConfig(max_attempts=2, multiplier=0.01, max_wait=1),
    )
    client = FetchClient(cfg, transport=httpx.MockTransport(handler))

    # Tavily fails -> Firecrawl fallback retries once on empty markdown then succeeds
    fetched = await client.web_fetch("https://docs.example.com/page")
    assert fetched == "# Scraped OK"
    assert firecrawl_attempts == 2

    # Tavily Map
    mapped = json.loads(await client.tavily_map("https://docs.example.com", instructions="docs only"))
    assert mapped["results"] == ["https://docs.example.com/a"]

    # Balanced extra_sources quota across both Firecrawl & Tavily (fixes original 100%-to-firecrawl bug)
    extra = await client.fetch_extra_sources("python uv", count=5)
    assert seen_limits == {"firecrawl": 3, "tavily": 2}
    assert {item["provider"] for item in extra} == {"firecrawl", "tavily"}


@pytest.mark.asyncio
async def test_server_tools_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "grok": {
                    "api_url": "https://api.example.com/v1",
                    "api_key": "sk-test-key-12345678",
                    "model": "grok-search",
                    "api_mode": "auto",
                },
                "tavily": {"enabled": True, "api_key": "tvly-test-key-123456"},
                "firecrawl": {"enabled": True, "api_key": "fc-test-key-123456"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(cfg_file))

    def grok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "grok-search"}, {"id": "grok-4.7"}]})
        if request.url.path == "/v1/responses":
            return httpx.Response(
                200,
                json={
                    "object": "response",
                    "model": "grok-4.7-build-fast",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Verified answer from Grok.",
                                    "annotations": [
                                        {
                                            "type": "url_citation",
                                            "url": "https://github.com/astral-sh/uv",
                                            "start_index": 0,
                                            "end_index": 26,
                                            "title": "astral-sh/uv",
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    "usage": {"server_side_tool_usage_details": {"web_search_calls": 2, "x_search_calls": 0}},
                },
            )
        return httpx.Response(404)

    def fetch_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/extract":
            return httpx.Response(200, json={"results": [{"raw_content": "# Page Title\nBody"}]})
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json={"results": [{"url": "https://docs.astral.sh/uv/", "title": "UV Docs", "content": "Fast"}]},
            )
        if request.url.path == "/v2/search":
            return httpx.Response(
                200,
                json={"data": {"web": [{"url": "https://pypi.org/project/uv/", "title": "PyPI uv", "description": "pkg"}]}},
            )
        return httpx.Response(404)

    server._GROK_TRANSPORT = httpx.MockTransport(grok_handler)
    server._FETCH_TRANSPORT = httpx.MockTransport(fetch_handler)

    # 1. Planning workflow (Level 1)
    p1 = json.loads(
        await server.plan_intent(
            thought="distill",
            core_question="check uv",
            query_type="factual",
            time_sensitivity="recent",
        )
    )
    sid = p1["session_id"]
    await server.plan_complexity(
        session_id=sid,
        thought="simple",
        level=1,
        estimated_sub_queries=1,
        estimated_tool_calls=1,
        justification="one fact",
    )
    p3 = json.loads(
        await server.plan_sub_query(
            session_id=sid,
            thought="sq1",
            id="sq1",
            goal="latest version",
            expected_output="tag",
            boundary="uv only",
        )
    )
    assert p3["plan_complete"] is True

    # 2. web_search + get_sources
    search_res = await server.web_search(query="uv latest", extra_sources=2)
    assert search_res["content"] == "Verified answer from Grok."
    assert search_res["sources_count"] == 3
    assert search_res["search_stats"]["web_search_calls"] == 2

    sources_res = await server.get_sources(search_res["session_id"])
    assert sources_res["sources_count"] == 3
    assert {s["provider"] for s in sources_res["sources"]} == {"grok_citation", "tavily", "firecrawl"}

    # 3. web_fetch
    md = await server.web_fetch("https://docs.astral.sh/uv/")
    assert md == "# Page Title\nBody"

    # 4. get_config_info + switch_model
    cfg_info = json.loads(await server.get_config_info())
    assert cfg_info["connection_test"]["status"] == "✅ 连接成功"
    assert "grok-4.7" in cfg_info["connection_test"]["available_models"]

    sw = json.loads(await server.switch_model("grok-4.7"))
    assert sw["status"] == "✅ 成功"
    assert sw["current_model"] == "grok-4.7"

    # 5. toggle_builtin_tools in isolated tmp repo
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    t_on = json.loads(await server.toggle_builtin_tools("on"))
    assert t_on["blocked"] is True
    t_off = json.loads(await server.toggle_builtin_tools("off"))
    assert t_off["blocked"] is False
