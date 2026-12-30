"""Unit tests for structured Responses source extraction and Chat heuristic splitting."""

from __future__ import annotations

import pytest

from grok_search_mcp.sources import (
    SourcesCache,
    extract_responses_sources,
    merge_sources,
    split_answer_and_sources,
)


def test_extract_responses_sources_priority_and_enrichment() -> None:
    resp = {
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "type": "search",
                    "query": "astral-sh uv latest",
                    "sources": [
                        {"type": "url", "url": "https://github.com/astral-sh/uv/releases/latest", "title": "UV Releases"},
                        {"type": "url", "url": "https://pypi.org/project/uv/"},
                    ],
                },
            },
            {
                "type": "web_search_call",
                "action": {"type": "open_page", "url": "https://github.com/astral-sh/uv/releases/latest"},
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Latest is [UV 0.14.0](https://github.com/astral-sh/uv/releases/latest).",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://blog.github.com/",
                                "start_index": 0,
                                "end_index": 0,
                                "title": "https://blog.github.com/",
                            },
                            {
                                "type": "url_citation",
                                "url": "https://github.com/astral-sh/uv/releases/latest",
                                "start_index": 10,
                                "end_index": 60,
                                "title": "1",
                            },
                        ],
                    }
                ],
            },
        ]
    }

    sources = extract_responses_sources(resp)
    assert len(sources) == 3
    # Inline-cited URL comes first, ahead of zero-span background citations
    assert sources[0]["url"] == "https://github.com/astral-sh/uv/releases/latest"
    assert sources[0]["provider"] == "grok_citation"
    assert sources[0]["title"] == "UV 0.14.0"
    assert sources[1]["url"] == "https://blog.github.com/"
    assert sources[1]["provider"] == "grok_search"
    assert sources[2]["url"] == "https://pypi.org/project/uv/"
    assert sources[2]["provider"] == "grok_search"


def test_split_answer_and_sources_heading_and_details() -> None:
    text = (
        "Answer line 1.\n\n"
        "## Sources\n"
        "- [GitHub](https://github.com/astral-sh/uv)\n"
        "- [Docs](https://docs.astral.sh/uv/)\n"
    )
    answer, sources = split_answer_and_sources(text)
    assert answer == "Answer line 1."
    assert [s["url"] for s in sources] == [
        "https://github.com/astral-sh/uv",
        "https://docs.astral.sh/uv/",
    ]

    details_text = (
        "Core answer.\n\n"
        "<details><summary>Sources</summary>\n"
        "- https://example.com/a\n"
        "- https://example.com/b\n"
        "</details>"
    )
    ans2, src2 = split_answer_and_sources(details_text)
    assert ans2 == "Core answer."
    assert len(src2) == 2


def test_merge_sources_dedup_and_enrich() -> None:
    merged = merge_sources(
        [{"url": "https://a.com", "provider": "grok_citation"}],
        [{"url": "https://a.com", "title": "Site A", "description": "Desc A", "provider": "tavily"}],
        [{"url": "https://b.com", "title": "Site B", "provider": "firecrawl"}],
    )
    assert len(merged) == 2
    assert merged[0] == {"url": "https://a.com", "provider": "grok_citation", "title": "Site A", "description": "Desc A"}
    assert merged[1]["url"] == "https://b.com"


@pytest.mark.asyncio
async def test_sources_cache_lru() -> None:
    cache = SourcesCache(max_size=2)
    await cache.set("s1", [{"url": "https://1.example"}])
    await cache.set("s2", [{"url": "https://2.example"}])
    assert await cache.get("s1") == [{"url": "https://1.example"}]
    await cache.set("s3", [{"url": "https://3.example"}])
    assert await cache.get("s2") is None
    assert await cache.get("s1") is not None
    assert await cache.get("s3") is not None
