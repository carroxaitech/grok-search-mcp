"""Dual-engine Tavily and Firecrawl client for web fetching, site mapping, and extra search."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from .config import AppConfig


class FetchClient:
    """Client wrapping Tavily (extract/map/search) and Firecrawl (scrape/search)."""

    def __init__(
        self,
        config: AppConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport

    def _build_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(timeout_seconds),
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        elif self._config.grok.proxy:
            kwargs["proxy"] = self._config.grok.proxy
        return httpx.AsyncClient(**kwargs)

    async def tavily_extract(self, url: str) -> tuple[str | None, str | None]:
        """Extract markdown from a URL via Tavily Extract API."""
        if not self._config.tavily.is_available:
            return None, "Tavily 未启用或未配置 API Key"
        endpoint = f"{self._config.tavily.api_url.rstrip('/')}/extract"
        headers = {
            "Authorization": f"Bearer {self._config.tavily.api_key}",
            "Content-Type": "application/json",
        }
        body = {"urls": [url], "format": "markdown"}
        try:
            async with self._build_client(60.0) as client:
                response = await client.post(endpoint, headers=headers, json=body)
                response.raise_for_status()
                data = response.json()
                results = data.get("results") or []
                if results and isinstance(results[0], dict):
                    content = (results[0].get("raw_content") or "").strip()
                    if content:
                        return content, None
                failed = data.get("failed_results") or []
                if failed:
                    return None, f"Tavily failed_results: {failed[0]}"
                return None, "Tavily 返回空内容"
        except httpx.HTTPStatusError as exc:
            return None, f"Tavily HTTP {exc.response.status_code}: {exc.response.text[:200]}"
        except Exception as exc:
            return None, f"Tavily 请求异常: {exc}"

    async def firecrawl_scrape(self, url: str) -> tuple[str | None, str | None]:
        """Scrape markdown from a URL via Firecrawl Scrape API with progressive waitFor retries."""
        if not self._config.firecrawl.is_available:
            return None, "Firecrawl 未启用或未配置 API Key"
        endpoint = f"{self._config.firecrawl.api_url.rstrip('/')}/scrape"
        headers = {
            "Authorization": f"Bearer {self._config.firecrawl.api_key}",
            "Content-Type": "application/json",
        }
        max_attempts = max(1, self._config.retry.max_attempts)
        last_error: str | None = None

        for attempt in range(max_attempts):
            body = {
                "url": url,
                "formats": ["markdown"],
                "timeout": 60000,
                "waitFor": (attempt + 1) * 1500,
            }
            try:
                async with self._build_client(90.0) as client:
                    response = await client.post(endpoint, headers=headers, json=body)
                    response.raise_for_status()
                    data = response.json()
                    markdown = ((data.get("data") or {}).get("markdown") or "").strip()
                    if markdown:
                        return markdown, None
                    last_error = f"Firecrawl 返回空 markdown（第 {attempt + 1}/{max_attempts} 次）"
            except httpx.HTTPStatusError as exc:
                return None, f"Firecrawl HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            except Exception as exc:
                return None, f"Firecrawl 请求异常: {exc}"

        return None, last_error or "Firecrawl 返回空内容"

    async def web_fetch(self, url: str) -> str:
        """Fetch URL content using Tavily Extract first, falling back to Firecrawl Scrape."""
        if not self._config.tavily.is_available and not self._config.firecrawl.is_available:
            return "配置错误: Tavily 和 Firecrawl 均未启用或未配置 API Key，请在 ~/.grok_search_mcp/config.json 中配置。"

        errors: list[str] = []

        if self._config.tavily.is_available:
            content, err = await self.tavily_extract(url)
            if content:
                return content
            if err:
                errors.append(err)

        if self._config.firecrawl.is_available:
            content, err = await self.firecrawl_scrape(url)
            if content:
                return content
            if err:
                errors.append(err)

        detail = " | ".join(errors) if errors else "所有提取服务均未返回内容"
        return f"提取失败: {detail}"

    async def tavily_map(
        self,
        url: str,
        instructions: str = "",
        max_depth: int = 1,
        max_breadth: int = 20,
        limit: int = 50,
        timeout: int = 150,
    ) -> str:
        """Map a website's URL structure via Tavily Map API."""
        if not self._config.tavily.is_available:
            return "配置错误: Tavily 未启用或未配置 API Key，请在 ~/.grok_search_mcp/config.json 中配置 tavily.api_key。"
        endpoint = f"{self._config.tavily.api_url.rstrip('/')}/map"
        headers = {
            "Authorization": f"Bearer {self._config.tavily.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "url": url,
            "max_depth": max_depth,
            "max_breadth": max_breadth,
            "limit": limit,
            "timeout": timeout,
        }
        if instructions and instructions.strip():
            body["instructions"] = instructions.strip()

        try:
            async with self._build_client(float(timeout + 10)) as client:
                response = await client.post(endpoint, headers=headers, json=body)
                response.raise_for_status()
                data = response.json()
                return json.dumps(
                    {
                        "base_url": data.get("base_url", ""),
                        "results": data.get("results", []),
                        "response_time": data.get("response_time", 0),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
        except httpx.TimeoutException:
            return f"映射超时: 请求超过 {timeout} 秒"
        except httpx.HTTPStatusError as exc:
            return f"HTTP错误: {exc.response.status_code} - {exc.response.text[:200]}"
        except Exception as exc:
            return f"映射错误: {exc}"

    async def tavily_search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        if not self._config.tavily.is_available or max_results <= 0:
            return []
        endpoint = f"{self._config.tavily.api_url.rstrip('/')}/search"
        headers = {
            "Authorization": f"Bearer {self._config.tavily.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_raw_content": False,
            "include_answer": False,
        }
        try:
            async with self._build_client(60.0) as client:
                response = await client.post(endpoint, headers=headers, json=body)
                response.raise_for_status()
                data = response.json()
                out: list[dict[str, Any]] = []
                for item in data.get("results") or []:
                    url = (item.get("url") or "").strip()
                    if not url:
                        continue
                    entry: dict[str, Any] = {"url": url, "provider": "tavily"}
                    title = (item.get("title") or "").strip()
                    if title:
                        entry["title"] = title
                    content = (item.get("content") or "").strip()
                    if content:
                        entry["description"] = content
                    out.append(entry)
                return out
        except Exception:
            return []

    async def firecrawl_search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if not self._config.firecrawl.is_available or limit <= 0:
            return []
        endpoint = f"{self._config.firecrawl.api_url.rstrip('/')}/search"
        headers = {
            "Authorization": f"Bearer {self._config.firecrawl.api_key}",
            "Content-Type": "application/json",
        }
        body = {"query": query, "limit": limit}
        try:
            async with self._build_client(60.0) as client:
                response = await client.post(endpoint, headers=headers, json=body)
                response.raise_for_status()
                data = response.json()
                raw_data = data.get("data")
                items = raw_data.get("web", []) if isinstance(raw_data, dict) else (raw_data or [])
                out: list[dict[str, Any]] = []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    url = (item.get("url") or "").strip()
                    if not url:
                        continue
                    entry: dict[str, Any] = {"url": url, "provider": "firecrawl"}
                    title = (item.get("title") or "").strip()
                    if title:
                        entry["title"] = title
                    desc = (item.get("description") or "").strip()
                    if desc:
                        entry["description"] = desc
                    out.append(entry)
                return out
        except Exception:
            return []

    async def fetch_extra_sources(self, query: str, count: int) -> list[dict[str, Any]]:
        """Fetch supplemental sources in parallel across Firecrawl and Tavily with balanced quota."""
        if count <= 0:
            return []
        has_firecrawl = self._config.firecrawl.is_available
        has_tavily = self._config.tavily.is_available

        firecrawl_count = 0
        tavily_count = 0
        if has_firecrawl and has_tavily:
            firecrawl_count = (count + 1) // 2
            tavily_count = count - firecrawl_count
        elif has_firecrawl:
            firecrawl_count = count
        elif has_tavily:
            tavily_count = count
        else:
            return []

        tasks = []
        if firecrawl_count > 0:
            tasks.append(self.firecrawl_search(query, firecrawl_count))
        if tavily_count > 0:
            tasks.append(self.tavily_search(query, tavily_count))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        combined: list[dict[str, Any]] = []
        for batch in results:
            if isinstance(batch, list):
                combined.extend(batch)
        return combined
