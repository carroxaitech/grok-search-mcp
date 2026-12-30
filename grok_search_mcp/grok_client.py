"""Dual-protocol adaptive Grok client supporting /v1/responses and /v1/chat/completions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential
from tenacity.wait import wait_base

from .config import AppConfig, apply_model_suffix
from .prompts import CHAT_SEARCH_PROMPT, RESPONSES_SEARCH_PROMPT, build_user_input
from .sources import extract_responses_sources, extract_unique_urls, merge_sources, split_answer_and_sources

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
ENDPOINT_FALLBACK_STATUS_CODES = {404, 405, 501}

# Process-wide capability memory keyed by (api_url, model) -> "responses" | "responses_web_only" | "chat"
_CAPABILITY_CACHE: dict[tuple[str, str], str] = {}


def clear_capability_cache() -> None:
    """Reset the adaptive protocol capability cache (useful in tests or after config changes)."""
    _CAPABILITY_CACHE.clear()


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (httpx.TimeoutException, httpx.NetworkError, httpx.ConnectError, httpx.RemoteProtocolError),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


class _WaitWithRetryAfter(wait_base):
    """Respect HTTP 429 Retry-After header, otherwise use jittered exponential backoff."""

    def __init__(self, multiplier: float, max_wait: int) -> None:
        self._base_wait = wait_random_exponential(multiplier=multiplier, max=max_wait)
        self._protocol_error_base = 3.0

    def __call__(self, retry_state: Any) -> float:
        if retry_state.outcome and retry_state.outcome.failed:
            exc = retry_state.outcome.exception()
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                retry_after = self._parse_retry_after(exc.response)
                if retry_after is not None:
                    return retry_after
            if isinstance(exc, httpx.RemoteProtocolError):
                return float(self._base_wait(retry_state)) + self._protocol_error_base
        return float(self._base_wait(retry_state))

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float | None:
        header = (response.headers.get("Retry-After") or "").strip()
        if not header:
            return None
        if header.isdigit():
            return float(header)
        try:
            retry_dt = parsedate_to_datetime(header)
            if retry_dt.tzinfo is None:
                retry_dt = retry_dt.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_dt - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


@dataclass
class GrokSearchResult:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    api_mode_used: str = "responses"
    model_echo: str = ""
    web_search_calls: int = 0
    x_search_calls: int = 0
    x_posts_fetched: int = 0
    tools_requested: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)

    def to_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "api_mode": self.api_mode_used,
            "model": self.model_echo,
            "tools_requested": self.tools_requested,
        }
        if self.api_mode_used == "responses":
            stats["web_search_calls"] = self.web_search_calls
            stats["x_search_calls"] = self.x_search_calls
            if self.x_posts_fetched:
                stats["x_posts_fetched"] = self.x_posts_fetched
        return stats


def _should_prefer_chat(api_url: str, model: str) -> bool:
    return "openrouter" in (api_url or "").lower() or ":online" in (model or "").lower()


def _extract_response_text(response_obj: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in response_obj.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content_part in item.get("content") or []:
            if isinstance(content_part, dict):
                text = content_part.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
    return "\n".join(parts).strip()


def _extract_tool_counts(response_obj: dict[str, Any]) -> tuple[int, int, int]:
    usage = response_obj.get("usage")
    if isinstance(usage, dict):
        details = usage.get("server_side_tool_usage_details")
        if isinstance(details, dict):
            web_calls = int(details.get("web_search_calls") or 0)
            x_calls = int(details.get("x_search_calls") or 0)
            x_posts = int(details.get("x_posts_fetched") or 0)
            return web_calls, x_calls, x_posts

    web_calls = 0
    x_calls = 0
    for item in response_obj.get("output") or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "web_search_call":
            web_calls += 1
        elif item_type == "x_search_call":
            x_calls += 1
    return web_calls, x_calls, 0


class GrokClient:
    """Adaptive HTTP client for Grok Responses API and OpenAI-compatible Chat Completions."""

    def __init__(
        self,
        config: AppConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport

    def _build_client(self, timeout_seconds: float | None = None) -> httpx.AsyncClient:
        read_timeout = timeout_seconds if timeout_seconds is not None else self._config.grok.timeout_seconds
        timeout = httpx.Timeout(connect=10.0, read=read_timeout, write=15.0, pool=None)
        kwargs: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": True,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        elif self._config.grok.proxy:
            kwargs["proxy"] = self._config.grok.proxy
        return httpx.AsyncClient(**kwargs)

    def _auth_headers(self, accept_sse: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._config.grok.api_key}",
            "Content-Type": "application/json",
        }
        if accept_sse:
            headers["Accept"] = "text/event-stream"
        return headers

    async def list_models(self) -> tuple[list[str], float, str | None]:
        """Query GET /models for connectivity test and model discovery."""
        self._config.grok.validate()
        url = f"{self._config.grok.api_url.rstrip('/')}/models"
        start = time.monotonic()
        try:
            async with self._build_client(timeout_seconds=15.0) as client:
                response = await client.get(url, headers=self._auth_headers())
                elapsed_ms = round((time.monotonic() - start) * 1000, 2)
                if response.status_code != 200:
                    return [], elapsed_ms, f"HTTP {response.status_code}: {response.text[:200]}"
                data = response.json()
                models = [
                    item["id"]
                    for item in (data or {}).get("data", []) or []
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                ]
                return models, elapsed_ms, None
        except httpx.TimeoutException:
            elapsed_ms = round((time.monotonic() - start) * 1000, 2)
            return [], elapsed_ms, "请求超时（15秒），请检查网络连接或 API URL"
        except httpx.RequestError as exc:
            elapsed_ms = round((time.monotonic() - start) * 1000, 2)
            return [], elapsed_ms, f"网络错误: {exc}"
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - start) * 1000, 2)
            return [], elapsed_ms, f"未知错误: {exc}"

    async def search(
        self,
        query: str,
        platform: str = "",
        allowed_domains: list[str] | None = None,
        model_override: str = "",
    ) -> GrokSearchResult:
        """Execute a web/X search using the configured or auto-detected protocol."""
        self._config.grok.validate()
        api_url = self._config.grok.api_url.rstrip("/")
        raw_model = (model_override or self._config.grok.model).strip()
        api_mode = self._config.grok.api_mode

        if api_mode == "chat":
            return await self._search_chat(
                api_url=api_url,
                model=apply_model_suffix(api_url, raw_model),
                query=query,
                platform=platform,
                allowed_domains=allowed_domains,
            )

        if api_mode == "responses":
            return await self._search_responses_with_tool_fallback(
                api_url=api_url,
                model=raw_model,
                query=query,
                platform=platform,
                allowed_domains=allowed_domains,
                allow_chat_fallback=False,
            )

        # api_mode == "auto"
        if _should_prefer_chat(api_url, raw_model):
            return await self._search_chat(
                api_url=api_url,
                model=apply_model_suffix(api_url, raw_model),
                query=query,
                platform=platform,
                allowed_domains=allowed_domains,
            )

        cache_key = (api_url, raw_model)
        cached_cap = _CAPABILITY_CACHE.get(cache_key)
        if cached_cap == "chat":
            return await self._search_chat(
                api_url=api_url,
                model=apply_model_suffix(api_url, raw_model),
                query=query,
                platform=platform,
                allowed_domains=allowed_domains,
            )

        return await self._search_responses_with_tool_fallback(
            api_url=api_url,
            model=raw_model,
            query=query,
            platform=platform,
            allowed_domains=allowed_domains,
            allow_chat_fallback=True,
            force_web_only=(cached_cap == "responses_web_only"),
        )

    async def _search_responses_with_tool_fallback(
        self,
        api_url: str,
        model: str,
        query: str,
        platform: str,
        allowed_domains: list[str] | None,
        allow_chat_fallback: bool,
        force_web_only: bool = False,
    ) -> GrokSearchResult:
        enable_web = self._config.grok.enable_web_search
        enable_x = self._config.grok.enable_x_search and not force_web_only
        cache_key = (api_url, model)

        try:
            result = await self._search_responses(
                api_url=api_url,
                model=model,
                query=query,
                platform=platform,
                allowed_domains=allowed_domains,
                enable_web=enable_web,
                enable_x=enable_x,
            )
            if allow_chat_fallback and cache_key not in _CAPABILITY_CACHE:
                _CAPABILITY_CACHE[cache_key] = "responses_web_only" if force_web_only else "responses"
            return result
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            err_body = (exc.response.text or "").lower()

            # Case 1: Endpoint itself does not exist / not implemented -> fall back to chat in auto mode
            if status in ENDPOINT_FALLBACK_STATUS_CODES:
                if allow_chat_fallback:
                    _CAPABILITY_CACHE[cache_key] = "chat"
                    return await self._search_chat(
                        api_url=api_url,
                        model=apply_model_suffix(api_url, model),
                        query=query,
                        platform=platform,
                        allowed_domains=allowed_domains,
                    )
                raise

            # Case 2: 400/422 where x_search or allowed_domains may not be supported -> retry with web_search only
            if status in (400, 422) and enable_web and (enable_x or allowed_domains):
                try:
                    result = await self._search_responses(
                        api_url=api_url,
                        model=model,
                        query=query,
                        platform=platform,
                        allowed_domains=None,
                        enable_web=True,
                        enable_x=False,
                    )
                    if allow_chat_fallback and "x_search" in err_body:
                        _CAPABILITY_CACHE[cache_key] = "responses_web_only"
                    return result
                except httpx.HTTPStatusError:
                    if allow_chat_fallback:
                        _CAPABILITY_CACHE[cache_key] = "chat"
                        return await self._search_chat(
                            api_url=api_url,
                            model=apply_model_suffix(api_url, model),
                            query=query,
                            platform=platform,
                            allowed_domains=allowed_domains,
                        )
                    raise

            # Case 3: 400/422 on responses in auto mode -> try chat fallback
            if status in (400, 422) and allow_chat_fallback:
                _CAPABILITY_CACHE[cache_key] = "chat"
                return await self._search_chat(
                    api_url=api_url,
                    model=apply_model_suffix(api_url, model),
                    query=query,
                    platform=platform,
                    allowed_domains=allowed_domains,
                )

            raise

    async def _search_responses(
        self,
        api_url: str,
        model: str,
        query: str,
        platform: str,
        allowed_domains: list[str] | None,
        enable_web: bool,
        enable_x: bool,
    ) -> GrokSearchResult:
        tools: list[dict[str, Any]] = []
        tools_requested: list[str] = []
        if enable_web:
            web_tool: dict[str, Any] = {"type": "web_search"}
            if allowed_domains:
                web_tool["allowed_domains"] = allowed_domains
            tools.append(web_tool)
            tools_requested.append("web_search")
        if enable_x:
            tools.append({"type": "x_search"})
            tools_requested.append("x_search")

        payload: dict[str, Any] = {
            "model": model,
            "instructions": RESPONSES_SEARCH_PROMPT,
            "input": build_user_input(query, platform=platform, allowed_domains=allowed_domains),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        completed_obj, streamed_text = await self._execute_responses_stream(
            url=f"{api_url}/responses",
            payload=payload,
        )

        if completed_obj is not None:
            answer = _extract_response_text(completed_obj) or streamed_text.strip()
            sources = extract_responses_sources(completed_obj)
            if not sources and answer:
                sources = [{"url": u, "provider": "grok_inline"} for u in extract_unique_urls(answer)]
            web_calls, x_calls, x_posts = _extract_tool_counts(completed_obj)
            return GrokSearchResult(
                answer=answer,
                sources=sources,
                api_mode_used="responses",
                model_echo=str(completed_obj.get("model") or model),
                web_search_calls=web_calls,
                x_search_calls=x_calls,
                x_posts_fetched=x_posts,
                tools_requested=tools_requested,
                usage=completed_obj.get("usage") if isinstance(completed_obj.get("usage"), dict) else {},
            )

        answer = streamed_text.strip()
        sources = [{"url": u, "provider": "grok_inline"} for u in extract_unique_urls(answer)]
        return GrokSearchResult(
            answer=answer,
            sources=sources,
            api_mode_used="responses",
            model_echo=model,
            tools_requested=tools_requested,
        )

    async def _execute_responses_stream(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str]:
        retry_cfg = self._config.retry
        async with self._build_client() as client:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(retry_cfg.max_attempts + 1),
                wait=_WaitWithRetryAfter(retry_cfg.multiplier, retry_cfg.max_wait),
                retry=retry_if_exception(_is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    async with client.stream(
                        "POST",
                        url,
                        headers=self._auth_headers(accept_sse=True),
                        json=payload,
                    ) as response:
                        if response.status_code >= 400:
                            await response.aread()
                            response.raise_for_status()
                        return await self._parse_responses_stream(response)
        return None, ""

    async def _parse_responses_stream(
        self,
        response: httpx.Response,
    ) -> tuple[dict[str, Any] | None, str]:
        deltas: list[str] = []
        completed_obj: dict[str, Any] | None = None
        raw_lines: list[str] = []

        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line:
                continue
            raw_lines.append(line)

            if not line.startswith("data:"):
                continue
            body = line[5:].lstrip()
            if not body or body == "[DONE]":
                continue
            try:
                event = json.loads(body)
            except json.JSONDecodeError:
                continue

            if not isinstance(event, dict):
                continue

            event_type = event.get("type")
            if event_type == "response.output_text.delta":
                delta = event.get("delta")
                if isinstance(delta, str):
                    deltas.append(delta)
            elif event_type == "response.completed":
                resp_data = event.get("response")
                if isinstance(resp_data, dict):
                    completed_obj = resp_data
            elif event_type in ("response.failed", "error"):
                err_obj = event.get("error") or (event.get("response") or {}).get("error")
                raise RuntimeError(f"Grok Responses API error: {err_obj or event}")
            elif event.get("object") == "response" and "output" in event:
                completed_obj = event

        # Non-streaming JSON fallback when upstream ignores stream=True
        if completed_obj is None and not deltas and raw_lines:
            try:
                parsed = json.loads("".join(raw_lines))
                if isinstance(parsed, dict) and (parsed.get("object") == "response" or "output" in parsed):
                    completed_obj = parsed
            except json.JSONDecodeError:
                pass

        return completed_obj, "".join(deltas)

    async def _search_chat(
        self,
        api_url: str,
        model: str,
        query: str,
        platform: str,
        allowed_domains: list[str] | None,
    ) -> GrokSearchResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": CHAT_SEARCH_PROMPT},
                {"role": "user", "content": build_user_input(query, platform=platform, allowed_domains=allowed_domains)},
            ],
            "stream": True,
        }

        raw_text, model_echo, top_citations, usage = await self._execute_chat_stream(
            url=f"{api_url}/chat/completions",
            payload=payload,
        )

        answer, parsed_sources = split_answer_and_sources(raw_text)
        citation_entries = [
            {"url": u, "provider": "grok_citation"}
            for u in top_citations
            if isinstance(u, str) and u.startswith(("http://", "https://"))
        ]
        all_sources = merge_sources(citation_entries, parsed_sources)
        return GrokSearchResult(
            answer=answer,
            sources=all_sources,
            api_mode_used="chat",
            model_echo=model_echo or model,
            tools_requested=[],
            usage=usage,
        )

    async def _execute_chat_stream(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        retry_cfg = self._config.retry
        async with self._build_client() as client:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(retry_cfg.max_attempts + 1),
                wait=_WaitWithRetryAfter(retry_cfg.multiplier, retry_cfg.max_wait),
                retry=retry_if_exception(_is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    async with client.stream(
                        "POST",
                        url,
                        headers=self._auth_headers(accept_sse=True),
                        json=payload,
                    ) as response:
                        if response.status_code >= 400:
                            await response.aread()
                            response.raise_for_status()
                        return await self._parse_chat_stream(response)
        return "", "", [], {}

    async def _parse_chat_stream(
        self,
        response: httpx.Response,
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        chunks: list[str] = []
        raw_lines: list[str] = []
        model_echo = ""
        citations: list[str] = []
        usage: dict[str, Any] = {}

        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line:
                continue
            raw_lines.append(line)

            if not line.startswith("data:"):
                continue
            body = line[5:].lstrip()
            if not body or body == "[DONE]":
                continue
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            if isinstance(data.get("model"), str):
                model_echo = data["model"]
            if isinstance(data.get("citations"), list):
                citations = [c for c in data["citations"] if isinstance(c, str)]
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]

            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str):
                    chunks.append(content)

        if not chunks and raw_lines:
            try:
                full = json.loads("".join(raw_lines))
                if isinstance(full, dict):
                    if isinstance(full.get("model"), str):
                        model_echo = full["model"]
                    if isinstance(full.get("citations"), list):
                        citations = [c for c in full["citations"] if isinstance(c, str)]
                    if isinstance(full.get("usage"), dict):
                        usage = full["usage"]
                    choices = full.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message") or {}
                        content = msg.get("content")
                        if isinstance(content, str):
                            chunks.append(content)
            except json.JSONDecodeError:
                pass

        return "".join(chunks), model_echo, citations, usage
