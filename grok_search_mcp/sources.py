"""Source extraction (Responses structured + Chat heuristic) and session LRU cache."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import uuid
from collections import OrderedDict
from typing import Any

_URL_PATTERN = re.compile(r'https?://[^\s<>"\'`，。、；：！？》）】\)]+')
_MD_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_SOURCES_HEADING_PATTERN = re.compile(
    r"(?im)^"
    r"(?:#{1,6}\s*)?"
    r"(?:\*\*|__)?\s*"
    r"(sources?|references?|citations?|信源|参考资料|参考|引用|来源列表|来源)"
    r"\s*(?:\*\*|__)?"
    r"(?:\s*[（(][^)\n]*[)）])?"
    r"\s*[:：]?\s*$"
)
_SOURCES_FUNCTION_PATTERN = re.compile(
    r"(?im)(^|\n)\s*(sources|source|citations|citation|references|reference|citation_card|source_cards|source_card)\s*\("
)


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def extract_unique_urls(text: str) -> list[str]:
    """Extract unique HTTP(S) URLs in first-seen order."""
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_PATTERN.finditer(text or ""):
        url = match.group().rstrip(".,;:!?")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


class SourcesCache:
    """Async-safe LRU cache for session sources."""

    def __init__(self, max_size: int = 256) -> None:
        self._max_size = max_size
        self._lock = asyncio.Lock()
        self._cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    async def set(self, session_id: str, sources: list[dict[str, Any]]) -> None:
        async with self._lock:
            self._cache[session_id] = sources
            self._cache.move_to_end(session_id)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    async def get(self, session_id: str) -> list[dict[str, Any]] | None:
        async with self._lock:
            sources = self._cache.get(session_id)
            if sources is None:
                return None
            self._cache.move_to_end(session_id)
            return sources


def merge_sources(*source_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate sources by URL while preserving priority and enriching metadata."""
    index_by_url: dict[str, int] = {}
    merged: list[dict[str, Any]] = []

    for sources in source_lists:
        for item in sources or []:
            if not isinstance(item, dict):
                continue
            url = (item.get("url") or "").strip()
            if not url or not url.startswith(("http://", "https://")):
                continue

            if url in index_by_url:
                existing = merged[index_by_url[url]]
                for field_name in ("title", "description"):
                    if not existing.get(field_name) and item.get(field_name):
                        existing[field_name] = item[field_name]
                continue

            clean: dict[str, Any] = {"url": url}
            title = (item.get("title") or "").strip()
            if title and title != url:
                clean["title"] = title
            desc = (item.get("description") or "").strip()
            if desc:
                clean["description"] = desc
            provider = (item.get("provider") or "").strip()
            if provider:
                clean["provider"] = provider

            index_by_url[url] = len(merged)
            merged.append(clean)

    return merged


def extract_responses_sources(response_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract structured citations and visited pages from a /v1/responses object.

    Priority order:
    1. Inline-cited URLs (annotations with non-zero span or explicitly linked in answer prose)
    2. Pages explicitly opened by the model (`open_page`)
    3. Background citations (zero-span annotations) & search candidate URLs
    """
    inline_citations: list[dict[str, Any]] = []
    opened_sources: list[dict[str, Any]] = []
    bg_citations: list[dict[str, Any]] = []
    discovered_sources: list[dict[str, Any]] = []

    for item in response_obj.get("output") or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")

        if item_type == "message":
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                part_text = part.get("text") if isinstance(part.get("text"), str) else ""
                for title, url in _MD_LINK_PATTERN.findall(part_text):
                    url = (url or "").strip()
                    if not url.startswith(("http://", "https://")):
                        continue
                    entry: dict[str, Any] = {"url": url, "provider": "grok_citation"}
                    clean_title = (title or "").strip()
                    if clean_title and clean_title != url and not clean_title.isdigit():
                        entry["title"] = clean_title
                    inline_citations.append(entry)

                for ann in part.get("annotations") or []:
                    if not isinstance(ann, dict):
                        continue
                    url = (ann.get("url") or "").strip()
                    if not url.startswith(("http://", "https://")):
                        continue
                    end_idx = ann.get("end_index") or 0
                    is_inline = bool(end_idx > 0 or (part_text and url in part_text))
                    entry = {
                        "url": url,
                        "provider": "grok_citation" if is_inline else "grok_search",
                    }
                    title = (ann.get("title") or "").strip()
                    if title and title != url and not title.isdigit():
                        entry["title"] = title
                    if is_inline:
                        inline_citations.append(entry)
                    else:
                        bg_citations.append(entry)

        elif item_type in ("web_search_call", "x_search_call"):
            action = item.get("action")
            if not isinstance(action, dict):
                continue
            action_type = action.get("type")
            if action_type == "open_page":
                url = (action.get("url") or "").strip()
                if url.startswith(("http://", "https://")):
                    opened_sources.append({"url": url, "provider": "grok_open_page"})
            for src in action.get("sources") or []:
                if isinstance(src, dict):
                    url = (src.get("url") or "").strip()
                    if url.startswith(("http://", "https://")):
                        entry = {"url": url, "provider": "grok_search"}
                        title = (src.get("title") or "").strip()
                        if title and title != url:
                            entry["title"] = title
                        discovered_sources.append(entry)
                elif isinstance(src, str) and src.startswith(("http://", "https://")):
                    discovered_sources.append({"url": src, "provider": "grok_search"})

    return merge_sources(inline_citations, opened_sources, bg_citations, discovered_sources)


def split_answer_and_sources(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split answer prose from trailing source lists (for Chat Completions mode)."""
    raw = (text or "").strip()
    if not raw:
        return "", []

    for splitter in (
        _split_function_call_sources,
        _split_heading_sources,
        _split_details_block_sources,
        _split_tail_link_block,
    ):
        split = splitter(raw)
        if split:
            return split

    return raw, []


def _split_function_call_sources(text: str) -> tuple[str, list[dict[str, Any]]] | None:
    matches = list(_SOURCES_FUNCTION_PATTERN.finditer(text))
    if not matches:
        return None

    for match in reversed(matches):
        open_paren_idx = match.end() - 1
        extracted = _extract_balanced_call_at_end(text, open_paren_idx)
        if not extracted:
            continue
        _, args_text = extracted
        sources = _parse_sources_payload(args_text)
        if not sources:
            continue
        answer = text[: match.start()].rstrip()
        return answer, sources
    return None


def _extract_balanced_call_at_end(text: str, open_paren_idx: int) -> tuple[int, str] | None:
    if open_paren_idx < 0 or open_paren_idx >= len(text) or text[open_paren_idx] != "(":
        return None

    depth = 1
    in_string: str | None = None
    escape = False

    for idx in range(open_paren_idx + 1, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == in_string:
                in_string = None
            continue

        if ch in ("'", '"'):
            in_string = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                if text[idx + 1 :].strip():
                    return None
                return idx, text[open_paren_idx + 1 : idx]

    return None


def _split_heading_sources(text: str) -> tuple[str, list[dict[str, Any]]] | None:
    matches = list(_SOURCES_HEADING_PATTERN.finditer(text))
    if not matches:
        return None
    for match in reversed(matches):
        start = match.start()
        sources = _extract_sources_from_text(text[start:])
        if not sources:
            continue
        return text[:start].rstrip(), sources
    return None


def _split_details_block_sources(text: str) -> tuple[str, list[dict[str, Any]]] | None:
    lower = text.lower()
    close_idx = lower.rfind("</details>")
    if close_idx == -1 or text[close_idx + len("</details>") :].strip():
        return None
    open_idx = lower.rfind("<details", 0, close_idx)
    if open_idx == -1:
        return None
    sources = _extract_sources_from_text(text[open_idx : close_idx + len("</details>")])
    if len(sources) < 2:
        return None
    return text[:open_idx].rstrip(), sources


def _split_tail_link_block(text: str) -> tuple[str, list[dict[str, Any]]] | None:
    lines = text.splitlines()
    if not lines:
        return None
    idx = len(lines) - 1
    while idx >= 0 and not lines[idx].strip():
        idx -= 1
    if idx < 0:
        return None

    tail_end = idx
    link_like_count = 0
    while idx >= 0:
        line = lines[idx].strip()
        if not line:
            idx -= 1
            continue
        if not _is_link_only_line(line):
            break
        link_like_count += 1
        idx -= 1

    if link_like_count < 2:
        return None

    tail_start = idx + 1
    sources = _extract_sources_from_text("\n".join(lines[tail_start : tail_end + 1]))
    if not sources:
        return None
    return "\n".join(lines[:tail_start]).rstrip(), sources


def _is_link_only_line(line: str) -> bool:
    stripped = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", line).strip()
    if not stripped:
        return False
    return stripped.startswith(("http://", "https://")) or bool(_MD_LINK_PATTERN.search(stripped))


def _parse_sources_payload(payload: str) -> list[dict[str, Any]]:
    payload = (payload or "").strip().rstrip(";")
    if not payload:
        return []
    data: Any = None
    try:
        data = json.loads(payload)
    except Exception:
        try:
            data = ast.literal_eval(payload)
        except Exception:
            data = None
    if data is None:
        return _extract_sources_from_text(payload)
    if isinstance(data, dict):
        for key in ("sources", "citations", "references", "urls"):
            if key in data:
                return _normalize_sources(data[key])
        return _normalize_sources(data)
    return _normalize_sources(data)


def _normalize_sources(data: Any) -> list[dict[str, Any]]:
    items = list(data) if isinstance(data, (list, tuple)) else [data]
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in items:
        if isinstance(item, str):
            for url in extract_unique_urls(item):
                if url not in seen:
                    seen.add(url)
                    normalized.append({"url": url, "provider": "grok_chat"})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title, url = item[0], item[1]
            if isinstance(url, str) and url.startswith(("http://", "https://")) and url not in seen:
                seen.add(url)
                out: dict[str, Any] = {"url": url, "provider": "grok_chat"}
                if isinstance(title, str) and title.strip():
                    out["title"] = title.strip()
                normalized.append(out)
        elif isinstance(item, dict):
            url = item.get("url") or item.get("href") or item.get("link")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            out = {"url": url, "provider": "grok_chat"}
            title = item.get("title") or item.get("name") or item.get("label")
            if isinstance(title, str) and title.strip():
                out["title"] = title.strip()
            desc = item.get("description") or item.get("snippet") or item.get("content")
            if isinstance(desc, str) and desc.strip():
                out["description"] = desc.strip()
            normalized.append(out)

    return normalized


def _extract_sources_from_text(text: str) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()

    for title, url in _MD_LINK_PATTERN.findall(text or ""):
        url = (url or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        item: dict[str, Any] = {"url": url, "provider": "grok_chat"}
        if title and title.strip():
            item["title"] = title.strip()
        sources.append(item)

    for url in extract_unique_urls(text or ""):
        if url not in seen:
            seen.add(url)
            sources.append({"url": url, "provider": "grok_chat"})

    return sources
