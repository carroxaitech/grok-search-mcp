"""FastMCP stdio server for grok-search-mcp."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .config import AppConfig, load_config, save_model
from .fetch_client import FetchClient
from .grok_client import GrokClient, clear_capability_cache
from .planning import engine as planning_engine
from .planning import split_csv
from .sources import SourcesCache, merge_sources, new_session_id

mcp = FastMCP("grok-search-mcp")

_SOURCES_CACHE = SourcesCache(max_size=256)
_AVAILABLE_MODELS_CACHE: dict[tuple[str, str], list[str]] = {}
_AVAILABLE_MODELS_LOCK = asyncio.Lock()

# Injectable transport hooks for unit tests
_GROK_TRANSPORT: httpx.AsyncBaseTransport | None = None
_FETCH_TRANSPORT: httpx.AsyncBaseTransport | None = None


def _get_grok_client(cfg: AppConfig) -> GrokClient:
    return GrokClient(cfg, transport=_GROK_TRANSPORT)


def _get_fetch_client(cfg: AppConfig) -> FetchClient:
    return FetchClient(cfg, transport=_FETCH_TRANSPORT)


async def _get_available_models_cached(cfg: AppConfig) -> list[str]:
    key = (cfg.grok.api_url, cfg.grok.api_key)
    async with _AVAILABLE_MODELS_LOCK:
        if key in _AVAILABLE_MODELS_CACHE:
            return _AVAILABLE_MODELS_CACHE[key]

    models, _, err = await _get_grok_client(cfg).list_models()
    if err:
        models = []

    async with _AVAILABLE_MODELS_LOCK:
        _AVAILABLE_MODELS_CACHE[key] = models
    return models


@mcp.tool(
    name="web_search",
    description="""
    Before using this tool, please use the plan_intent tool to plan the search carefully.
    Performs a deep web & X search using Grok (auto-adapts between xAI /v1/responses with native web_search+x_search and OpenAI-compatible /v1/chat/completions).

    This tool extracts structured citations/sources, caches them by session_id, and returns:
    - session_id: string (pass to get_sources to inspect the full source URL list)
    - content: string (answer prose)
    - sources_count: int
    - search_stats: dict (api_mode, model, web_search_calls, x_search_calls, tools_requested)
    """,
)
async def web_search(
    query: Annotated[str, "Clear, self-contained natural-language search query."],
    platform: Annotated[
        str,
        "Target platform to focus on (e.g., 'Twitter', 'X', 'GitHub', 'Reddit'). Leave empty for general web search.",
    ] = "",
    allowed_domains: Annotated[
        str,
        "Optional comma-separated domains to restrict web search (e.g., 'github.com,docs.astral.sh').",
    ] = "",
    model: Annotated[
        str,
        "Optional model ID override for this request only. Use ONLY when explicitly requested.",
    ] = "",
    extra_sources: Annotated[
        int,
        "Number of additional reference results from Firecrawl/Tavily. Set 0 to disable. Default 0.",
    ] = 0,
) -> dict[str, Any]:
    session_id = new_session_id()
    cfg = load_config()
    try:
        cfg.grok.validate()
    except ValueError as exc:
        await _SOURCES_CACHE.set(session_id, [])
        return {
            "session_id": session_id,
            "content": f"配置错误: {exc}",
            "sources_count": 0,
            "search_stats": {},
        }

    model_override = model.strip()
    if model_override:
        available = await _get_available_models_cached(cfg)
        if available and model_override not in available:
            await _SOURCES_CACHE.set(session_id, [])
            return {
                "session_id": session_id,
                "content": f"无效模型: {model_override}",
                "sources_count": 0,
                "search_stats": {},
            }

    domains = split_csv(allowed_domains)
    grok_client = _get_grok_client(cfg)
    fetch_client = _get_fetch_client(cfg)

    async def _run_grok() -> Any:
        return await grok_client.search(
            query=query,
            platform=platform,
            allowed_domains=domains or None,
            model_override=model_override,
        )

    async def _run_extra() -> list[dict[str, Any]]:
        if extra_sources <= 0:
            return []
        return await fetch_client.fetch_extra_sources(query, extra_sources)

    try:
        grok_res, extra_res = await asyncio.gather(_run_grok(), _run_extra())
    except Exception as exc:
        await _SOURCES_CACHE.set(session_id, [])
        return {
            "session_id": session_id,
            "content": f"搜索失败: {exc}",
            "sources_count": 0,
            "search_stats": {},
        }

    all_sources = merge_sources(grok_res.sources, extra_res)
    await _SOURCES_CACHE.set(session_id, all_sources)

    return {
        "session_id": session_id,
        "content": grok_res.answer,
        "sources_count": len(all_sources),
        "search_stats": grok_res.to_stats(),
    }


@mcp.tool(
    name="get_sources",
    description="""
    When you want to verify claims or inspect source URLs from a web_search response,
    pass the session_id returned by web_search to retrieve the full deduplicated source list.
    """,
)
async def get_sources(
    session_id: Annotated[str, "Session ID returned by a previous web_search call."],
) -> dict[str, Any]:
    sources = await _SOURCES_CACHE.get(session_id)
    if sources is None:
        return {
            "session_id": session_id,
            "sources": [],
            "sources_count": 0,
            "error": "session_id_not_found_or_expired",
        }
    return {
        "session_id": session_id,
        "sources": sources,
        "sources_count": len(sources),
    }


@mcp.tool(
    name="web_fetch",
    description="""
    Fetches and extracts complete content from a URL as structured Markdown.
    Uses Tavily Extract first and automatically falls back to Firecrawl Scrape on failure or empty output.
    """,
)
async def web_fetch(
    url: Annotated[str, "Valid HTTP/HTTPS web address pointing to the target page."],
) -> str:
    cfg = load_config()
    return await _get_fetch_client(cfg).web_fetch(url)


@mcp.tool(
    name="web_map",
    description="""
    Maps a website's URL structure via Tavily Map API, discovering documentation or subpages
    with optional natural-language filtering instructions.
    """,
)
async def web_map(
    url: Annotated[str, "Root URL to begin mapping (e.g., 'https://docs.example.com')."],
    instructions: Annotated[str, "Optional natural-language filter instructions for the crawler."] = "",
    max_depth: Annotated[int, Field(description="Maximum depth from the base URL.", ge=1, le=5)] = 1,
    max_breadth: Annotated[int, Field(description="Maximum links to follow per page.", ge=1, le=500)] = 20,
    limit: Annotated[int, Field(description="Total links to process before stopping.", ge=1, le=500)] = 50,
    timeout: Annotated[int, Field(description="Timeout in seconds.", ge=10, le=150)] = 150,
) -> str:
    cfg = load_config()
    return await _get_fetch_client(cfg).tavily_map(
        url=url,
        instructions=instructions,
        max_depth=max_depth,
        max_breadth=max_breadth,
        limit=limit,
        timeout=timeout,
    )


@mcp.tool(
    name="get_config_info",
    description="""
    Returns current unified grok-search-mcp configuration (secrets masked), tests Grok API connectivity
    via /models, and reports available models along with Tavily/Firecrawl configuration status.
    """,
)
async def get_config_info() -> str:
    cfg = load_config()
    info = cfg.to_masked_dict()

    test_result: dict[str, Any] = {
        "status": "未测试",
        "message": "",
        "response_time_ms": 0,
    }
    try:
        models, elapsed_ms, err = await _get_grok_client(cfg).list_models()
        test_result["response_time_ms"] = elapsed_ms
        if err is None:
            test_result["status"] = "✅ 连接成功"
            test_result["message"] = f"成功获取模型列表，共 {len(models)} 个模型"
            if models:
                test_result["available_models"] = models
        else:
            test_result["status"] = "⚠️ 连接异常"
            test_result["message"] = err
    except ValueError as exc:
        test_result["status"] = "❌ 配置错误"
        test_result["message"] = str(exc)

    info["connection_test"] = test_result
    return json.dumps(info, ensure_ascii=False, indent=2)


@mcp.tool(
    name="switch_model",
    description="""
    Switches the default Grok model and persists it to the unified config file (~/.grok_search_mcp/config.json).
    """,
)
async def switch_model(
    model: Annotated[str, "Model ID to switch to (e.g., 'grok-search', 'grok-4.7', 'grok-4.7-build-fast')."],
) -> str:
    try:
        previous_model, current_model, config_path = save_model(model)
        clear_capability_cache()
        result = {
            "status": "✅ 成功",
            "previous_model": previous_model,
            "current_model": current_model,
            "message": f"模型已从 {previous_model} 切换到 {current_model}",
            "config_file": str(config_path),
        }
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps(
            {"status": "❌ 失败", "message": f"切换模型失败: {exc}"},
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool(
    name="toggle_builtin_tools",
    description="""
    Toggle Claude Code's built-in WebSearch and WebFetch tools on/off in the current project's .claude/settings.json.
    """,
)
async def toggle_builtin_tools(
    action: Annotated[
        str,
        "Action: 'on' (block built-in WebSearch/WebFetch), 'off' (allow built-in), or 'status' (check current state).",
    ] = "status",
) -> str:
    root = Path.cwd()
    while root != root.parent and not (root / ".git").exists():
        root = root.parent

    settings_path = root / ".claude" / "settings.json"
    tools = ["WebFetch", "WebSearch"]

    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        settings = {"permissions": {"deny": []}}

    deny = settings.setdefault("permissions", {}).setdefault("deny", [])
    blocked = all(t in deny for t in tools)

    if action in ("on", "enable"):
        for tool_name in tools:
            if tool_name not in deny:
                deny.append(tool_name)
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        msg = "官方工具已禁用"
        blocked = True
    elif action in ("off", "disable"):
        deny[:] = [t for t in deny if t not in tools]
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        msg = "官方工具已启用"
        blocked = False
    else:
        msg = f"官方工具当前{'已禁用' if blocked else '已启用'}"

    return json.dumps(
        {
            "blocked": blocked,
            "deny_list": deny,
            "file": str(settings_path),
            "message": msg,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_intent",
    description="""
    Phase 1 of search planning: Analyze user intent. Call this FIRST to create a session.
    Returns session_id for subsequent phases. Required flow:
    plan_intent -> plan_complexity -> plan_sub_query(xN) -> plan_search_term(xN) -> plan_tool_mapping(xN) -> plan_execution

    Required phases depend on complexity: Level 1 = phases 1-3; Level 2 = phases 1-5; Level 3 = all 6.
    """,
)
async def plan_intent(
    thought: Annotated[str, "Reasoning for this phase"],
    core_question: Annotated[str, "Distilled core question in one sentence"],
    query_type: Annotated[str, "factual | comparative | exploratory | analytical"],
    time_sensitivity: Annotated[str, "realtime | recent | historical | irrelevant"],
    session_id: Annotated[str, "Empty for new session, or existing ID to revise"] = "",
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    domain: Annotated[str, "Specific domain if identifiable"] = "",
    premise_valid: Annotated[bool | None, "False if the question contains a flawed assumption"] = None,
    ambiguities: Annotated[str, "Comma-separated unresolved ambiguities"] = "",
    unverified_terms: Annotated[str, "Comma-separated external terms to verify"] = "",
    is_revision: Annotated[bool, "True to overwrite existing intent"] = False,
) -> str:
    data: dict[str, Any] = {
        "core_question": core_question,
        "query_type": query_type,
        "time_sensitivity": time_sensitivity,
    }
    if domain:
        data["domain"] = domain
    if premise_valid is not None:
        data["premise_valid"] = premise_valid
    if ambiguities:
        data["ambiguities"] = split_csv(ambiguities)
    if unverified_terms:
        data["unverified_terms"] = split_csv(unverified_terms)
    return json.dumps(
        planning_engine.process_phase(
            phase="intent_analysis",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data=data,
        ),
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_complexity",
    description="Phase 2: Assess search complexity (1-3). Controls required phases: Level 1 = phases 1-3; Level 2 = phases 1-5; Level 3 = all 6.",
)
async def plan_complexity(
    session_id: Annotated[str, "Session ID from plan_intent"],
    thought: Annotated[str, "Reasoning for complexity assessment"],
    level: Annotated[int, "Complexity 1-3"],
    estimated_sub_queries: Annotated[int, "Expected number of sub-queries"],
    estimated_tool_calls: Annotated[int, "Expected total tool calls"],
    justification: Annotated[str, "Why this complexity level"],
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    is_revision: Annotated[bool, "True to overwrite"] = False,
) -> str:
    if not planning_engine.get_session(session_id):
        return json.dumps({"error": f"Session '{session_id}' not found. Call plan_intent first."})
    return json.dumps(
        planning_engine.process_phase(
            phase="complexity_assessment",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data={
                "level": level,
                "estimated_sub_queries": estimated_sub_queries,
                "estimated_tool_calls": estimated_tool_calls,
                "justification": justification,
            },
        ),
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_sub_query",
    description="Phase 3: Add one sub-query. Call once per sub-query; data accumulates across calls. Set is_revision=true to replace all.",
)
async def plan_sub_query(
    session_id: Annotated[str, "Session ID from plan_intent"],
    thought: Annotated[str, "Reasoning for this sub-query"],
    id: Annotated[str, "Unique ID (e.g., 'sq1')"],
    goal: Annotated[str, "Sub-query goal"],
    expected_output: Annotated[str, "What success looks like"],
    boundary: Annotated[str, "What this excludes — mutual exclusion with siblings"],
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    depends_on: Annotated[str, "Comma-separated prerequisite IDs"] = "",
    tool_hint: Annotated[str, "web_search | web_fetch | web_map"] = "",
    is_revision: Annotated[bool, "True to replace all sub-queries"] = False,
) -> str:
    if not planning_engine.get_session(session_id):
        return json.dumps({"error": f"Session '{session_id}' not found. Call plan_intent first."})
    item: dict[str, Any] = {
        "id": id,
        "goal": goal,
        "expected_output": expected_output,
        "boundary": boundary,
    }
    if depends_on:
        item["depends_on"] = split_csv(depends_on)
    if tool_hint:
        item["tool_hint"] = tool_hint
    return json.dumps(
        planning_engine.process_phase(
            phase="query_decomposition",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data=item,
        ),
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_search_term",
    description="Phase 4: Add one search term. Call once per term; data accumulates. First call must set approach.",
)
async def plan_search_term(
    session_id: Annotated[str, "Session ID from plan_intent"],
    thought: Annotated[str, "Reasoning for this search term"],
    term: Annotated[str, "Search query (max 8 words)"],
    purpose: Annotated[str, "Sub-query ID this serves (e.g., 'sq1')"],
    round: Annotated[int, "Execution round: 1=broad, 2+=targeted follow-up"],
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    approach: Annotated[str, "broad_first | narrow_first | targeted (required on first call)"] = "",
    fallback_plan: Annotated[str, "Fallback if primary searches fail"] = "",
    is_revision: Annotated[bool, "True to replace all search terms"] = False,
) -> str:
    if not planning_engine.get_session(session_id):
        return json.dumps({"error": f"Session '{session_id}' not found. Call plan_intent first."})
    data: dict[str, Any] = {"search_terms": [{"term": term, "purpose": purpose, "round": round}]}
    if approach:
        data["approach"] = approach
    if fallback_plan:
        data["fallback_plan"] = fallback_plan
    return json.dumps(
        planning_engine.process_phase(
            phase="search_strategy",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data=data,
        ),
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_tool_mapping",
    description="Phase 5: Map a sub-query to a tool. Call once per mapping; data accumulates.",
)
async def plan_tool_mapping(
    session_id: Annotated[str, "Session ID from plan_intent"],
    thought: Annotated[str, "Reasoning for this mapping"],
    sub_query_id: Annotated[str, "Sub-query ID to map"],
    tool: Annotated[str, "web_search | web_fetch | web_map"],
    reason: Annotated[str, "Why this tool for this sub-query"],
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    params_json: Annotated[str, "Optional JSON string for tool-specific params"] = "",
    is_revision: Annotated[bool, "True to replace all mappings"] = False,
) -> str:
    if not planning_engine.get_session(session_id):
        return json.dumps({"error": f"Session '{session_id}' not found. Call plan_intent first."})
    item: dict[str, Any] = {"sub_query_id": sub_query_id, "tool": tool, "reason": reason}
    if params_json:
        try:
            item["params"] = json.loads(params_json)
        except json.JSONDecodeError:
            pass
    return json.dumps(
        planning_engine.process_phase(
            phase="tool_selection",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data=item,
        ),
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="plan_execution",
    description="Phase 6: Define execution order. parallel_groups: semicolon-separated groups of comma-separated IDs (e.g., 'sq1,sq2;sq3').",
)
async def plan_execution(
    session_id: Annotated[str, "Session ID from plan_intent"],
    thought: Annotated[str, "Reasoning for execution order"],
    parallel_groups: Annotated[str, "Parallel batches: 'sq1,sq2;sq3,sq4' (semicolon=groups, comma=IDs)"],
    sequential: Annotated[str, "Comma-separated IDs that must run in order"],
    estimated_rounds: Annotated[int, "Estimated execution rounds"],
    confidence: Annotated[float, "Confidence 0.0-1.0"] = 1.0,
    is_revision: Annotated[bool, "True to overwrite"] = False,
) -> str:
    if not planning_engine.get_session(session_id):
        return json.dumps({"error": f"Session '{session_id}' not found. Call plan_intent first."})
    parallel = [split_csv(g) for g in parallel_groups.split(";") if g.strip()] if parallel_groups else []
    seq = split_csv(sequential)
    return json.dumps(
        planning_engine.process_phase(
            phase="execution_order",
            thought=thought,
            session_id=session_id,
            is_revision=is_revision,
            confidence=confidence,
            phase_data={"parallel": parallel, "sequential": seq, "estimated_rounds": estimated_rounds},
        ),
        ensure_ascii=False,
        indent=2,
    )


def _start_windows_parent_monitor() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    parent_pid = os.getppid()
    process_query_limited_info = 0x1000
    still_active = 259

    def _is_parent_alive(pid: int) -> bool:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_info, False, pid)
        if not handle:
            # Sandbox / restricted permissions may deny OpenProcess; do not self-terminate
            return True
        exit_code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return bool(ok and exit_code.value == still_active)

    def _monitor() -> None:
        while True:
            if not _is_parent_alive(parent_pid):
                os._exit(0)
            time.sleep(2)

    threading.Thread(target=_monitor, daemon=True).start()


def main() -> None:
    if threading.current_thread() is threading.main_thread():
        def _handle_shutdown(_signum: int, _frame: Any) -> None:
            os._exit(0)

        signal.signal(signal.SIGINT, _handle_shutdown)
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, _handle_shutdown)

    _start_windows_parent_monitor()
    try:
        mcp.run(transport="stdio")
    except KeyboardInterrupt:
        pass
    finally:
        os._exit(0)


if __name__ == "__main__":
    main()
