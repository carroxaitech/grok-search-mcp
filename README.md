# grok-search-mcp

[简体中文](README_zh.md) | English

A local stdio MCP server bringing **Grok's native multi-hop web & X search** (`/v1/responses` + `web_search` / `x_search`), **6-phase structured search planning**, and **Tavily / Firecrawl high-fidelity web fetching & site mapping** to AI coding agents (Claude Code, Codex, Antigravity CLI, etc.).

## Highlights

- **Dual-Protocol Adaptive Engine (`auto` | `responses` | `chat`)**
  - **`responses` mode (xAI / New-API / CPA)**: Calls `POST /v1/responses` with streaming SSE and native server-side tools (`web_search` + `x_search`, plus optional `allowed_domains`), extracting structured `url_citation` annotations and visited pages directly—no fragile regex guessing.
  - **`chat` mode (OpenRouter `:online` / reverse proxies)**: Calls `POST /v1/chat/completions` with automatic `:online` suffixing and heuristic citation splitting.
  - **`auto` mode (default)**: Automatically selects the optimal protocol, downgrades `x_search` to `web_search`-only if an upstream rejects `x_search`, and falls back to `/chat/completions` if `/responses` is unsupported.
- **6-Phase Search Planning Scaffold**: Full `plan_intent` → `plan_complexity` → `plan_sub_query` → `plan_search_term` → `plan_tool_mapping` → `plan_execution` state machine with all-scalar parameters for universal MCP client compatibility.
- **Clean Context Separation**: `web_search` caches deduplicated sources by `session_id` and returns clean prose + `search_stats` (actual `web_search_calls` / `x_search_calls`), while `get_sources` fetches full URLs on demand.
- **Tavily + Firecrawl Dual-Engine Fetch & Map**: `web_fetch` tries Tavily Extract first and falls back to Firecrawl Scrape with progressive `waitFor` retries; `web_map` maps site structures via Tavily Map; `extra_sources` balances Firecrawl + Tavily search quotas in parallel.
- **Single Unified Config File**: Everything lives in `~/.grok_search_mcp/config.json` (hot-reloaded on every call, overridable via `GROK_SEARCH_MCP_CONFIG`).

## Quick Start

### 1. Install

```bash
python -m venv .venv
.venv/bin/python -m pip install -e .
```

### 2. Configure

Copy `config.example.json` to `~/.grok_search_mcp/config.json` (Windows: `C:\Users\<user>\.grok_search_mcp\config.json`) and fill in your API keys:

```json
{
  "grok": {
    "api_url": "https://api.x.ai/v1",
    "api_key": "your-grok-api-key",
    "model": "grok-4.7-build-fast",
    "api_mode": "auto",
    "enable_web_search": true,
    "enable_x_search": true,
    "timeout_seconds": 120,
    "proxy": ""
  },
  "tavily": {
    "enabled": true,
    "api_url": "https://api.tavily.com",
    "api_key": "tvly-..."
  },
  "firecrawl": {
    "enabled": true,
    "api_url": "https://api.firecrawl.dev/v2",
    "api_key": "fc-..."
  }
}
```

### 3. Register as a stdio MCP Server

```json
{
  "mcpServers": {
    "grok-search": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "grok_search_mcp"]
    }
  }
}
```

## MCP Tools (13)

- **Planning**: `plan_intent`, `plan_complexity`, `plan_sub_query`, `plan_search_term`, `plan_tool_mapping`, `plan_execution`
- **Search & Sources**: `web_search`, `get_sources`
- **Fetch & Map**: `web_fetch`, `web_map`
- **Management**: `get_config_info`, `switch_model`, `toggle_builtin_tools`

## License

MIT
